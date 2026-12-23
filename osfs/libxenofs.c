// libxenofs.c — XENO-OS v3 : couche VFS transparente LD_PRELOAD
//
// Conteneurs reconnus (détection par magic dans <path>.xeno) :
//   "XNFS"  v7 BF16 chunké v1 (offsets @20)                — eager
//   "XNF2"  v7 BF16 chunké v2 (entête 24 o, shift, lead)   — eager ou lazy
//   "XN2G"  générique chunké (chunks XN27 auto-routés)     — eager ou lazy
//   "XN27"  flux monolithique (petits fichiers)            — eager
//
// EAGER (défaut, fichiers < XENO_OS_LAZY_MIN, défaut 96 Mo) : décodage complet
//   à l'open dans un memfd (comportement v2).
//
// LAZY (taille >= XENO_OS_LAZY_MIN Mo ; XENO_OS_LAZY=0 interdit ; XENO_OS_LAZY_MIN=0 force) — modèles >> RAM :
//   - le conteneur .xeno est mappé en lecture seule (page cache), jamais chargé d'un bloc ;
//   - une « unité » (bloc v7 32 Ko / chunk XN2G 2 Mo) est résidente quand ses octets décodés
//     sont dans le memfd. Les résidentes forment une file FIFO bornée par XENO_OS_LAZY_WINDOW_MB
//     (défaut 64 Mo par fichier) ; au-delà, la plus ancienne est évincée : pages re-gardées en
//     PROT_NONE dans tous les mappings, FALLOC_FL_PUNCH_HOLE exact à l'octet, MADV_DONTNEED sur
//     ses octets compressés -> mémoire bornée pour TOUT motif d'accès (séquentiel ou aléatoire) ;
//   - read/pread : par morceaux <= ½ budget, verrou tenu entre « rendre résident » et pread ;
//   - stdio : fopen/fdopen d'un fichier lazy -> flux fopencookie (toutes les fonctions stdio
//     passent par le chemin lazy ; fileno() vaut -1 sur ce flux) ;
//   - mmap : mapping posé en PROT_NONE ; chaque faute SIGSEGV rend résidentes les unités qui
//     recouvrent les pages entières de l'unité fautive (frontières non alignées si shift=1),
//     décodage par routines SANS malloc (répliques m1/m4/bwt_inv/lzp_dec), mprotect READ.
//     Les SIGSEGV hors de nos régions sont réexpédiés au handler de l'application.
//     (userfaultfd exigerait vm.unprivileged_userfaultfd=1 ou root ; PROT_NONE est sonore :
//     une donnée non résidente n'est jamais visible.)
//   - échec bruyant : les décodeurs du core n'ont pas de vérif de bornes -> chaque décodage est
//     sous garde sigsetjmp ; conteneur corrompu => read/pread/open : EIO ; mmap : SIGBUS.
//     Jamais de zéros silencieux, jamais de crash du process sur un read.
//
// Build : gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared -fPIC libxenofs.c -o libxenofs.so -ldl -lm
// Usage : LD_PRELOAD=./libxenofs.so sha256sum modele.bf16   (avec seul .bf16.xeno sur disque)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <setjmp.h>
extern void __chk_fail(void) __attribute__((noreturn));
#include <errno.h>
#include <assert.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/sendfile.h>
#include <sys/uio.h>
#ifdef __linux__
#include <linux/stat.h>
#include <linux/falloc.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif
#include <omp.h>
#include "../core/xeno_core.h"
#include "../core/crc32c.h"
#include "../core/xeno_crc32c_heal.h"

#define XENO_MAGIC_V1 "XNFS"
#define XENO_MAGIC_V2 "XNF2"
#define XENO_MAGIC_GEN "XN2G"
#define V7_BLK 16384
#define V7_BLK_BYTES (V7_BLK*2)
#define XN2G_CHUNK (2u<<20)
#define XN27_MAX_MONO (128ULL*1024*1024)
#define XNFS_MAX_ORIG (1ULL<<40)
#define PAGE 4096
#define MAX_ENTRIES 1024
#define LAZY_MIN_DEFAULT (96ULL<<20)

// ------------------------------------------------------------- workspace AS-safe
// répliques sans malloc de xeno_dec_m1 / xeno_dec_m4 / xeno_bwt_inv / xeno_lzp_dec
static void dec_m1_wk(const uint8_t *in, size_t clen, size_t N, uint8_t *out, uint8_t *wk) {
    int K = in[0]; const uint8_t *al = in+1;
    if (K == 1) { memset(out, al[0], N); return; }
    uint16_t *cf = (uint16_t *)wk; uint16_t *ct = (uint16_t *)(wk + 4096*16*2);
    for (int c = 0; c < 4096; c++) { for (int k = 0; k < K; k++) cf[c*16+k] = 1; ct[c] = (uint16_t)K; }
    XenoRangeDec rc; xrc_dec_init(&rc, in+1+K, clen-(1+(size_t)K)); uint32_t ctx = 0;
    for (size_t i = 0; i < N; i++) {
        uint16_t *f = &cf[ctx*16]; uint32_t tot = ct[ctx], tgt = xrc_dec_freq(&rc, tot), cum = 0; int s = 0;
        while (s < K-1 && cum+f[s] <= tgt) { cum += f[s]; s++; }
        xrc_dec_upd(&rc, cum, f[s]); out[i] = al[s];
        f[s] += 8; ct[ctx] += 8;
        if (ct[ctx] >= 16384) { uint16_t nt = 0; for (int k = 0; k < K; k++) { f[k] = (f[k]>>1)|1; nt += f[k]; } ct[ctx] = nt; }
        ctx = ((ctx<<4)|(uint32_t)s)&0xFFFu;
    }
}
static void bwt_inv_wk(const uint8_t *in, size_t N, uint32_t pidx, uint8_t *out, uint32_t *lf) {
    if (N <= 1) { if (N == 1) out[0] = in[0]; return; }
    uint32_t cnt[256] = {0}, base[256], sum = 0;
    for (size_t i = 0; i < N; i++) cnt[in[i]]++;
    for (int s = 0; s < 256; s++) { base[s] = sum; sum += cnt[s]; }
    for (size_t i = 0; i < N; i++) lf[i] = base[in[i]]++;
    uint32_t pos = pidx;
    for (int64_t i = (int64_t)N-1; i >= 0; i--) { out[i] = in[pos]; pos = lf[pos]; }
}
static void lzp_dec_wk(const uint8_t *in, size_t clen, uint8_t esc, uint8_t *out, size_t ocap, int32_t *h) {
    memset(h, -1, 65536*4); size_t ip = 0, op = 0;
    while (op < 4 && op < ocap && ip < clen) { uint8_t b = in[ip++]; if (b == esc) ip++; out[op++] = b; }
    while (ip < clen && op < ocap) {
        uint32_t ctx = ((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1];
        int32_t ref = h[(ctx*2654435761u)>>16]; h[(ctx*2654435761u)>>16] = (int32_t)op; uint8_t b = in[ip++];
        if (b == esc) { if (ip >= clen) break; uint8_t code = in[ip++]; if (code == 0) out[op++] = esc;
            else { size_t m = (size_t)code+2, r = (size_t)ref;
                if (ref < 0 || r >= op || m > ocap - op) break;
                for (size_t k = 0; k < m; k++) { if (k > 0) { uint32_t c2 = ((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1]; h[(c2*2654435761u)>>16] = (int32_t)op; } out[op] = out[r+k]; op++; } } }
        else out[op++] = b;
    }
}
static int dec_m4_wk(const uint8_t *in, size_t clen, size_t cap, uint8_t *out, uint8_t *wk) {
    if (!in || !out || clen < 9) return 0;
    uint8_t mtf[256]; for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    size_t hp = 0; uint8_t ul = in[hp++]; if (ul && clen < 10) return 0;
    uint8_t esc = ul ? in[hp++] : 0;
    uint32_t sn = 0, pidx = 0; memcpy(&sn, in+hp, 4); hp += 4; memcpy(&pidx, in+hp, 4); hp += 4;
    if (sn > cap || (sn > 0 && pidx >= sn)) return 0;
    uint8_t *bwt = wk; uint8_t *lo = wk + (size_t)sn + 16; uint32_t *lf = (uint32_t *)(lo + (size_t)sn + 16);
    int32_t *ht = (int32_t *)(lf + (size_t)sn + 4);
    uint16_t fr[16]; for (int i = 0; i < 16; i++) fr[i] = 1; uint32_t tot = 16;
    XenoRangeDec rc; xrc_dec_init(&rc, in+hp, clen-hp);
    #define XRD16W(os) do{ uint32_t _t=xrc_dec_freq(&rc,tot),_c=0; int _s=0; while(_s<15 && _c+fr[_s]<=_t){_c+=fr[_s];_s++;} \
        xrc_dec_upd(&rc,_c,fr[_s]); fr[_s]+=16; tot+=16; if(tot>=16384){uint32_t _n=0;for(int _k=0;_k<16;_k++){fr[_k]=(fr[_k]>>1)|1;_n+=fr[_k];}tot=_n;} (os)=_s; }while(0)
    size_t oi = 0; int pend = -1;
    while (oi < sn) { int sym; if (pend >= 0) { sym = pend; pend = -1; } else XRD16W(sym);
        if (sym == 0 || sym == 1) { size_t run = 0, w = 1; while (sym == 0 || sym == 1) { run += (size_t)(sym+1)*w; w <<= 1; if (oi+run >= sn) { sym = -1; break; } XRD16W(sym); }
            if (sym >= 0) pend = sym;
            if (run > sn - oi) return 0;
            memset(bwt+oi, mtf[0], run);
            oi += run; }
        else { int idx; if (sym <= 14) idx = sym-1; else { int hi, lo2; XRD16W(hi); XRD16W(lo2); idx = ((hi<<4)|lo2)+14; if (idx > 255) return 0; }
            uint8_t b = mtf[idx]; memmove(mtf+1, mtf, (size_t)idx); mtf[0] = b; bwt[oi++] = b; } }
    #undef XRD16W
    if (ul) { bwt_inv_wk(bwt, sn, pidx, lo, lf); lzp_dec_wk(lo, sn, esc, out, cap, ht); }
    else bwt_inv_wk(bwt, sn, pidx, out, lf);
    return 1;
}
// clone AS-safe de xeno_decompress_auto (tout workspace externe)
static size_t decompress_wk(const uint8_t *in, size_t clen, uint8_t *out, size_t on, uint8_t *wk) {
    if (!in || !out || clen < 9 || in[0] != 'X' || in[1] != 'N' || in[2] != '2' || in[3] != '7') return 0;
    uint8_t mb = in[4] & 0x7F; int ext = in[4] & 0x80; uint64_t n = 0;
    if (ext) { if (clen < 13) return 0; memcpy(&n, in+5, 8); } else { uint32_t o32; memcpy(&o32, in+5, 4); n = o32; }
    if (mb > 5 || n != on) return 0;
    size_t hsz = ext ? 13 : 9; const uint8_t *pl = in+hsz; size_t pln = clen-hsz;
    if (mb == 0 && on > pln) return 0;
    if ((mb == 2 || mb == 5) && (on & 3)) return 0;
    uint8_t *wk25 = wk;
    uint8_t *wk1  = wk + on*6 + 65536;
    uint8_t *wk4  = wk1 + (4096*16*2 + 4096*2);
    int ok = 1;
    if (mb == 0) memcpy(out, pl, on);
    else if (mb == 1) dec_m1_wk(pl, pln, on, out, wk1);
    else if (mb == 2) ok = xeno_dec_m2_b(pl, pln, on/4, (int32_t *)out, wk25);
    else if (mb == 3) ok = xeno_dec_m3_b(pl, pln, on, out, wk25);
    else if (mb == 4) ok = dec_m4_wk(pl, pln, on, out, wk4);
    else if (mb == 5) ok = xeno_dec_m5_b(pl, pln, on/4, (float *)out, wk25);
    return ok ? (size_t)n : 0;
}
#define WK_SIZE(on) ((on)*6 + 65536 + (4096*16*2 + 4096*2) + 2*((size_t)(on)+16) + ((size_t)(on)*4 + 8) + 65536*4)

#define XENO_MAGIC_XNT1 "XNT1"
#define XNT_ST_ALIGN    8u

typedef struct {
    uint64_t vstart, vend;   // virtual byte range in synthesized .safetensors
    uint64_t unit_base;      // starting unit index in entry_t
    uint64_t n_units;        // number of units in this segment
    int      kind;           // 0 = st_hdr, 1 = bf16, 2 = raw
    uint64_t n_elems;        // element count (for bf16 tail handling)
    uint64_t xnt_off;        // payload offset relative to xnt_body_off
    uint64_t payload_len;    // compressed payload bytes (bf16) or raw bytes (raw)
    uint64_t off_len;        // u64 offset table bytes (bf16)
    uint64_t stored_len;     // total bytes in container
} xnt_seg_t;

typedef struct {
    char     name[512];
    char     dtype[32];
    uint64_t shape[16];
    int      rank;
    uint64_t raw_len;
    uint64_t n_elems;
    uint64_t payload_len;
    uint64_t off_len;
    uint64_t offset;
    uint64_t stored_len;
    int      is_bf16;
} xnt_raw_entry_t;

// ------------------------------------------------------------------ entrées fd
typedef struct entry {
    int kind;                    // 0=XNFS1 1=XNF2 2=XN2G 3=XN27 4=XNT1
    int lazy;
    int no_punch;                // désactive l'éviction/punch après fork avec mmap actif
    int rdonly;                  // ouvert en lecture seule (fallback logiciel si /proc absent)
    int fdrefs, maprefs;
    uint8_t *xbuf; size_t xsz;
    int memfd;      // fd renvoyé à l'app (pdebug: slot g_tab)
    int own_fd;     // dup interne du memfd : cible pw/punch, survit aux dup2+close des apps
    uint64_t orig;
    uint64_t n_units;            // blocs (XNF2/XNT1) ou chunks (XN2G)
    uint32_t unit_bytes;         // 32768 (XNF2/XNT1) ou chunk (XN2G)
    uint8_t shift;               // XNF2
    uint8_t *pwritten;           // bitmap : unité résidente dans le memfd
    uint32_t *ring;              // file FIFO des unités résidentes (lazy) -> éviction bornée
    uint32_t *fcnt;              // compteur de fautes par unité (hot-set LFU, XENO_OS_HOTSET)
    uint64_t *luse;              // époque du dernier usage par unité (aging-LFU, XENO_OS_HOTSET=2)
    uint64_t epoch;              // horloge d'accès de l'entrée (aging-LFU)
    uint32_t rcap, rhead, rcnt, win; // capacité, tête (plus ancienne), nb, budget en unités
    uint8_t *wk;                 // workspace (XN2G lazy)
    uint64_t last_unit;          // dernière unité servie (readahead séquentiel)
    void    *ntmap;              // mapping partagé du memfd pour stores non-temporaux (XENO_OS_NT)
    int has_last;
    uint8_t *cc_buf; int64_t cc_unit; // cache dernière unité décodée
    // XNT1 (.safetensors.xnt -> virtual .safetensors)
    xnt_seg_t *xnt_segs;
    size_t     xnt_n_segs;
    uint8_t   *xnt_st_hdr;
    uint64_t   xnt_st_hdr_len;
    uint64_t   xnt_body_off;
} entry_t;

typedef struct region {
    uintptr_t start, end;
    uint64_t voff;
    entry_t *e;
    struct region *next;
} region_t;

static entry_t *g_tab[MAX_ENTRIES];
static region_t *g_regions = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static struct sigaction g_old_segv, g_old_bus;
static pthread_once_t g_segv_once = PTHREAD_ONCE_INIT;
// garde-faute de décodage : les décodeurs du core sont optimisés vitesse, sans vérif de bornes.
// Un conteneur corrompu ne doit pas tuer l'app : faute pendant unit_decode -> siglongjmp -> EIO.
static __thread sigjmp_buf *tl_guard __attribute__((tls_model("initial-exec")));

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static int (*real_openat64)(int, const char *, int, ...) = NULL;
static FILE *(*real_fopen)(const char *, const char *) = NULL;
static FILE *(*real_fopen64)(const char *, const char *) = NULL;
static ssize_t (*real_read)(int, void *, size_t) = NULL;
static ssize_t (*real_readv)(int, const struct iovec *, int) = NULL;
static ssize_t (*real_preadv)(int, const struct iovec *, int, off_t) = NULL;
static ssize_t (*real_preadv64)(int, const struct iovec *, int, off64_t) = NULL;
static ssize_t (*real_write)(int, const void *, size_t) = NULL;
static ssize_t (*real_pwrite)(int, const void *, size_t, off_t) = NULL;
static ssize_t (*real_pwrite64)(int, const void *, size_t, off64_t) = NULL;
static int (*real_ftruncate)(int, off_t) = NULL;
static int (*real_ftruncate64)(int, off64_t) = NULL;
static FILE *(*real_fdopen)(int, const char *) = NULL;
static ssize_t (*real_pread64)(int, void *, size_t, off_t) = NULL;
static int (*real_fileno)(FILE *) = NULL;
static int (*real_close)(int) = NULL;
static void *(*real_mmap)(void *, size_t, int, int, int, off_t) = NULL;
static void *(*real_mmap64)(void *, size_t, int, int, int, off64_t) = NULL;
static int (*real_munmap)(void *, size_t) = NULL;
static int (*real_dup)(int) = NULL;
static int (*real_dup2)(int, int) = NULL;
static int (*real_dup3)(int, int, int) = NULL;
static int (*real_fcntl)(int, int, ...) = NULL;
static int (*real_fcntl64)(int, int, ...) = NULL;
static int (*real_stat)(const char *, struct stat *) = NULL;
static int (*real_stat64)(const char *, struct stat64 *) = NULL;
static int (*real_lstat)(const char *, struct stat *) = NULL;
static int (*real_lstat64)(const char *, struct stat64 *) = NULL;
static int (*real_fstatat)(int, const char *, struct stat *, int) = NULL;
static int (*real_statx)(int, const char *, int, unsigned int, struct statx *) = NULL;
static int (*real_access)(const char *, int) = NULL;
static int (*real_faccessat)(int, const char *, int, int) = NULL;
static ssize_t (*real_splice)(int, loff_t *, int, loff_t *, size_t, unsigned int) = NULL;
static ssize_t (*real_sendfile)(int, int, off_t *, size_t) = NULL;
static ssize_t (*real_sendfile64)(int, int, off64_t *, size_t) = NULL;
static ssize_t (*real_copy_file_range)(int, off64_t *, int, off64_t *, size_t, unsigned int) = NULL;

static void atfork_prepare(void);
static void atfork_parent(void);
static void atfork_child(void);

static pthread_once_t g_hooks_once = PTHREAD_ONCE_INIT;

static void init_hooks_once(void) {
    real_open = dlsym(RTLD_NEXT, "open");
    real_open64 = dlsym(RTLD_NEXT, "open64");
    real_openat = dlsym(RTLD_NEXT, "openat");
    real_openat64 = dlsym(RTLD_NEXT, "openat64");
    real_fopen = dlsym(RTLD_NEXT, "fopen");
    real_fopen64 = dlsym(RTLD_NEXT, "fopen64");
    real_read = dlsym(RTLD_NEXT, "read");
    real_readv = dlsym(RTLD_NEXT, "readv");
    real_preadv = dlsym(RTLD_NEXT, "preadv");
    real_preadv64 = dlsym(RTLD_NEXT, "preadv64");
    real_pread64 = dlsym(RTLD_NEXT, "pread64");
    real_write = dlsym(RTLD_NEXT, "write");
    real_pwrite = dlsym(RTLD_NEXT, "pwrite");
    real_pwrite64 = dlsym(RTLD_NEXT, "pwrite64");
    real_ftruncate = dlsym(RTLD_NEXT, "ftruncate");
    real_ftruncate64 = dlsym(RTLD_NEXT, "ftruncate64");
    real_fdopen = dlsym(RTLD_NEXT, "fdopen");
    real_close = dlsym(RTLD_NEXT, "close");
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    real_munmap = dlsym(RTLD_NEXT, "munmap");
    real_fileno = dlsym(RTLD_NEXT, "fileno");
    real_dup = dlsym(RTLD_NEXT, "dup");
    real_dup2 = dlsym(RTLD_NEXT, "dup2");
    real_dup3 = dlsym(RTLD_NEXT, "dup3");
    real_fcntl = dlsym(RTLD_NEXT, "fcntl");
    real_fcntl64 = dlsym(RTLD_NEXT, "fcntl64");
    real_stat = dlsym(RTLD_NEXT, "stat");
    real_stat64 = dlsym(RTLD_NEXT, "stat64");
    real_lstat = dlsym(RTLD_NEXT, "lstat");
    real_lstat64 = dlsym(RTLD_NEXT, "lstat64");
    real_fstatat = dlsym(RTLD_NEXT, "fstatat");
    real_statx = dlsym(RTLD_NEXT, "statx");
    real_access = dlsym(RTLD_NEXT, "access");
    real_faccessat = dlsym(RTLD_NEXT, "faccessat");
    real_splice = dlsym(RTLD_NEXT, "splice");
    real_sendfile = dlsym(RTLD_NEXT, "sendfile");
    real_sendfile64 = dlsym(RTLD_NEXT, "sendfile64");
    real_copy_file_range = dlsym(RTLD_NEXT, "copy_file_range");
    crc32c_init();
    pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
}
static void init_hooks(void) {
    pthread_once(&g_hooks_once, init_hooks_once);
}

static uint64_t lazy_min(void) {
    static uint64_t v = 0; static int init = 0;
    if (!init) { init = 1; const char *s = getenv("XENO_OS_LAZY_MIN"); v = s ? strtoull(s, NULL, 10)<<20 : LAZY_MIN_DEFAULT; }
    return v;
}
static uint64_t lazy_window_bytes(void) { // budget de résidence par fichier (défaut 64 Mo)
    static uint64_t v = 0;
    if (!v) { const char *s = getenv("XENO_OS_LAZY_WINDOW_MB"); uint64_t m = s ? strtoull(s, NULL, 10) : 0; v = (m ? m : 64) << 20; }
    return v;
}
static int lazy_wanted(void) {
    const char *s = getenv("XENO_OS_LAZY");
    if (s && s[0] == '0') return 0;
    return 1;
}

// ------------------------------------------------------------------ helpers
static inline void v7_dec_blk(const uint8_t *restrict in, uint16_t *restrict wo) {
    xeno_v7_dec_blk(in, wo);
}

static inline uint64_t offs_at(const uint8_t *xbuf, size_t base, uint64_t i) {
    uint64_t o; memcpy(&o, xbuf + base + i*8, 8); return o;
}
static inline ssize_t pw(int fd, const void *buf, size_t n, uint64_t off) {
    return syscall(__NR_pwrite64, fd, buf, n, (off_t)off);
}
static int nt_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("XENO_OS_NT"); v = s ? atoi(s) : 0; }
    return v;
}
/* item 5: stores non-temporaux dans un mapping partagé au lieu de pwrite64.
 * upstream: 1.72x DRAM sur exactement ce pattern. Falsifié si aucun gain wall
 * dans le sweep paired (xvm-b243, window 8 MiB). */
static int nt_map_ensure(entry_t *e) {
    if (e->ntmap) return 1;
    uint64_t len = (e->orig + 4095u) & ~(uint64_t)4095;
    void *m = (void *)syscall(__NR_mmap, NULL, (size_t)len, PROT_READ | PROT_WRITE,
                              MAP_SHARED, e->own_fd, 0);
    if (m == MAP_FAILED) return 0;
    e->ntmap = m;
    return 1;
}
static int nt_write(entry_t *e, const uint8_t *buf, size_t n, uint64_t off) {
    if (!nt_on()) return pw(e->own_fd, buf, n, off) == (ssize_t)n ? 0 : -1;
    if (!nt_map_ensure(e)) return -1;
    uint8_t *dst = (uint8_t *)e->ntmap + off;
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
    size_t i = 0;
    if (((uintptr_t)dst & 31u) == 0u) {
        for (; i + 32u <= n; i += 32u) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(buf + i));
            _mm256_stream_si256((__m256i *)(dst + i), v);
        }
    }
    for (; i < n; i++) dst[i] = buf[i];   /* tail non-32B ou dst désaligné: cached */
    _mm_sfence();
#else
    memcpy(dst, buf, n);
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    return 0;
}
static inline void punch(int fd, uint64_t off, uint64_t len) {
    if (len) syscall(__NR_fallocate, fd, FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE, (off_t)off, (off_t)len);
}
static inline void unguard(uintptr_t a, size_t len) {
    syscall(__NR_madvise, a, len, MADV_DONTNEED);
    syscall(__NR_mprotect, a, len, PROT_NONE);
}

// ------------------------------------------------------------- XNT1 (.safetensors.xnt)
static int xnt_wanted(void) {
    const char *s = getenv("XENO_OS_XNT");
    if (s && s[0] == '0') return 0;
    return 1;
}
static int path_is_safetensors(const char *p) {
    if (!p) return 0;
    size_t n = strlen(p);
    return (n > 12 && !strcmp(p + n - 12, ".safetensors"));
}
static inline uint16_t xnt_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t xnt_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t xnt_u64_le(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static const char *xnt_st_dtype(const char *dt) {
    if (!strcmp(dt, "bfloat16")) return "BF16";
    if (!strcmp(dt, "float32"))  return "F32";
    if (!strcmp(dt, "float16"))  return "F16";
    if (!strcmp(dt, "float64"))  return "F64";
    if (!strcmp(dt, "int8"))     return "I8";
    if (!strcmp(dt, "uint8"))    return "U8";
    if (!strcmp(dt, "int16"))    return "I16";
    if (!strcmp(dt, "uint16"))   return "U16";
    if (!strcmp(dt, "int32"))    return "I32";
    if (!strcmp(dt, "uint32"))   return "U32";
    if (!strcmp(dt, "int64"))    return "I64";
    if (!strcmp(dt, "uint64"))   return "U64";
    if (!strcmp(dt, "bool"))     return "BOOL";
    return dt;
}

typedef struct { const char *p, *end; } xjson_t;
static void xj_ws(xjson_t *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\r' || *j->p == '\n')) j->p++;
}
static int xj_str(xjson_t *j, char *out, size_t cap) {
    xj_ws(j);
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    size_t k = 0;
    while (j->p < j->end && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\') {
            if (j->p >= j->end) return -1;
            char e = *j->p++;
            switch (e) {
                case '"': c = '"'; break; case '\\': c = '\\'; break; case '/': c = '/'; break;
                case 'b': c = '\b'; break; case 'f': c = '\f'; break; case 'n': c = '\n'; break;
                case 'r': c = '\r'; break; case 't': c = '\t'; break; default: c = e; break;
            }
        }
        if (out && k + 1 < cap) out[k++] = c;
    }
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    if (out && cap > 0) out[k] = '\0';
    return 0;
}
static int xj_u64(xjson_t *j, uint64_t *out) {
    xj_ws(j);
    if (j->p >= j->end || *j->p < '0' || *j->p > '9') return -1;
    uint64_t v = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        uint64_t d = (uint64_t)(*j->p++ - '0');
        if (v > (UINT64_MAX - d) / 10u) return -1;
        v = v * 10u + d;
    }
    *out = v;
    return 0;
}
static int xj_skip(xjson_t *j) {
    xj_ws(j);
    if (j->p >= j->end) return -1;
    char c = *j->p;
    if (c == '"') return xj_str(j, NULL, 0);
    if (c == '{' || c == '[') {
        char close = (c == '{') ? '}' : ']';
        j->p++; xj_ws(j);
        if (j->p < j->end && *j->p == close) { j->p++; return 0; }
        for (;;) {
            if (c == '{') {
                if (xj_str(j, NULL, 0) != 0) return -1;
                xj_ws(j); if (j->p >= j->end || *j->p != ':') return -1; j->p++;
            }
            if (xj_skip(j) != 0) return -1;
            xj_ws(j); if (j->p >= j->end) return -1;
            if (*j->p == ',') { j->p++; continue; }
            if (*j->p == close) { j->p++; return 0; }
            return -1;
        }
    }
    while (j->p < j->end && *j->p != ',' && *j->p != '}' && *j->p != ']' &&
           *j->p != ' ' && *j->p != '\t' && *j->p != '\r' && *j->p != '\n') j->p++;
    return 0;
}
static int xnt_parse_header(const uint8_t *hdr, size_t hlen, xnt_raw_entry_t **out_entries, size_t *out_n) {
    xjson_t j = { (const char *)hdr, (const char *)hdr + hlen };
    xj_ws(&j); if (j.p >= j.end || *j.p != '{') return -1; j.p++;
    xnt_raw_entry_t *arr = NULL; size_t n = 0, cap = 0; int found_entries = 0;
    xj_ws(&j);
    while (j.p < j.end && *j.p != '}') {
        char key[64];
        if (xj_str(&j, key, sizeof key) != 0) goto xfail;
        xj_ws(&j); if (j.p >= j.end || *j.p != ':') goto xfail; j.p++;
        if (!strcmp(key, "entries")) {
            found_entries = 1;
            xj_ws(&j); if (j.p >= j.end || *j.p != '[') goto xfail; j.p++;
            xj_ws(&j);
            while (j.p < j.end && *j.p != ']') {
                if (n == cap) {
                    size_t nc = cap ? cap * 2 : 16;
                    xnt_raw_entry_t *na = realloc(arr, nc * sizeof *arr);
                    if (!na) goto xfail;
                    arr = na; cap = nc;
                }
                xnt_raw_entry_t *en = &arr[n]; memset(en, 0, sizeof *en);
                xj_ws(&j); if (j.p >= j.end || *j.p != '{') goto xfail; j.p++;
                xj_ws(&j);
                while (j.p < j.end && *j.p != '}') {
                    char fk[64];
                    if (xj_str(&j, fk, sizeof fk) != 0) goto xfail;
                    xj_ws(&j); if (j.p >= j.end || *j.p != ':') goto xfail; j.p++;
                    if (!strcmp(fk, "name")) { if (xj_str(&j, en->name, sizeof en->name) != 0) goto xfail; }
                    else if (!strcmp(fk, "dtype")) { if (xj_str(&j, en->dtype, sizeof en->dtype) != 0) goto xfail; }
                    else if (!strcmp(fk, "method")) { char m[32]; if (xj_str(&j, m, sizeof m) != 0) goto xfail; en->is_bf16 = !strcmp(m, "bf16"); }
                    else if (!strcmp(fk, "shape")) {
                        xj_ws(&j); if (j.p >= j.end || *j.p != '[') goto xfail; j.p++;
                        xj_ws(&j);
                        while (j.p < j.end && *j.p != ']') {
                            uint64_t dim = 0; if (xj_u64(&j, &dim) != 0) goto xfail;
                            if (en->rank < 16) en->shape[en->rank++] = dim;
                            xj_ws(&j);
                            if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                            if (j.p < j.end && *j.p == ']') break;
                            goto xfail;
                        }
                        if (j.p >= j.end || *j.p != ']') goto xfail;
                        j.p++;
                    }
                    else if (!strcmp(fk, "raw_len")) { if (xj_u64(&j, &en->raw_len) != 0) goto xfail; }
                    else if (!strcmp(fk, "n")) { if (xj_u64(&j, &en->n_elems) != 0) goto xfail; }
                    else if (!strcmp(fk, "payload_len")) { if (xj_u64(&j, &en->payload_len) != 0) goto xfail; }
                    else if (!strcmp(fk, "off_len")) { if (xj_u64(&j, &en->off_len) != 0) goto xfail; }
                    else if (!strcmp(fk, "offset")) { if (xj_u64(&j, &en->offset) != 0) goto xfail; }
                    else if (!strcmp(fk, "stored_len")) { if (xj_u64(&j, &en->stored_len) != 0) goto xfail; }
                    else { if (xj_skip(&j) != 0) goto xfail; }
                    xj_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') break;
                    goto xfail;
                }
                if (j.p >= j.end || *j.p != '}') goto xfail;
                j.p++;
                n++; xj_ws(&j);
                if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                if (j.p < j.end && *j.p == ']') break;
                goto xfail;
            }
            if (j.p >= j.end || *j.p != ']') goto xfail;
            j.p++;
        } else { if (xj_skip(&j) != 0) goto xfail; }
        xj_ws(&j);
        if (j.p < j.end && *j.p == ',') { j.p++; continue; }
        if (j.p < j.end && *j.p == '}') break;
        goto xfail;
    }
    if (!found_entries || n == 0) goto xfail;
    *out_entries = arr; *out_n = n; return 0;
xfail:
    free(arr); return -1;
}
static int xnt_buf_append(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 4096;
        while (nc < *len + n + 1) nc *= 2;
        char *nb = realloc(*buf, nc); if (!nb) return -1;
        *buf = nb; *cap = nc;
    }
    memcpy(*buf + *len, s, n); *len += n; (*buf)[*len] = '\0'; return 0;
}
static int xnt_build_st_header(const xnt_raw_entry_t *ents, size_t n_ents,
                               uint8_t **out_hdr, uint64_t *out_hdr_len, uint64_t *out_data_bytes) {
    char *js = NULL; size_t len = 0, cap = 0;
    const char *prefix = "{\"__metadata__\":{\"format\":\"pt\"}";
    if (xnt_buf_append(&js, &len, &cap, prefix, strlen(prefix)) != 0) goto hfail;
    uint64_t off = 0;
    for (size_t i = 0; i < n_ents; i++) {
        const xnt_raw_entry_t *e = &ents[i]; char tmp[1024];
        int m = snprintf(tmp, sizeof tmp, ",\"%s\":{\"dtype\":\"%s\",\"shape\":[", e->name, xnt_st_dtype(e->dtype));
        if (m < 0 || (size_t)m >= sizeof tmp || xnt_buf_append(&js, &len, &cap, tmp, (size_t)m) != 0) goto hfail;
        for (int r = 0; r < e->rank; r++) {
            m = snprintf(tmp, sizeof tmp, "%s%llu", r ? "," : "", (unsigned long long)e->shape[r]);
            if (m < 0 || (size_t)m >= sizeof tmp || xnt_buf_append(&js, &len, &cap, tmp, (size_t)m) != 0) goto hfail;
        }
        uint64_t end = off + e->raw_len; if (end < off) goto hfail;
        m = snprintf(tmp, sizeof tmp, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)end);
        if (m < 0 || (size_t)m >= sizeof tmp || xnt_buf_append(&js, &len, &cap, tmp, (size_t)m) != 0) goto hfail;
        off = end;
    }
    if (xnt_buf_append(&js, &len, &cap, "}", 1) != 0) goto hfail;
    while ((len % XNT_ST_ALIGN) != 0) if (xnt_buf_append(&js, &len, &cap, " ", 1) != 0) goto hfail;
    uint64_t jlen = (uint64_t)len;
    uint8_t *full = malloc(8 + len); if (!full) goto hfail;
    memcpy(full, &jlen, 8); memcpy(full + 8, js, len); free(js);
    *out_hdr = full; *out_hdr_len = 8 + jlen; *out_data_bytes = off; return 0;
hfail:
    free(js); return -1;
}
static inline int xnt_rc_sym(const uint16_t cum[17], uint32_t v) {
    if (v >= 4096u) v = 4095u;
    int s = 0;
    s += (v >= cum[8]) ? 8 : 0; s += (v >= cum[s + 4]) ? 4 : 0;
    s += (v >= cum[s + 2]) ? 2 : 0; s += (v >= cum[s + 1]) ? 1 : 0;
    return s;
}
static inline int xnt_apply_exc(const uint8_t *in, size_t in_len, uint32_t exc_off, uint32_t n_exc,
                                const uint8_t *sm, uint16_t *wo) {
    if (n_exc == 0) return 0;
    if (exc_off > in_len || (uint64_t)n_exc * 3u > in_len - exc_off) return -1;
    const uint8_t *ep = in + exc_off;
    for (uint32_t k = 0; k < n_exc; k++, ep += 3) {
        uint16_t id = xnt_u16_le(ep); if (id >= XENO_V7_BLK) return -1;
        uint16_t ev = ep[2], s = sm[id];
        wo[id] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
    }
    return 0;
}
static int xnt_dec_blk_safe(const uint8_t *p, size_t blk_len, uint16_t *wo) {
    if (blk_len < 8) return -1;
    uint8_t mode = p[0]; const uint8_t *in = p + 8; size_t in_len = blk_len - 8;
    if (mode == 3) {
        if (in_len < 72) return -1;
        const uint8_t *lut16 = in; uint16_t n_exc = xnt_u16_le(in + 16);
        uint16_t cum[17], freqs[16]; uint32_t acc = 0; cum[0] = 0;
        for (int s = 0; s < 16; s++) { freqs[s] = xnt_u16_le(in + 20 + 2 * s); acc += freqs[s]; if (acc > 4096u) return -1; cum[s + 1] = (uint16_t)acc; }
        if (acc != 4096u) return -1;
        uint32_t rc_lens[4]; uint64_t rc_total = 0;
        for (int k = 0; k < 4; k++) { rc_lens[k] = xnt_u32_le(in + 52 + 4 * k); rc_total += rc_lens[k]; }
        uint32_t exc_off = xnt_u32_le(in + 68);
        if (rc_total > in_len - 72 || XENO_V7_BLK > in_len - 72 - rc_total) return -1;
        const uint8_t *sm = in + 72 + rc_total; uint64_t s_off = 0;
        for (int stream = 0; stream < 4; stream++) {
            const uint8_t *buf = in + 72 + s_off; uint32_t len = rc_lens[stream]; s_off += len;
            uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
            for (int i = 0; i < 4; i++) { uint8_t by = (pos < len) ? buf[pos++] : 0u; code = (code << 8) | by; }
            uint32_t hi_off = (uint32_t)(stream & 1) * 16u, half_byte = (uint32_t)(stream >> 1);
            for (uint32_t i = 0; i < (XENO_V7_BLK / 4u); i++) {
                range >>= 12; if (range == 0u) return -1;
                uint32_t v = (code - low) / range; int s = xnt_rc_sym(cum, v);
                low += (uint32_t)cum[s] * range; range *= (uint32_t)freqs[s];
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < len) ? buf[pos++] : 0u; code = (code << 8) | by; range <<= 8; low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                uint16_t smv = sm[idx];
                wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | ((uint16_t)lut16[s] << 7) | (smv & 0x7Fu));
            }
        }
        return xnt_apply_exc(in, in_len, exc_off, n_exc, sm, wo);
    }
    if (mode == 2) { if (in_len < V7_BLK_BYTES) return -1; memcpy(wo, in, V7_BLK_BYTES); return 0; }
    if (mode == 0) {
        if (in_len < 28 + XENO_V7_BLK / 2 + XENO_V7_BLK) return -1;
        const uint8_t *lut16 = in; uint32_t n_exc = xnt_u32_le(in + 16), exc_off = xnt_u32_le(in + 20);
        const uint8_t *nib = in + 28, *sm = nib + XENO_V7_BLK / 2;
        for (uint32_t i = 0; i < XENO_V7_BLK; i += 32u) {
            for (uint32_t q = 0; q < 16u; q++) {
                uint8_t nb = nib[(i >> 1) + q]; uint16_t s0 = sm[i + q], s1 = sm[i + 16u + q];
                wo[i + q]       = (uint16_t)(((s0 & 0x80u) << 8) | ((uint16_t)lut16[nb & 15u] << 7) | (s0 & 0x7Fu));
                wo[i + 16u + q] = (uint16_t)(((s1 & 0x80u) << 8) | ((uint16_t)lut16[nb >> 4] << 7) | (s1 & 0x7Fu));
            }
        }
        return xnt_apply_exc(in, in_len, exc_off, n_exc, sm, wo);
    }
    if (mode == 1) {
        if (in_len < 60) return -1;
        const uint8_t *lut16 = in; uint16_t n_exc = xnt_u16_le(in + 16);
        uint16_t cum[17], freqs[16]; uint32_t acc = 0; cum[0] = 0;
        for (int s = 0; s < 16; s++) { freqs[s] = xnt_u16_le(in + 20 + 2 * s); acc += freqs[s]; if (acc > 4096u) return -1; cum[s + 1] = (uint16_t)acc; }
        if (acc != 4096u) return -1;
        uint32_t rc_bytes = xnt_u32_le(in + 52), exc_off = xnt_u32_le(in + 56);
        if (rc_bytes > in_len - 60 || XENO_V7_BLK > in_len - 60 - rc_bytes) return -1;
        const uint8_t *buf = in + 60, *sm = buf + rc_bytes;
        uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
        for (int i = 0; i < 4; i++) { uint8_t by = (pos < rc_bytes) ? buf[pos++] : 0u; code = (code << 8) | by; }
        for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
            range >>= 12; if (range == 0u) return -1;
            uint32_t v = (code - low) / range; int s = xnt_rc_sym(cum, v);
            low += (uint32_t)cum[s] * range; range *= (uint32_t)freqs[s];
            while ((low ^ (low + range)) < XENO_RC_TOP ||
                   (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                uint8_t by = (pos < rc_bytes) ? buf[pos++] : 0u; code = (code << 8) | by; range <<= 8; low <<= 8;
            }
            uint32_t byte_pos = i >> 1;
            uint32_t idx = ((byte_pos >> 4) << 5) + ((i & 1u) ? 16u : 0u) + (byte_pos & 15u);
            uint16_t smv = sm[idx];
            wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | ((uint16_t)lut16[s] << 7) | (smv & 0x7Fu));
        }
        return xnt_apply_exc(in, in_len, exc_off, n_exc, sm, wo);
    }
    return -1;
}
static const xnt_seg_t *xnt_find_seg_by_unit(const entry_t *e, uint64_t u) {
    size_t lo = 0, hi = e->xnt_n_segs;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const xnt_seg_t *s = &e->xnt_segs[mid];
        if (u < s->unit_base) hi = mid;
        else if (u >= s->unit_base + s->n_units) lo = mid + 1;
        else return s;
    }
    return NULL;
}
static const xnt_seg_t *xnt_find_seg_by_off(const entry_t *e, uint64_t off) {
    size_t lo = 0, hi = e->xnt_n_segs;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const xnt_seg_t *s = &e->xnt_segs[mid];
        if (off < s->vstart) hi = mid;
        else if (off >= s->vend) lo = mid + 1;
        else return s;
    }
    return NULL;
}

// unité u : plage virtuelle [s, e2) ; retourne 0 si ok, -1 sinon (entrée verrouillée par g_lock)
static int unit_range(entry_t *e, uint64_t u, uint64_t *s, uint64_t *e2) {
    if (u >= e->n_units) return -1;
    if (e->kind == 4) {
        const xnt_seg_t *seg = xnt_find_seg_by_unit(e, u);
        if (!seg) return -1;
        uint64_t lu = u - seg->unit_base;
        *s = seg->vstart + lu * V7_BLK_BYTES;
        *e2 = *s + V7_BLK_BYTES;
        if (*e2 > seg->vend) *e2 = seg->vend;
        if (*s >= seg->vend) return -1;
        return 0;
    }
    if (e->kind == 1) { uint64_t b = e->shift + u*V7_BLK_BYTES; *s = b; *e2 = b + V7_BLK_BYTES; }
    else { *s = u*e->unit_bytes; *e2 = *s + e->unit_bytes; }
    if (*e2 > e->orig) *e2 = e->orig;
    if (*s >= e->orig) return -1;
    return 0;
}
static int unit_pwritten(entry_t *e, uint64_t u) { return (e->pwritten[u>>3] >> (u&7)) & 1; }
static void unit_mark_pwrote(entry_t *e, uint64_t u) { e->pwritten[u>>3] |= (uint8_t)(1u << (u&7)); }
static void unit_unmark_pwrote(entry_t *e, uint64_t u) { e->pwritten[u>>3] &= (uint8_t)~(1u << (u&7)); }
static int v7_blk_safe(const uint8_t *xbuf, uint64_t o, size_t xsz) {
    const size_t min_blk = sizeof(XenoV7Hdr) + (XENO_V7_BLK / 2) + XENO_V7_BLK;
    if (o > xsz || xsz - o < min_blk) return 0;
    const XenoV7Hdr *h = (const XenoV7Hdr *)(xbuf + o);
    if (h->n_exc > XENO_V7_BLK) return 0;
    if (h->n_exc > 0) {
        if (h->exc_off < min_blk) return 0;
        uint64_t end = o + (uint64_t)h->exc_off + (uint64_t)h->n_exc * sizeof(XenoV7Exc);
        if (end < o || end > xsz) return 0;
        const XenoV7Exc *exc = (const XenoV7Exc *)(xbuf + o + h->exc_off);
        for (uint32_t k = 0; k < h->n_exc; k++) {
            if (exc[k].idx >= XENO_V7_BLK) return 0;
        }
    }
    return 1;
}
static __attribute__((noinline)) int v7_dec_guarded(const uint8_t *xbuf, uint64_t o, size_t xsz, uint16_t *out) {
    if (!v7_blk_safe(xbuf, o, xsz)) return -1;
    sigjmp_buf jb; sigjmp_buf *volatile prev = tl_guard;
    if (sigsetjmp(jb, 0)) { tl_guard = prev; return -1; }
    tl_guard = &jb;
    v7_dec_blk(xbuf + o, out);
    tl_guard = prev;
    return 0;
}
static __attribute__((noinline)) int unit_decode_raw(entry_t *e, uint64_t u) {
    uint64_t s = 0, e2 = 0;
    if (unit_range(e, u, &s, &e2) != 0) return -1;
    int rc = 0;
    if (e->kind == 4) {
        const xnt_seg_t *seg = xnt_find_seg_by_unit(e, u);
        if (!seg) return -1;
        uint64_t lu = u - seg->unit_base;
        size_t len = (size_t)(e2 - s);
        if (seg->kind == 0) {
            memcpy(e->cc_buf, e->xnt_st_hdr + lu * V7_BLK_BYTES, len);
        } else if (seg->kind == 2) {
            uint64_t off = e->xnt_body_off + seg->xnt_off + lu * V7_BLK_BYTES;
            if (off > e->xsz || len > e->xsz - off) rc = -1;
            else memcpy(e->cc_buf, e->xbuf + off, len);
        } else {
            uint64_t po = e->xnt_body_off + seg->xnt_off;
            uint64_t oo = po + seg->payload_len;
            if (oo + (lu + 1) * 8 > e->xsz) return -1;
            uint64_t bo = xnt_u64_le(e->xbuf + oo + lu * 8);
            uint64_t be = (lu + 1 < seg->n_units) ? xnt_u64_le(e->xbuf + oo + (lu + 1) * 8) : seg->payload_len;
            if (be < bo || be > seg->payload_len || po + be > e->xsz) return -1;
            rc = xnt_dec_blk_safe(e->xbuf + po + bo, (size_t)(be - bo), (uint16_t *)e->cc_buf);
        }
    } else if (e->kind == 1) {
        uint64_t o = offs_at(e->xbuf, 24, u);
        if (!v7_blk_safe(e->xbuf, o, e->xsz)) rc = -1;
        else xeno_v7_dec_blk(e->xbuf + o, (uint16_t *)e->cc_buf);
    } else {
        uint64_t o = offs_at(e->xbuf, 20, u);
        size_t cn = (size_t)(e2 - s);
        if (o >= e->xsz) rc = -1;
        else if (decompress_wk(e->xbuf + o, e->xsz - o, e->cc_buf, cn, e->wk) != cn) rc = -1;
    }
    return rc;
}
static int unit_decode(entry_t *e, uint64_t u) { // 0 ok ; utilise cc_buf ; -1 = corrompu/faute
    if (e->cc_unit == (int64_t)u) return 0;
    sigjmp_buf jb; sigjmp_buf *prev = tl_guard;
    e->cc_unit = -1;
    if (sigsetjmp(jb, 0)) { tl_guard = prev; return -1; } // faute DANS le décodeur
    tl_guard = &jb;
    int rc = unit_decode_raw(e, u);
    tl_guard = prev;
    if (rc == 0) e->cc_unit = (int64_t)u;
    return rc;
}
// relâche les pages du conteneur compressé correspondant aux unités [u0, u1) (déjà consommées) :
// mapping privé lecture seule -> MADV_DONTNEED est sûr (un ré-accès relit depuis le fichier)
static void xbuf_release(entry_t *e, uint64_t u0, uint64_t u1) {
    if (e->kind == 4) return;
    if (u1 <= u0 || u1 > e->n_units) return;
    size_t hdr = (e->kind == 1) ? 24 : 20;
    uint64_t a = offs_at(e->xbuf, hdr, u0), b = (u1 < e->n_units) ? offs_at(e->xbuf, hdr, u1) : e->xsz;
    if (a > e->xsz || b > e->xsz || b <= a) return;
    uintptr_t pa = ((uintptr_t)e->xbuf + a + PAGE - 1) & ~(uintptr_t)(PAGE - 1);
    uintptr_t pb = ((uintptr_t)e->xbuf + b) & ~(uintptr_t)(PAGE - 1);
    if (pb > pa) syscall(__NR_madvise, pa, (size_t)(pb - pa), MADV_DONTNEED);
}
// ------------------------------------------------------------- résidence (lazy)
// Une unité (bloc v7 32 Ko / chunk XN2G) est « résidente » quand ses octets décodés sont dans
// le memfd. Les unités résidentes sont dans une file FIFO bornée à e->win unités ; au-delà,
// la plus ancienne est évincée : pages re-gardées (PROT_NONE) dans tous les mappings, puis
// punch exact à l'octet, puis relâche des pages compressées. Sonore pour tout motif d'accès :
// une donnée non résidente n'est jamais visible (lecture -> re-décodage, mmap -> faute).
static void unit_bounds(entry_t *e, uint64_t u, uint64_t *s, uint64_t *e2) {
    *s = *e2 = 0;
    unit_range(e, u, s, e2);
    if (*e2 > e->orig) *e2 = e->orig;
}
static uint64_t unit_of(entry_t *e, uint64_t off) {
    if (e->kind == 4) {
        const xnt_seg_t *seg = xnt_find_seg_by_off(e, off < e->orig ? off : e->orig - 1);
        if (!seg) return e->n_units - 1;
        uint64_t lu = (off <= seg->vstart) ? 0 : (off - seg->vstart) / V7_BLK_BYTES;
        if (lu >= seg->n_units) lu = seg->n_units - 1;
        return seg->unit_base + lu;
    }
    uint64_t base = (e->kind == 1) ? e->shift : 0;
    uint64_t u = off < base ? 0 : (off - base) / e->unit_bytes;
    return u >= e->n_units ? e->n_units - 1 : u;
}
static void guard_unit_pages(entry_t *e, uint64_t u) {
    uint64_t s, e2; unit_bounds(e, u, &s, &e2);
    uint64_t ps = s & ~(uint64_t)(PAGE-1), pe = (e2 + PAGE-1) & ~(uint64_t)(PAGE-1);
    for (region_t *q = g_regions; q; q = q->next) {
        if (q->e != e) continue;
        uint64_t q0 = q->voff, q1 = q->voff + (q->end - q->start);
        uint64_t lo = ps > q0 ? ps : q0, hi = pe < q1 ? pe : q1;
        if (lo < hi) unguard(q->start + (lo - q0), (size_t)(hi - lo));
    }
}
static void unit_evict(entry_t *e, uint64_t u) {
    if (e->no_punch || !unit_pwritten(e, u)) return;
    guard_unit_pages(e, u);                  // d'abord rendre l'unité invisible...
    uint64_t s, e2; unit_bounds(e, u, &s, &e2);
    punch(e->own_fd, s, e2 - s);             // ...puis libérer ses octets (exactement)
    xbuf_release(e, u, u + 1);
    unit_unmark_pwrote(e, u);
    if (e->cc_unit == (int64_t)u) e->cc_unit = -1;
}
static int hotset_on(void);
static int unit_make_resident(entry_t *e, uint64_t u) {
    if (hotset_on() && !e->fcnt) {
        e->fcnt = calloc(e->n_units, sizeof(uint32_t));
        if (hotset_on() == 2) e->luse = calloc(e->n_units, sizeof(uint64_t));
        if (!e->fcnt || (hotset_on() == 2 && !e->luse)) { free(e->fcnt); free(e->luse); e->fcnt = NULL; e->luse = NULL; }
        // shortcut: fcnt/luse are never freed - entries live for the process lifetime
    }
    if (e->luse) e->luse[u] = ++e->epoch;    // récence rafraîchie même si l'unité est résidente
    if (unit_pwritten(e, u)) return 0;
    if (e->fcnt) e->fcnt[u]++;
    if (unit_decode(e, u) != 0) return -1;
    uint64_t s, e2; unit_bounds(e, u, &s, &e2);
    if (nt_write(e, e->cc_buf, (size_t)(e2 - s), s) != 0) return -1;
    unit_mark_pwrote(e, u);
    if (e->lazy && e->ring && !e->no_punch) {
        if (e->rcnt == e->rcap) { unit_evict(e, e->ring[e->rhead]); e->rhead = (e->rhead + 1) % e->rcap; e->rcnt--; }
        e->ring[(e->rhead + e->rcnt) % e->rcap] = (uint32_t)u; e->rcnt++;
    }
    return 0;
}
// évince les plus anciennes au-delà du budget, sans toucher aux unités épinglées [p0, p1]
// Hot-set : XENO_OS_HOTSET=1 évince l'unité la moins fautée (LFU) ; =2 évince le plus petit
// score fcnt * gamma^(epoch - luse) (aging-LFU). Mesuré : docs/SPEED_REPORT_2026-12-20.md.
static int hotset_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("XENO_OS_HOTSET"); v = s ? atoi(s) : 0; }
    return v;
}
// XENO_OS_HOT_GAMMA : décroissance de l'aging-LFU (défaut 0.85 ; <=0 ou >1 -> défaut)
static double hot_gamma(void) {
    static double g = -1.0;
    if (g < 0.0) {
        const char *s = getenv("XENO_OS_HOT_GAMMA");
        g = s ? strtod(s, NULL) : 0.85;
        if (!(g > 0.0 && g <= 1.0)) g = 0.85;   // NaN inclus
    }
    return g;
}
static double hot_score(entry_t *e, uint64_t v) {
    double age = (e->epoch >= e->luse[v]) ? (double)(e->epoch - e->luse[v]) : 0.0;
    return (double)e->fcnt[v] * pow(hot_gamma(), age);
}
static void evict_excess(entry_t *e, uint64_t p0, uint64_t p1) {
    if (!e->lazy || !e->ring || e->no_punch) return;
    while (e->rcnt > e->win) {
        uint64_t u = e->ring[e->rhead];
        if (u >= p0 && u <= p1) break;       // les épinglées sont les plus récentes : stop
        int hs = hotset_on();
        if (hs == 2 && e->fcnt && e->luse) {
            // victime = plus petit score aging-LFU (égalité : la plus ancienne)
            uint32_t bi = 0;
            double bs = hot_score(e, u);
            for (uint32_t i = 1; i < e->rcnt; i++) {
                uint64_t v = e->ring[(e->rhead + i) % e->rcap];
                if (v >= p0 && v <= p1) continue;
                double sc = hot_score(e, v);
                if (sc < bs) { bs = sc; bi = i; }
            }
            if (bi) {
                uint32_t tmp = e->ring[e->rhead];
                e->ring[e->rhead] = e->ring[(e->rhead + bi) % e->rcap];
                e->ring[(e->rhead + bi) % e->rcap] = tmp;
            }
            u = e->ring[e->rhead];
        } else if (hs && e->fcnt) {
            // victime = résidente la moins fautée (égalité : la plus ancienne)
            uint32_t bi = 0, bf = e->fcnt[u];
            for (uint32_t i = 1; i < e->rcnt; i++) {
                uint64_t v = e->ring[(e->rhead + i) % e->rcap];
                if (v >= p0 && v <= p1) continue;
                if (e->fcnt[v] < bf) { bf = e->fcnt[v]; bi = i; }
            }
            if (bi) {
                uint32_t tmp = e->ring[e->rhead];
                e->ring[e->rhead] = e->ring[(e->rhead + bi) % e->rcap];
                e->ring[(e->rhead + bi) % e->rcap] = tmp;
            }
            u = e->ring[e->rhead];
        }
        unit_evict(e, u);
        e->rhead = (e->rhead + 1) % e->rcap; e->rcnt--;
    }
}
// rend résidentes les unités couvrant [off, off+n) puis applique le budget. 0 ok, -1 corrompu
// Readahead séquentiel : XENO_OS_RA_UNITS=N (défaut 0 = off) décode N unités de plus quand
// l'accès continue l'unité précédente. Mesuré : docs/SPEED_REPORT_2026-12-20.md.
static int ra_units(void) {
    static int ra = -1;
    if (ra < 0) { const char *v = getenv("XENO_OS_RA_UNITS"); ra = v ? atoi(v) : 0; if (ra < 0) ra = 0; if (ra > 64) ra = 64; }
    return ra;
}
static uint64_t ra_extend(entry_t *e, uint64_t u0, uint64_t u1) {
    const int ra = ra_units();
    if (ra > 0 && e->has_last && u0 == e->last_unit + 1) {
        uint64_t hi = u1 + (uint64_t)ra;
        if (hi >= e->n_units) hi = e->n_units - 1;
        u1 = hi;
    }
    e->last_unit = u1;
    e->has_last = 1;
    return u1;
}
static int entry_ensure(entry_t *e, uint64_t off, size_t n) {
    if (off >= e->orig || n == 0) return 0;
    if ((uint64_t)n > e->orig - off) n = (size_t)(e->orig - off);
    uint64_t u0 = unit_of(e, off), u1 = unit_of(e, off + n - 1);
    u1 = ra_extend(e, u0, u1);
    int rc = 0;
    for (uint64_t u = u0; u <= u1; u++) if (unit_make_resident(e, u) != 0) { rc = -1; break; }
    evict_excess(e, u0, u1);
    return rc;
}
// matérialisation complète (mapping inscriptible, fd hors table) : le fichier sort du mode lazy
static int materialize_all(entry_t *e) {
    e->lazy = 0;                              // plus d'éviction à partir d'ici
    for (uint64_t u = 0; u < e->n_units; u++) if (unit_make_resident(e, u) != 0) return -1;
    return 0;
}
// pread paresseux : par morceaux <= ½ budget, verrou tenu entre ensure et pread (aucune
// éviction concurrente ne peut s'intercaler). Échec de décodage -> EIO, jamais de zéros.
static ssize_t lazy_pread(entry_t *e, int fd, void *buf, size_t n, uint64_t off) {
    if (off >= e->orig || n == 0) return 0;
    if ((uint64_t)n > e->orig - off) n = (size_t)(e->orig - off);
    uint64_t piece_units = e->win / 2 ? e->win / 2 : 1;
    size_t done = 0;
    while (done < n) {
        uint64_t at = off + done, u = unit_of(e, at), ue = u + piece_units - 1, s, e2;
        if (ue >= e->n_units) ue = e->n_units - 1;
        unit_bounds(e, ue, &s, &e2);
        size_t len = n - done;
        if (at + len > e2) len = (size_t)(e2 - at);
        pthread_mutex_lock(&g_lock);
        ssize_t r = -1;
        if (entry_ensure(e, at, len) == 0) r = real_pread64(fd, (uint8_t *)buf + done, len, (off_t)at);
        else errno = EIO;
        pthread_mutex_unlock(&g_lock);
        if (r < 0) return done ? (ssize_t)done : -1;
        done += (size_t)r;
        if ((size_t)r < len) break;
    }
    return (ssize_t)done;
}

// ---------------------------------------------------------------- SIGSEGV lazy
static void chain_old(int sig, siginfo_t *si, void *uctx) {
    struct sigaction *o = (sig == SIGBUS) ? &g_old_bus : &g_old_segv;
    if ((o->sa_flags & SA_SIGINFO) && o->sa_sigaction) { o->sa_sigaction(sig, si, uctx); return; }
    if (!(o->sa_flags & SA_SIGINFO) && o->sa_handler != SIG_DFL && o->sa_handler != SIG_IGN && o->sa_handler) { o->sa_handler(sig); return; }
    signal(sig, SIG_DFL); // retour -> l'instruction refaute -> action par défaut (core)
}
static void lazy_segv(int sig, siginfo_t *si, void *uctx) {
    if (tl_guard) { sigjmp_buf *j = tl_guard; tl_guard = NULL; siglongjmp(*j, 1); } // faute DANS un décodeur
    uintptr_t addr = (uintptr_t)si->si_addr;
    if (sig != SIGSEGV) { chain_old(sig, si, uctx); return; }
    pthread_mutex_lock(&g_lock);
    region_t *r = NULL;
    for (r = g_regions; r; r = r->next) if (addr >= r->start && addr < r->end) break;
    if (!r) { pthread_mutex_unlock(&g_lock); chain_old(sig, si, uctx); return; }
    entry_t *e = r->e;
    uint64_t rlen = r->end - r->start;
    uint64_t v = r->voff + (addr - r->start);
    // unité fautive, étendue aux pages entières qui la recouvrent (frontières non alignées : shift=1)
    uint64_t s, e2; unit_bounds(e, unit_of(e, v < e->orig ? v : e->orig - 1), &s, &e2);
    uint64_t ps = s & ~(uint64_t)(PAGE-1), pe = (e2 + PAGE-1) & ~(uint64_t)(PAGE-1);
    if (ps < r->voff) ps = r->voff;
    if (pe > r->voff + rlen) pe = r->voff + ((rlen + PAGE-1) & ~(uint64_t)(PAGE-1));
    uint64_t ua = unit_of(e, ps), ub = unit_of(e, (pe < e->orig ? pe : e->orig) - 1);
    const uint64_t ra_hi = ra_extend(e, ua, ub);   // readahead : décoder en plus, sans mprotect
    int ok = 1;
    for (uint64_t u = ua; u <= ra_hi; u++) if (unit_make_resident(e, u) != 0) { ok = 0; break; }
    if (ok) {
        evict_excess(e, ua, ra_hi);           // ne peut re-garder aucune page de [ps, pe)
        syscall(__NR_mprotect, r->start + (ps - r->voff), (size_t)(pe - ps), PROT_READ);
        pthread_mutex_unlock(&g_lock);
        return;
    }
    // décodage impossible (conteneur corrompu) : SIGBUS, comme un mmap sur un disque en erreur
    pthread_mutex_unlock(&g_lock);
    static const char m[] = "libxenofs: unite corrompue sous mmap -> SIGBUS\n";
    (void)!write(2, m, sizeof m - 1);
    signal(SIGBUS, SIG_DFL); raise(SIGBUS);
}

// ------------------------------------------------------------------ table fd
static entry_t *tab_find(int fd) { return (fd >= 0 && fd < MAX_ENTRIES) ? g_tab[fd] : NULL; }
static void entry_release_resources(entry_t *e) {
    if (e->ntmap) {
        uint64_t len = (e->orig + 4095u) & ~(uint64_t)4095;
        real_munmap(e->ntmap, (size_t)len);
        e->ntmap = NULL;
    }
    if (e->xbuf) real_munmap(e->xbuf, e->xsz);
    if (e->own_fd >= 0 && e->own_fd != e->memfd) real_close(e->own_fd); // le memfd "app" est fermé par l'app elle-même
    free(e->wk); free(e->cc_buf); free(e->pwritten); free(e->ring);
    free(e->fcnt); free(e->luse);
    free(e->xnt_segs); free(e->xnt_st_hdr);
    // purge des régions restantes (sécurité)
    region_t **pp = &g_regions;
    while (*pp) { if ((*pp)->e == e) { region_t *d = *pp; *pp = d->next; free(d); } else pp = &(*pp)->next; }
    free(e);
}
static void entry_free_if_dead(entry_t *e) {
    if (e->fdrefs == 0 && e->maprefs == 0) entry_release_resources(e);
}
static void tab_set(int fd, entry_t *e) {
    if (fd < 0 || fd >= MAX_ENTRIES) return;
    entry_t *old = g_tab[fd];
    g_tab[fd] = e;
    if (e) e->fdrefs++;
    if (old && old != e) {
        old->fdrefs--;
        entry_free_if_dead(old);
    }
}

// ----------------------------------------------------------- gestion fork()
static int ptr_seen(entry_t **seen, int nseen, entry_t *e) {
    for (int i = 0; i < nseen; i++) if (seen[i] == e) return 1;
    return 0;
}
static void atfork_prepare(void) {
    pthread_mutex_lock(&g_lock);
    entry_t *seen[MAX_ENTRIES]; int nseen = 0;
    for (int fd = 0; fd < MAX_ENTRIES; fd++) {
        entry_t *e = g_tab[fd];
        if (!e || !e->lazy || ptr_seen(seen, nseen, e)) continue;
        seen[nseen++] = e;
        if (e->maprefs > 0) e->no_punch = 1; // mappings partagés : éviction interdite après fork
    }
    for (region_t *r = g_regions; r; r = r->next) {
        if (r->e && r->e->lazy) r->e->no_punch = 1;
    }
}
static void atfork_parent(void) {
    pthread_mutex_unlock(&g_lock);
}
static void atfork_child(void) {
    pthread_mutex_unlock(&g_lock);
    entry_t *seen[MAX_ENTRIES]; int nseen = 0;
    for (int fd = 0; fd < MAX_ENTRIES; fd++) {
        entry_t *e = g_tab[fd];
        if (!e || !e->lazy || e->no_punch || e->maprefs > 0 || ptr_seen(seen, nseen, e)) continue;
        seen[nseen++] = e;
        // Isole le memfd de l'enfant afin que FALLOC_FL_PUNCH_HOLE dans un processus
        // ne troue jamais silencieusement les unités résidentes de l'autre.
        int new_own = (int)syscall(__NR_memfd_create, "xeno_vfs", MFD_CLOEXEC);
        if (new_own < 0 || syscall(__NR_ftruncate, new_own, (off_t)e->orig) != 0) {
            if (new_own >= 0) syscall(__NR_close, new_own);
            e->no_punch = 1;
            continue;
        }
        char pbuf[64];
        snprintf(pbuf, sizeof pbuf, "/proc/self/fd/%d", new_own);
        int new_ro = (int)syscall(__NR_openat, AT_FDCWD, pbuf, O_RDONLY | O_CLOEXEC);
        int src_fd = (new_ro >= 0) ? new_ro : new_own;
        int old_own_in_tab = 0;
        for (int j = 0; j < MAX_ENTRIES; j++) {
            if (g_tab[j] != e) continue;
            if (j == e->own_fd) old_own_in_tab = 1;
            off_t pos = (off_t)syscall(__NR_lseek, j, 0, SEEK_CUR);
            int fdfl = (int)syscall(__NR_fcntl, j, F_GETFD, 0);
            int dflags = (fdfl >= 0 && (fdfl & FD_CLOEXEC)) ? O_CLOEXEC : 0;
            syscall(__NR_dup3, src_fd, j, dflags);
            if (pos > 0) syscall(__NR_lseek, j, pos, SEEK_SET);
        }
        if (new_ro >= 0) syscall(__NR_close, new_ro);
        if (e->ntmap) {
            uint64_t len = (e->orig + 4095u) & ~(uint64_t)4095;
            syscall(__NR_munmap, e->ntmap, (size_t)len);
            e->ntmap = NULL;
        }
        if (e->own_fd >= 0 && !old_own_in_tab) syscall(__NR_close, e->own_fd);
        e->own_fd = new_own;
        if (e->pwritten) memset(e->pwritten, 0, (size_t)(e->n_units / 8) + 1);
        e->rhead = 0; e->rcnt = 0; e->cc_unit = -1; e->has_last = 0;
        if (e->kind == 1 && e->shift == 1) pw(e->own_fd, e->xbuf + 24 + e->n_units * 8, 1, 0);
    }
}

static int fmt_xeno_path(const char *path, char *out, size_t cap) {
    if (!path || !path[0]) return 0;
    size_t plen = strlen(path);
    if (plen >= 5 && !strcmp(path + plen - 5, ".xeno")) return 0;
    int n = snprintf(out, cap, "%s.xeno", path);
    return (n > 0 && (size_t)n < cap);
}

// ------------------------------------------------- création d'entrée depuis .xeno
// conteneur mappé en lecture seule (page cache, évictable par le noyau) : jamais chargé en RAM
// d'un bloc -> le lazy tient même quand le .xeno compressé dépasse lui-même la RAM.
static size_t xeno_payload_start(const uint8_t *b, size_t sz) {
    if (sz >= 24 && !memcmp(b, XENO_MAGIC_V2, 4)) {
        uint64_t nblk = 0; memcpy(&nblk, b + 16, 8);
        if (nblk <= (sz - 24) / 8) return 24 + (size_t)nblk * 8 + 1;
    } else if (sz >= 20 && !memcmp(b, XENO_MAGIC_GEN, 4)) {
        uint32_t nchk = 0; memcpy(&nchk, b + 16, 4);
        if ((uint64_t)nchk <= (sz - 20) / 8) return 20 + (size_t)nchk * 8;
    } else if (sz >= 20 && !memcmp(b, XENO_MAGIC_V1, 4)) {
        uint64_t nblk = 0; memcpy(&nblk, b + 12, 8);
        if (nblk <= (sz - 20) / 8) return 20 + (size_t)nblk * 8;
    } else if (sz >= 13 && !memcmp(b, "XN27", 4)) {
        return (b[4] & 0x80) ? 13 : 9;
    }
    return 0;
}

static uint8_t *slurp_xeno_try_heal(int fd, uint8_t *b, size_t sz, const char *xpath) {
    const char *hs = getenv("XENO_OS_HEAL");
    if (!hs || hs[0] != '1') return b;
    char spath[1040];
    int sn = snprintf(spath, sizeof spath, "%s.crc32c", xpath);
    if (sn <= 0 || (size_t)sn >= sizeof spath) return b;
    int sfd = (int)syscall(__NR_openat, AT_FDCWD, spath, O_RDONLY | O_CLOEXEC);
    if (sfd < 0) return b;
    char txt[256];
    ssize_t r = syscall(__NR_pread64, sfd, txt, sizeof txt - 1, (off_t)0);
    real_close(sfd);
    if (r <= 0) return b;
    txt[r] = 0;
    char *end = NULL;
    unsigned long tv = strtoul(txt, &end, 16);
    if (end == txt) return b;
    uint32_t target_crc = (uint32_t)tv;
    if (crc32c(0u, b, sz) == target_crc) return b;

    size_t offs[4];
    size_t k = 0;
    while (k < 4 && end && *end) {
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n' || *end == ',') end++;
        if (!*end) break;
        char *nend = NULL;
        unsigned long long ov = strtoull(end, &nend, 10);
        if (nend == end) break;
        offs[k++] = (size_t)ov;
        end = nend;
    }

    // Re-map private writable CoW page cache (never mutates the on-disk .xeno).
    void *w = real_mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (w == MAP_FAILED) return b;
    uint8_t *wb = (uint8_t *)w;
    int healed = 0;
    if (k > 0) {
        healed = (xeno_crc32c_heal_4bytes(wb, sz, target_crc, offs, k) == 0);
    } else {
        size_t start = (xeno_payload_start(wb, sz) + 3u) & ~(size_t)3u;
        for (size_t i = start; i + 4u <= sz; i += 4u) {
            if (wb[i] == 0u && wb[i + 1u] == 0u && wb[i + 2u] == 0u && wb[i + 3u] == 0u) {
                size_t zoffs[4] = { i, i + 1u, i + 2u, i + 3u };
                if (xeno_crc32c_heal_4bytes(wb, sz, target_crc, zoffs, 4u) == 0) {
                    healed = 1;
                    break;
                }
            }
        }
    }
    if (healed) {
        syscall(__NR_mprotect, wb, sz, PROT_READ);
        real_munmap(b, sz);
        return wb;
    }
    real_munmap(wb, sz);
    return b;
}

static __attribute__((noinline)) uint8_t *slurp_xeno(const char *xpath, size_t *xsz) {
    init_hooks();
    int fd = (int)syscall(__NR_openat, AT_FDCWD, xpath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 20) { real_close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;
    void *b = real_mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (b == MAP_FAILED) { real_close(fd); return NULL; }
    uint8_t *res = slurp_xeno_try_heal(fd, (uint8_t *)b, sz, xpath);
    real_close(fd);
    *xsz = sz;
    return res;
}
static uint64_t xnt_orig_size(const char *path) {
    if (!xnt_wanted() || !path_is_safetensors(path)) return 0;
    char xpath[1024]; snprintf(xpath, sizeof xpath, "%s.xnt", path);
    int fd = (int)syscall(__NR_openat, AT_FDCWD, xpath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    uint8_t mh[8];
    ssize_t r = syscall(__NR_pread64, fd, mh, 8, (off_t)0);
    if (r != 8 || memcmp(mh, XENO_MAGIC_XNT1, 4) != 0) { real_close(fd); return 0; }
    uint32_t hlen = xnt_u32_le(mh + 4);
    if (hlen == 0 || hlen > (64u << 20)) { real_close(fd); return 0; }
    uint8_t *hb = malloc(hlen);
    if (!hb) { real_close(fd); return 0; }
    size_t got = 0;
    while (got < hlen) {
        ssize_t k = syscall(__NR_pread64, fd, hb + got, hlen - got, (off_t)(8 + got));
        if (k <= 0) { free(hb); real_close(fd); return 0; }
        got += (size_t)k;
    }
    real_close(fd);
    xnt_raw_entry_t *ents = NULL; size_t n_ents = 0;
    uint8_t *st_hdr = NULL; uint64_t st_hdr_len = 0, data_bytes = 0, total = 0;
    if (xnt_parse_header(hb, hlen, &ents, &n_ents) == 0 &&
        xnt_build_st_header(ents, n_ents, &st_hdr, &st_hdr_len, &data_bytes) == 0) {
        total = st_hdr_len + data_bytes;
    }
    free(hb); free(ents); free(st_hdr);
    return total;
}
// lit seulement la taille virtuelle (pour stat) ; si out_xpath != NULL, y écrit le chemin du conteneur trouvé
static uint64_t xeno_orig_size_ex(const char *path, char *out_xpath, size_t xcap) {
    if (!path || !path[0]) return 0;       // statx(fd, NULL|"") : sonde Rust std / AT_EMPTY_PATH
    size_t plen = strlen(path);
    if ((plen >= 5 && !strcmp(path + plen - 5, ".xeno")) ||
        (plen >= 4 && !strcmp(path + plen - 4, ".xnt"))) return 0;
    char xpath[1024]; snprintf(xpath, sizeof xpath, "%s.xeno", path);
    int fd = (int)syscall(__NR_openat, AT_FDCWD, xpath, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        uint8_t b[24]; ssize_t r = syscall(__NR_pread64, fd, b, sizeof b, (off_t)0); // en-tête seulement
        real_close(fd);
        if (r >= 13) {
            size_t xsz = (size_t)r;
            uint64_t orig = 0;
            if (!memcmp(b, XENO_MAGIC_V2, 4) && xsz >= 24) memcpy(&orig, b+8, 8);
            else if (!memcmp(b, XENO_MAGIC_GEN, 4) && xsz >= 20) memcpy(&orig, b+4, 8);
            else if (!memcmp(b, XENO_MAGIC_V1, 4) && xsz >= 20) memcpy(&orig, b+4, 8);
            else if (!memcmp(b, "XN27", 4) && xsz >= 13) { if (b[4] & 0x80) memcpy(&orig, b+5, 8); else { uint32_t o; memcpy(&o, b+5, 4); orig = o; } }
            if (orig && out_xpath) snprintf(out_xpath, xcap, "%s", xpath);
            if (orig) return orig;
        }
    }
    uint64_t xo = xnt_orig_size(path);
    if (xo && out_xpath) snprintf(out_xpath, xcap, "%s.xnt", path);
    return xo;
}

// crée l'entrée + memfd (lazy : sans décodage ; eager : décodage complet). retourne fd memfd ou -1
static void install_fault_handler(void);
static int open_xeno(const char *path, int oflags) {
    char xpath[1024];
    size_t xsz = 0; uint8_t *xbuf = NULL;
    int is_xnt_candidate = 0;
    if (fmt_xeno_path(path, xpath, sizeof xpath)) {
        size_t plen = strlen(path);
        if (!(plen >= 4 && !strcmp(path + plen - 4, ".xnt"))) {
            xbuf = slurp_xeno(xpath, &xsz);
        }
    }
    if (!xbuf && xnt_wanted() && path_is_safetensors(path)) {
        int n = snprintf(xpath, sizeof xpath, "%s.xnt", path);
        if (n > 0 && (size_t)n < sizeof xpath) {
            xbuf = slurp_xeno(xpath, &xsz);
            is_xnt_candidate = 1;
        }
    }
    if (!xbuf) return -1;

    entry_t *e = calloc(1, sizeof *e);
    if (!e) { real_munmap(xbuf, xsz); return -ENOMEM; }
    e->memfd = -1; e->own_fd = -1; e->cc_unit = -1;
    int ok = 0;
    if (is_xnt_candidate) {
        if (xsz >= 8 && !memcmp(xbuf, XENO_MAGIC_XNT1, 4)) {
            uint32_t hlen = xnt_u32_le(xbuf + 4);
            if (hlen > 0 && hlen <= (64u << 20) && (uint64_t)8 + hlen <= xsz) {
                uint64_t body_off = (uint64_t)8 + hlen;
                xnt_raw_entry_t *ents = NULL; size_t n_ents = 0;
                if (xnt_parse_header(xbuf + 8, hlen, &ents, &n_ents) == 0) {
                    uint8_t *st_hdr = NULL; uint64_t st_hdr_len = 0, data_bytes = 0;
                    if (xnt_build_st_header(ents, n_ents, &st_hdr, &st_hdr_len, &data_bytes) == 0) {
                        xnt_seg_t *segs = calloc(n_ents + 1, sizeof *segs);
                        if (segs) {
                            uint64_t ucur = 0, vcur = 0;
                            int valid = 1;
                            segs[0].vstart = 0; segs[0].vend = st_hdr_len;
                            segs[0].unit_base = 0;
                            segs[0].n_units = (st_hdr_len + V7_BLK_BYTES - 1) / V7_BLK_BYTES;
                            segs[0].kind = 0;
                            ucur += segs[0].n_units;
                            vcur = st_hdr_len;
                            for (size_t i = 0; i < n_ents; i++) {
                                const xnt_raw_entry_t *re = &ents[i];
                                if (re->offset > xsz - body_off || re->stored_len > xsz - body_off - re->offset) { valid = 0; break; }
                                xnt_seg_t *sg = &segs[i + 1];
                                sg->vstart = vcur; sg->vend = vcur + re->raw_len;
                                sg->unit_base = ucur;
                                sg->xnt_off = re->offset;
                                sg->payload_len = re->payload_len;
                                sg->off_len = re->off_len;
                                sg->stored_len = re->stored_len;
                                sg->n_elems = re->n_elems;
                                if (re->is_bf16) {
                                    uint64_t nb = (re->n_elems + XENO_V7_BLK - 1) / XENO_V7_BLK;
                                    if (re->raw_len != re->n_elems * 2 ||
                                        re->off_len != nb * 8 ||
                                        re->payload_len + re->off_len != re->stored_len || nb == 0) { valid = 0; break; }
                                    sg->kind = 1; sg->n_units = nb;
                                } else {
                                    if (re->stored_len != re->raw_len) { valid = 0; break; }
                                    sg->kind = 2;
                                    sg->n_units = re->raw_len ? (re->raw_len + V7_BLK_BYTES - 1) / V7_BLK_BYTES : 0;
                                }
                                ucur += sg->n_units;
                                vcur = sg->vend;
                            }
                            if (valid && vcur > 0 && vcur <= XNFS_MAX_ORIG) {
                                e->kind = 4; e->orig = vcur; e->n_units = ucur; e->unit_bytes = V7_BLK_BYTES;
                                e->xnt_segs = segs; e->xnt_n_segs = n_ents + 1;
                                e->xnt_st_hdr = st_hdr; e->xnt_st_hdr_len = st_hdr_len; e->xnt_body_off = body_off;
                                st_hdr = NULL; segs = NULL; ok = 1;
                            }
                            free(segs);
                        }
                        free(st_hdr);
                    }
                    free(ents);
                }
            }
        }
    } else if (!memcmp(xbuf, XENO_MAGIC_V2, 4) && xsz >= 24) {
        uint8_t ver = xbuf[4], shift = xbuf[5];
        uint64_t nblk; memcpy(&nblk, xbuf+16, 8);
        memcpy(&e->orig, xbuf+8, 8);
        size_t tab = 24 + (size_t)nblk*8;
        // (orig - shift) doit être pair : un octet de queue isolé n'est pas représentable en XNF2
        // (anciens packers : dernier octet perdu) -> conteneur refusé (EIO) plutôt qu'une donnée fausse
        if (ver == 2 && shift <= 1 && nblk > 0 && nblk <= (xsz - 24) / 8 && xsz >= tab + 1 &&
            ((e->orig - shift) & 1) == 0 &&
            e->orig > shift + (nblk-1)*V7_BLK_BYTES && e->orig <= shift + nblk*V7_BLK_BYTES &&
            e->orig <= XNFS_MAX_ORIG) {
            e->kind = 1; e->n_units = nblk; e->unit_bytes = V7_BLK_BYTES; e->shift = shift; ok = 1;
        }
    } else if (!memcmp(xbuf, XENO_MAGIC_GEN, 4) && xsz >= 20) {
        uint32_t chunk, nchk; memcpy(&chunk, xbuf+12, 4); memcpy(&nchk, xbuf+16, 4);
        memcpy(&e->orig, xbuf+4, 8);
        if (chunk >= 4096 && chunk <= (64u<<20) && nchk > 0 &&
            (uint64_t)nchk <= (xsz - 20) / 8 &&
            e->orig > (uint64_t)(nchk-1)*chunk && e->orig <= (uint64_t)nchk*chunk &&
            e->orig <= XNFS_MAX_ORIG) {
            e->kind = 2; e->n_units = nchk; e->unit_bytes = chunk; ok = 1;
        }
    } else if (!memcmp(xbuf, XENO_MAGIC_V1, 4) && xsz >= 20) {
        uint64_t nblk; memcpy(&nblk, xbuf+12, 8);
        memcpy(&e->orig, xbuf+4, 8);
        if (e->orig % V7_BLK_BYTES == 0 && nblk == e->orig / V7_BLK_BYTES &&
            nblk <= (xsz - 20) / 8 && e->orig <= XNFS_MAX_ORIG) {
            e->kind = 0; e->n_units = nblk; e->unit_bytes = V7_BLK_BYTES; ok = 1;
        }
    } else if (!memcmp(xbuf, "XN27", 4) && xsz >= 13) {
        if (xbuf[4] & 0x80) memcpy(&e->orig, xbuf+5, 8); else { uint32_t o; memcpy(&o, xbuf+5, 4); e->orig = o; }
        if (e->orig > 0 && e->orig <= XN27_MAX_MONO) { e->kind = 3; e->n_units = 1; e->unit_bytes = 0; ok = 1; }
    }
    if (!ok || e->orig == 0) {
        // magie XENO/XNT1 reconnue mais entête incohérent : conteneur corrompu -> EIO (pas « absent »)
        int known = xsz >= 4 && (!memcmp(xbuf, XENO_MAGIC_V2, 4) || !memcmp(xbuf, XENO_MAGIC_GEN, 4) ||
                                 !memcmp(xbuf, XENO_MAGIC_V1, 4) || !memcmp(xbuf, "XN27", 4) ||
                                 !memcmp(xbuf, XENO_MAGIC_XNT1, 4));
        real_munmap(xbuf, xsz); free(e->xnt_segs); free(e->xnt_st_hdr); free(e); return known ? -EIO : -1;
    }

    e->lazy = lazy_wanted() && (e->kind == 1 || e->kind == 2 || e->kind == 4) && e->orig >= lazy_min();
    e->xbuf = xbuf; e->xsz = xsz;
    e->own_fd = (int)syscall(__NR_memfd_create, "xeno_vfs", MFD_CLOEXEC);
    if (e->own_fd < 0 || syscall(__NR_ftruncate, e->own_fd, (off_t)e->orig) != 0) {
        if (e->own_fd >= 0) real_close(e->own_fd);
        real_munmap(xbuf, xsz); free(e->xnt_segs); free(e->xnt_st_hdr); free(e); return -1;
    }
    // Rouvrir le memfd en O_RDONLY réel pour l'appelant (O_CLOEXEC préservé).
    {
        char pbuf[64];
        snprintf(pbuf, sizeof pbuf, "/proc/self/fd/%d", e->own_fd);
        int clo = (oflags & O_CLOEXEC) ? O_CLOEXEC : 0;
        e->memfd = (int)syscall(__NR_openat, AT_FDCWD, pbuf, O_RDONLY | clo);
        if (e->memfd < 0) {
            // fallback si /proc absent : dupliquer avec ou sans FD_CLOEXEC + refus logiciel des écritures
            int dup_cmd = clo ? F_DUPFD_CLOEXEC : F_DUPFD;
            e->memfd = (int)syscall(__NR_fcntl, e->own_fd, dup_cmd, 0);
            if (e->memfd < 0) e->memfd = e->own_fd;
        }
        e->rdonly = 1;
    }
    install_fault_handler(); // garde-faute actif avant tout décodage

    if (e->lazy) {
        e->cc_buf = malloc(e->unit_bytes + 64);
        e->pwritten = calloc((size_t)(e->n_units/8) + 1, 1);
        if (e->kind == 2) e->wk = malloc(WK_SIZE(e->unit_bytes));
        uint64_t w = lazy_window_bytes() / e->unit_bytes;
        if (w < 4) w = 4;
        if (w > e->n_units) w = e->n_units;
        if (w > (1u << 24)) w = 1u << 24;
        e->win = (uint32_t)w; e->rcap = 2 * e->win + 8;
        e->ring = malloc((size_t)e->rcap * sizeof *e->ring);
        if (!e->cc_buf || !e->pwritten || !e->ring || (e->kind == 2 && !e->wk)) goto fail;
        if (e->kind == 1 && e->shift == 1) pw(e->own_fd, xbuf + 24 + e->n_units*8, 1, 0); // octet de tête
    } else {
        // eager : décodage complet
        if (e->kind == 4) {
            void *m = mmap(NULL, (size_t)e->orig, PROT_READ|PROT_WRITE, MAP_SHARED, e->own_fd, 0);
            if (m == MAP_FAILED) goto fail;
            memcpy(m, e->xnt_st_hdr, (size_t)e->xnt_st_hdr_len);
            int bad = 0;
            for (size_t si = 1; si < e->xnt_n_segs && !bad; si++) {
                const xnt_seg_t *sg = &e->xnt_segs[si];
                if (sg->kind == 2) {
                    uint64_t len = sg->vend - sg->vstart;
                    memcpy((uint8_t *)m + sg->vstart, xbuf + e->xnt_body_off + sg->xnt_off, (size_t)len);
                } else {
                    uint64_t po = e->xnt_body_off + sg->xnt_off;
                    uint64_t oo = po + sg->payload_len;
                    #pragma omp parallel for schedule(static)
                    for (int64_t b = 0; b < (int64_t)sg->n_units; b++) {
                        if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) continue;
                        uint64_t bo = xnt_u64_le(xbuf + oo + (uint64_t)b * 8);
                        uint64_t be = ((uint64_t)b + 1 < sg->n_units) ? xnt_u64_le(xbuf + oo + ((uint64_t)b + 1) * 8) : sg->payload_len;
                        if (be < bo || be > sg->payload_len || po + be > xsz) {
                            __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                            continue;
                        }
                        uint16_t tmp[XENO_V7_BLK];
                        if (xnt_dec_blk_safe(xbuf + po + bo, (size_t)(be - bo), tmp) != 0) {
                            __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                            continue;
                        }
                        uint64_t at = sg->vstart + (uint64_t)b * V7_BLK_BYTES;
                        uint64_t len = sg->vend - at; if (len > V7_BLK_BYTES) len = V7_BLK_BYTES;
                        memcpy((uint8_t *)m + at, tmp, (size_t)len);
                    }
                }
            }
            munmap(m, (size_t)e->orig);
            if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) goto fail;
        } else if (e->kind == 3) {
            uint8_t *tmp = malloc((size_t)e->orig + 64);
            if (!tmp) goto fail;
            volatile size_t got = 0;
            { sigjmp_buf jb; sigjmp_buf *volatile prev = tl_guard;
              if (sigsetjmp(jb, 0) == 0) { tl_guard = &jb; got = xeno_decompress_auto(xbuf, xsz, tmp); }
              tl_guard = prev; }
            if (got != e->orig || pw(e->own_fd, tmp, (size_t)e->orig, 0) != (ssize_t)e->orig) { free(tmp); goto fail; }
            free(tmp);
        } else if (e->kind == 2) {
            e->wk = malloc(WK_SIZE(e->unit_bytes));
            e->cc_buf = malloc(e->unit_bytes + 64);
            e->pwritten = calloc((size_t)(e->n_units/8) + 1, 1);
            if (!e->wk || !e->cc_buf || !e->pwritten) goto fail;
            for (uint64_t u = 0; u < e->n_units; u++) { // décodage complet, sans punch
                if (unit_decode(e, u) != 0) goto fail;
                uint64_t s0 = 0, e20 = 0; unit_range(e, u, &s0, &e20);
                if (pw(e->own_fd, e->cc_buf, (size_t)(e20 - s0), s0) != (ssize_t)(e20 - s0)) goto fail;
                unit_mark_pwrote(e, u);
            }
        } else {
            // XNFS v1 / XNF2 : blocs parallèles vers mapping pad-then-truncate (avec garde v7 + sigsetjmp par thread)
            uint64_t pad = ((e->orig + V7_BLK_BYTES - 1) / V7_BLK_BYTES) * V7_BLK_BYTES;
            if (pad > e->orig) syscall(__NR_ftruncate, e->own_fd, (off_t)pad);
            void *m = mmap(NULL, (size_t)pad, PROT_READ|PROT_WRITE, MAP_SHARED, e->own_fd, 0);
            if (m == MAP_FAILED) goto fail;
            int bad = 0;
            if (e->kind == 0) {
                #pragma omp parallel for schedule(static)
                for (int64_t b = 0; b < (int64_t)e->n_units; b++) {
                    if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) continue;
                    uint64_t o = offs_at(xbuf, 20, (uint64_t)b);
                    if (v7_dec_guarded(xbuf, o, xsz, (uint16_t *)m + b*V7_BLK) != 0)
                        __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                }
            } else {
                if (e->shift == 1) ((uint8_t *)m)[0] = xbuf[24 + e->n_units*8];
                #pragma omp parallel for schedule(static)
                for (int64_t b = 0; b < (int64_t)e->n_units; b++) {
                    if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) continue;
                    uint64_t o = offs_at(xbuf, 24, (uint64_t)b);
                    uint16_t tmp[V7_BLK];
                    if (v7_dec_guarded(xbuf, o, xsz, tmp) != 0) { // words -> buffer aligné puis memcpy par octets
                        __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                        continue;
                    }
                    uint64_t at = e->shift + (uint64_t)b*V7_BLK_BYTES;
                    size_t wn = (e->orig - at) / 2; if (wn > V7_BLK) wn = V7_BLK;
                    memcpy((uint8_t *)m + at, tmp, wn*2);
                }
            }
            munmap(m, (size_t)pad);
            if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) goto fail;
            if (pad > e->orig) syscall(__NR_ftruncate, e->own_fd, (off_t)e->orig);
        }
    }
    goto done;
fail:
    if (e->memfd >= 0) real_close(e->memfd);
    e->memfd = -1;
    entry_release_resources(e);
    return -EIO; // conteneur présent mais corrompu : EIO, pas ENOENT
done:
    pthread_mutex_lock(&g_lock);
    int registered = 0;
    if (e->memfd >= 0 && e->memfd < MAX_ENTRIES) { // l'entrée est indexée PAR fd
        g_tab[e->memfd] = e; e->fdrefs = 1; registered = 1;
    }
    pthread_mutex_unlock(&g_lock);
    if (!registered) { // fd hors table (rare) : matérialiser et libérer l'entrée + own_fd (zéro fuite)
        int ret_fd = e->memfd;
        if (e->lazy && materialize_all(e) != 0) {
            real_close(ret_fd);
            entry_release_resources(e);
            return -EIO;
        }
        entry_release_resources(e);
        return ret_fd;
    }
    return e->memfd;
}

// fallback commun des hooks open : strictement sur ENOENT (évite le bypass EACCES/EISDIR/EMFILE)
static int open_fallback(int fd, const char *p, int oflags) {
    int se = errno;
    if (se != ENOENT) { errno = se; return fd; }
    int x = open_xeno(p, oflags);
    if (x >= 0) return x;
    errno = (x == -EIO) ? EIO : se;
    return fd;
}
// résolution dirfd -> chemin absolu (best-effort)
static const char *hook_path(int dirfd, const char *path, char *buf, size_t cap) {
    if (!path || path[0] == '/' || dirfd == AT_FDCWD || dirfd < 0) return path;
    char link[64]; snprintf(link, sizeof link, "/proc/self/fd/%d", dirfd);
    ssize_t l = readlink(link, buf, cap-1);
    if (l <= 0) return path;
    buf[l] = 0;
    if (buf[l-1] != '/') snprintf(buf+l, cap-(size_t)l, "/%s", path);
    else snprintf(buf+l, cap-(size_t)l, "%s", path);
    return buf;
}

// ------------------------------------------------------------------- hooks fd
int open(const char *p, int f, ...) {
    init_hooks(); mode_t m = 0;
    if (f & O_CREAT) { va_list a; va_start(a, f); m = (mode_t)va_arg(a, int); va_end(a); }
    int fd = (f & O_CREAT) ? real_open(p, f, m) : real_open(p, f);
    if (fd < 0 && (f & O_ACCMODE) == O_RDONLY) return open_fallback(fd, p, f);
    return fd;
}
int open64(const char *p, int f, ...) {
    init_hooks(); mode_t m = 0;
    if (f & O_CREAT) { va_list a; va_start(a, f); m = (mode_t)va_arg(a, int); va_end(a); }
    int (*fn)(const char *, int, ...) = real_open64 ? real_open64 : real_open;
    int fd = (f & O_CREAT) ? fn(p, f, m) : fn(p, f);
    if (fd < 0 && (f & O_ACCMODE) == O_RDONLY) return open_fallback(fd, p, f);
    return fd;
}
int openat(int d, const char *p, int f, ...) {
    init_hooks(); mode_t m = 0;
    if (f & O_CREAT) { va_list a; va_start(a, f); m = (mode_t)va_arg(a, int); va_end(a); }
    int fd = (f & O_CREAT) ? real_openat(d, p, f, m) : real_openat(d, p, f);
    if (fd < 0 && (f & O_ACCMODE) == O_RDONLY) { char ab[1024]; return open_fallback(fd, hook_path(d, p, ab, sizeof ab), f); }
    return fd;
}
int openat64(int d, const char *p, int f, ...) {
    init_hooks(); mode_t m = 0;
    if (f & O_CREAT) { va_list a; va_start(a, f); m = (mode_t)va_arg(a, int); va_end(a); }
    int (*fn)(int, const char *, int, ...) = real_openat64 ? real_openat64 : real_openat;
    int fd = (f & O_CREAT) ? fn(d, p, f, m) : fn(d, p, f);
    if (fd < 0 && (f & O_ACCMODE) == O_RDONLY) { char ab[1024]; return open_fallback(fd, hook_path(d, p, ab, sizeof ab), f); }
    return fd;
}
// ---- stdio sur fichier lazy : glibc lit via __read interne (non interposable) -> on fournit un
// flux fopencookie dont la lecture passe par lazy_pread. Couvre TOUTES les fonctions stdio
// (fread, fgets, getc, fscanf...). fileno() est interposé : il rend le memfd sous-jacent (posix_fadvise/mmap des consommateurs).
typedef struct { int fd; uint64_t pos; } lzck_t;
static ssize_t lzck_read(void *c, char *buf, size_t n) {
    lzck_t *k = c;
    entry_t *e = tab_find(k->fd);
    ssize_t r = (e && e->lazy) ? lazy_pread(e, k->fd, buf, n, k->pos) : real_pread64(k->fd, buf, n, (off_t)k->pos);
    if (r > 0) k->pos += (uint64_t)r;
    return r;
}
static int lzck_seek(void *c, off64_t *off, int wh) {
    lzck_t *k = c; struct stat st; int64_t base;
    if (wh == SEEK_SET) base = 0; else if (wh == SEEK_CUR) base = (int64_t)k->pos;
    else if (wh == SEEK_END) { if (fstat(k->fd, &st) != 0) return -1; base = st.st_size; }
    else { errno = EINVAL; return -1; }
    if (base + *off < 0) { errno = EINVAL; return -1; }
    k->pos = (uint64_t)(base + *off); *off = (off64_t)k->pos; return 0;
}
// registre des flux fopencookie : fileno() d'un flux cookie vaut -1 chez glibc, mais les
// consommateurs (llama.cpp) font posix_fadvise(fileno(f)) puis mmap(fileno(f)) -> EBADF.
// On rend le memfd sous-jacent pour que mmap passe par le chemin guard-page lazy.
typedef struct { FILE *fp; void *cookie; int fd; } lzstream_t;
static lzstream_t g_lzs[128];
static int g_nlzs;
static void lzstream_add(FILE *fp, void *cookie, int fd) {
    pthread_mutex_lock(&g_lock);
    if (g_nlzs < 128) { g_lzs[g_nlzs].fp = fp; g_lzs[g_nlzs].cookie = cookie; g_lzs[g_nlzs].fd = fd; g_nlzs++; }
    pthread_mutex_unlock(&g_lock);
}
static void lzstream_del(void *cookie) {
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < g_nlzs; i++) if (g_lzs[i].cookie == cookie) { g_lzs[i] = g_lzs[--g_nlzs]; break; }
    pthread_mutex_unlock(&g_lock);
}
static int lzstream_fd(FILE *fp) {
    int fd = -1;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < g_nlzs; i++) if (g_lzs[i].fp == fp) { fd = g_lzs[i].fd; break; }
    pthread_mutex_unlock(&g_lock);
    return fd;
}
int fileno(FILE *fp) {
    init_hooks();
    int fd = lzstream_fd(fp);
    return fd >= 0 ? fd : real_fileno(fp);
}
static void lzstream_del(void *cookie);
static int lzck_close(void *c) { lzstream_del(c); lzck_t *k = c; int r = close(k->fd); free(k); return r; }
static FILE *lazy_stream(int fd, const char *m) { // NULL si fd non lazy ou mode inscriptible
    entry_t *e = tab_find(fd);
    if (!e || !e->lazy || !m || m[0] != 'r' || strchr(m, '+')) return NULL;
    lzck_t *k = malloc(sizeof *k); if (!k) return NULL;
    off_t cur = (off_t)syscall(__NR_lseek, fd, 0, SEEK_CUR);
    k->fd = fd; k->pos = cur > 0 ? (uint64_t)cur : 0;
    cookie_io_functions_t io = { lzck_read, NULL, lzck_seek, lzck_close };
    FILE *fp = fopencookie(k, "r", io);
    if (!fp) free(k); else lzstream_add(fp, k, fd);
    return fp;
}
FILE *fdopen(int fd, const char *m) {
    init_hooks();
    FILE *fp = lazy_stream(fd, m);
    return fp ? fp : real_fdopen(fd, m);
}
FILE *fopen(const char *p, const char *m) {
    init_hooks();
    FILE *fp = real_fopen(p, m);
    if (!fp && errno == ENOENT && m && m[0] == 'r') {
        int oflags = O_RDONLY | (strchr(m, 'e') ? O_CLOEXEC : 0);
        int x = open_fallback(-1, p, oflags);
        if (x >= 0) { fp = lazy_stream(x, m); if (!fp) fp = real_fdopen(x, m); if (!fp) close(x); }
    }
    return fp;
}
FILE *fopen64(const char *p, const char *m) { return fopen(p, m); }

ssize_t read(int fd, void *buf, size_t n) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (!e || !e->lazy) return real_read(fd, buf, n);
    off_t cur = (off_t)syscall(__NR_lseek, fd, 0, SEEK_CUR);
    if (cur < 0 || n == 0 || (uint64_t)cur >= e->orig) return real_read(fd, buf, n);
    ssize_t r = lazy_pread(e, fd, buf, n, (uint64_t)cur); // jamais de zéros silencieux (EIO)
    if (r > 0) syscall(__NR_lseek, fd, cur + r, SEEK_SET);
    return r;
}
ssize_t pread64(int fd, void *buf, size_t n, off_t off) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (!e || !e->lazy || off < 0 || (uint64_t)off >= e->orig || n == 0) return real_pread64(fd, buf, n, off);
    return lazy_pread(e, fd, buf, n, (uint64_t)off);
}
ssize_t pread(int fd, void *buf, size_t n, off_t off) { return pread64(fd, buf, n, off); }
static ssize_t lazy_readv(entry_t *e, int fd, const struct iovec *iov, int iovcnt, int64_t *poff) {
    if (iovcnt < 0) { errno = EINVAL; return -1; }
    if (iovcnt == 0) return 0;
    int64_t cur = poff ? *poff : (int64_t)syscall(__NR_lseek, fd, 0, SEEK_CUR);
    if (cur < 0) { errno = EINVAL; return -1; }
    ssize_t total = 0;
    for (int i = 0; i < iovcnt; i++) {
        if (iov[i].iov_len == 0) continue;
        if ((uint64_t)cur >= e->orig) break;
        ssize_t r = lazy_pread(e, fd, iov[i].iov_base, iov[i].iov_len, (uint64_t)cur);
        if (r < 0) return total > 0 ? total : -1;
        total += r;
        cur += r;
        if ((size_t)r < iov[i].iov_len) break;
    }
    if (!poff && total > 0) syscall(__NR_lseek, fd, (off_t)cur, SEEK_SET);
    return total;
}
ssize_t readv(int fd, const struct iovec *iov, int iovcnt) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->lazy) return lazy_readv(e, fd, iov, iovcnt, NULL);
    return real_readv ? real_readv(fd, iov, iovcnt) : syscall(__NR_readv, fd, iov, iovcnt);
}
ssize_t preadv64(int fd, const struct iovec *iov, int iovcnt, off64_t off) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->lazy && off >= 0) { int64_t o = (int64_t)off; return lazy_readv(e, fd, iov, iovcnt, &o); }
    return real_preadv64 ? real_preadv64(fd, iov, iovcnt, off) : syscall(__NR_preadv, fd, iov, iovcnt, off);
}
ssize_t preadv(int fd, const struct iovec *iov, int iovcnt, off_t off) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->lazy && off >= 0) { int64_t o = (int64_t)off; return lazy_readv(e, fd, iov, iovcnt, &o); }
    return real_preadv ? real_preadv(fd, iov, iovcnt, off) : syscall(__NR_preadv, fd, iov, iovcnt, off);
}
// Défense en profondeur si /proc/self/fd était indisponible lors de la réouverture O_RDONLY
ssize_t write(int fd, const void *buf, size_t n) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->rdonly) { errno = EBADF; return -1; }
    return real_write ? real_write(fd, buf, n) : syscall(__NR_write, fd, buf, n);
}
ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->rdonly) { errno = EBADF; return -1; }
    return real_pwrite ? real_pwrite(fd, buf, n, off) : syscall(__NR_pwrite64, fd, buf, n, off);
}
ssize_t pwrite64(int fd, const void *buf, size_t n, off64_t off) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->rdonly) { errno = EBADF; return -1; }
    return real_pwrite64 ? real_pwrite64(fd, buf, n, off) : syscall(__NR_pwrite64, fd, buf, n, off);
}
int ftruncate(int fd, off_t len) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->rdonly) { errno = EINVAL; return -1; }
    return real_ftruncate ? real_ftruncate(fd, len) : (int)syscall(__NR_ftruncate, fd, len);
}
int ftruncate64(int fd, off64_t len) {
    init_hooks();
    entry_t *e = tab_find(fd);
    if (e && e->rdonly) { errno = EINVAL; return -1; }
    return real_ftruncate64 ? real_ftruncate64(fd, len) : (int)syscall(__NR_ftruncate, fd, len);
}
// Copies côté noyau depuis un fd lazy (uutils cat -> splice, GNU cat -> copy_file_range,
// serveurs -> sendfile) : le noyau lirait directement les trous non décodés du memfd.
// Émulation : décodage par lazy_pread puis write/pwrite vers la destination.
// poff == NULL : position courante de fd_in (avancée) ; sinon *poff (fd_in non modifié).
static ssize_t lazy_copy_out(entry_t *e, int fd_in, int64_t *poff, int fd_out, int64_t *poff_out, size_t len) {
    int64_t cur = poff ? *poff : (int64_t)syscall(__NR_lseek, fd_in, 0, SEEK_CUR);
    if (cur < 0) { errno = EINVAL; return -1; }
    if ((uint64_t)cur >= e->orig || len == 0) return 0;
    size_t n = len < (1u << 20) ? len : (1u << 20);
    if (n > e->orig - (uint64_t)cur) n = (size_t)(e->orig - (uint64_t)cur);
    char *buf = malloc(n);
    if (!buf) { errno = ENOMEM; return -1; }
    ssize_t r = lazy_pread(e, fd_in, buf, n, (uint64_t)cur);
    if (r <= 0) { int se = errno; free(buf); errno = se; return r; }
    size_t done = 0;
    while (done < (size_t)r) {
        ssize_t w = poff_out ? pwrite(fd_out, buf + done, (size_t)r - done, (off_t)(*poff_out + (int64_t)done))
                             : write(fd_out, buf + done, (size_t)r - done);
        if (w < 0) { if (errno == EINTR) continue; if (done == 0) { int se = errno; free(buf); errno = se; return -1; } break; }
        done += (size_t)w;
    }
    free(buf);
    if (poff) *poff = cur + (int64_t)done; else syscall(__NR_lseek, fd_in, (off_t)(cur + (int64_t)done), SEEK_SET);
    if (poff_out) *poff_out += (int64_t)done;
    return (ssize_t)done;
}
ssize_t splice(int fd_in, loff_t *off_in, int fd_out, loff_t *off_out, size_t len, unsigned int flags) {
    init_hooks();
    entry_t *e = tab_find(fd_in);
    if (e && e->lazy) return lazy_copy_out(e, fd_in, (int64_t *)off_in, fd_out, (int64_t *)off_out, len);
    if (!real_splice) return syscall(__NR_splice, fd_in, off_in, fd_out, off_out, len, flags);
    return real_splice(fd_in, off_in, fd_out, off_out, len, flags);
}
ssize_t copy_file_range(int fd_in, off64_t *off_in, int fd_out, off64_t *off_out, size_t len, unsigned int flags) {
    init_hooks();
    entry_t *e = tab_find(fd_in);
    if (e && e->lazy) return lazy_copy_out(e, fd_in, (int64_t *)off_in, fd_out, (int64_t *)off_out, len);
    if (!real_copy_file_range) return syscall(__NR_copy_file_range, fd_in, off_in, fd_out, off_out, len, flags);
    return real_copy_file_range(fd_in, off_in, fd_out, off_out, len, flags);
}
ssize_t sendfile64(int out_fd, int in_fd, off64_t *offset, size_t count) {
    init_hooks();
    entry_t *e = tab_find(in_fd);
    if (e && e->lazy) return lazy_copy_out(e, in_fd, (int64_t *)offset, out_fd, NULL, count);
    if (!real_sendfile64) return syscall(__NR_sendfile, out_fd, in_fd, offset, count);
    return real_sendfile64(out_fd, in_fd, offset, count);
}
ssize_t sendfile(int out_fd, int in_fd, off_t *offset, size_t count) {
    return sendfile64(out_fd, in_fd, (off64_t *)offset, count);
}
// variantes fortify (_FORTIFY_SOURCE) : python3 et plusieurs binaires modernes les utilisent
ssize_t __pread64_chk(int fd, void *buf, size_t n, off_t off, size_t buflen) {
    if (n > buflen) __chk_fail();
    return pread64(fd, buf, n, off);
}
ssize_t __pread_chk(int fd, void *buf, size_t n, off_t off, size_t buflen) {
    if (n > buflen) __chk_fail();
    return pread64(fd, buf, n, off);
}
ssize_t __read_chk(int fd, void *buf, size_t n, size_t buflen) {
    if (n > buflen) __chk_fail();
    return read(fd, buf, n);
}

int close(int fd) {
    init_hooks();
    pthread_mutex_lock(&g_lock);
    if (tab_find(fd)) tab_set(fd, NULL); // tab_set calls entry_free_if_dead on the displaced entry
    pthread_mutex_unlock(&g_lock);
    return real_close(fd);
}
int dup(int oldfd) {
    init_hooks();
    int r = real_dup(oldfd);
    if (r >= 0) { pthread_mutex_lock(&g_lock); tab_set(r, tab_find(oldfd)); pthread_mutex_unlock(&g_lock); }
    return r;
}
int dup2(int oldfd, int newfd) {
    init_hooks();
    int r = real_dup2(oldfd, newfd);
    if (r >= 0) { pthread_mutex_lock(&g_lock); tab_set(r, tab_find(oldfd)); pthread_mutex_unlock(&g_lock); }
    return r;
}
int dup3(int oldfd, int newfd, int flags) {
    init_hooks();
    int r = real_dup3(oldfd, newfd, flags);
    if (r >= 0) { pthread_mutex_lock(&g_lock); tab_set(r, tab_find(oldfd)); pthread_mutex_unlock(&g_lock); }
    return r;
}
static int fcntl_common(int (*fn)(int, int, ...), int fd, int cmd, long arg, int kind) {
    int r;
    if (kind == 2) r = fn(fd, cmd, (void *)arg);      // pointer-taking cmd (struct flock *, ...)
    else if (kind == 1) r = fn(fd, cmd, (int)arg);    // int-taking cmd
    else r = fn(fd, cmd);                             // no arg
    if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && r >= 0) {
        pthread_mutex_lock(&g_lock); tab_set(r, tab_find(fd)); pthread_mutex_unlock(&g_lock);
    }
    return r;
}
static int fcntl_arg_kind(int cmd) {
    switch (cmd) {
    case F_DUPFD: case F_DUPFD_CLOEXEC: case F_SETFD: case F_SETFL:
    case F_SETOWN: case F_SETSIG: case F_SETLEASE: case F_NOTIFY:
    case F_SETPIPE_SZ: case F_ADD_SEALS:
        return 1;
    case F_GETLK: case F_SETLK: case F_SETLKW:
#ifdef F_OFD_GETLK
    case F_OFD_GETLK: case F_OFD_SETLK: case F_OFD_SETLKW:
#endif
#ifdef F_GETOWN_EX
    case F_GETOWN_EX: case F_SETOWN_EX:
#endif
#ifdef F_GETOWNER_UIDS
    case F_GETOWNER_UIDS:
#endif
#if defined(F_GETLK64) && (F_GETLK64 != F_GETLK)
    case F_GETLK64: case F_SETLK64: case F_SETLKW64:
#endif
        return 2;
    default:
        return 0;
    }
}
int fcntl(int fd, int cmd, ...) {
    init_hooks();
    int kind = fcntl_arg_kind(cmd);
    long arg = 0;
    if (kind) { va_list a; va_start(a, cmd); arg = (kind == 2) ? (long)va_arg(a, void *) : (long)va_arg(a, int); va_end(a); }
    return fcntl_common(real_fcntl, fd, cmd, arg, kind);
}
int fcntl64(int fd, int cmd, ...) {
    init_hooks();
    int (*fn)(int, int, ...) = real_fcntl64 ? real_fcntl64 : real_fcntl;
    int kind = fcntl_arg_kind(cmd);
    long arg = 0;
    if (kind) { va_list a; va_start(a, cmd); arg = (kind == 2) ? (long)va_arg(a, void *) : (long)va_arg(a, int); va_end(a); }
    return fcntl_common(fn, fd, cmd, arg, kind);
}

// ------------------------------------------------------------------ hooks mmap
static void install_fault_handler_once(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = lazy_segv; sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &g_old_segv);
    sigaction(SIGBUS, &sa, &g_old_bus);
}
static void install_fault_handler(void) {
    pthread_once(&g_segv_once, install_fault_handler_once);
}
static void register_region(void *p, size_t len, uint64_t voff, entry_t *e) {
    region_t *r = malloc(sizeof *r);
    r->start = (uintptr_t)p; r->end = r->start + len; r->voff = voff; r->e = e;
    r->next = g_regions; g_regions = r;
    e->maprefs++;
    install_fault_handler();
    unguard(r->start, len);
}
static void *mmap_common(void *a, size_t len, int prot, int flags, int fd, off_t off) {
    void *p = real_mmap(a, len, prot, flags, fd, off);
    if (p == MAP_FAILED || len == 0) return p;
    if ((prot & PROT_READ) && off >= 0) {
        pthread_mutex_lock(&g_lock);
        entry_t *e = tab_find(fd);
        if (e && e->lazy && (prot & PROT_WRITE)) { // mapping inscriptible : tout décoder d'abord
            if (materialize_all(e) != 0) { pthread_mutex_unlock(&g_lock); real_munmap(p, len); errno = EIO; return MAP_FAILED; }
            // le fichier repasse en service plein (plus d'éviction)
        }
        if (e && e->lazy && (uint64_t)off < e->orig) {
            size_t cl = len;
            if ((uint64_t)off + cl > e->orig) cl = (size_t)(e->orig - off);
            register_region(p, cl, (uint64_t)off, e);
        }
        pthread_mutex_unlock(&g_lock);
    }
    return p;
}
// Huge pages sur la fenêtre (XENO_OS_THP=1, défaut off) : une faute de 2 MiB couvre
// 512 unités au lieu d'une. Mesuré : docs/SPEED_REPORT_2026-12-20.md.
static int thp_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("XENO_OS_THP"); v = s ? atoi(s) : 0; }
    return v;
}
void *mmap(void *a, size_t len, int prot, int flags, int fd, off_t off) {
    init_hooks();
    void *p = mmap_common(a, len, prot, flags, fd, off);
    if (p != MAP_FAILED && p && thp_on()) syscall(__NR_madvise, p, len, MADV_HUGEPAGE);
    return p;
}
void *mmap64(void *a, size_t len, int prot, int flags, int fd, off64_t off) {
    init_hooks();
    void *p = mmap_common(a, len, prot, flags, fd, (off_t)off);
    if (p != MAP_FAILED && p && thp_on()) syscall(__NR_madvise, p, len, MADV_HUGEPAGE);
    return p;
}
int munmap(void *a, size_t len) {
    init_hooks();
    pthread_mutex_lock(&g_lock);
    uintptr_t s = (uintptr_t)a, t = s + len;
    region_t **pp = &g_regions;
    while (*pp) {
        region_t *r = *pp;
        if (r->end <= s || r->start >= t) { pp = &r->next; continue; }
        if (r->start < s && r->end > t) { // split milieu
            region_t *r2 = malloc(sizeof *r2);
            if (r2) {
                r2->start = t; r2->end = r->end; r2->voff = r->voff + (t - r->start); r2->e = r->e;
                r2->next = r->next; r->end = s; r->next = r2;
                r->e->maprefs++; // deuxième région : incrémente maprefs (sinon UAF/SIGSEGV)
                pp = &r2->next; continue;
            }
            // En cas d'OOM, on conserve au moins la partie basse ; pas d'UAF.
            r->end = s; pp = &r->next; continue;
        }
        if (r->start < s) { r->end = s; pp = &r->next; continue; }
        if (r->end > t) { uint64_t cut = t - r->start; r->voff += cut; r->start = t; pp = &r->next; continue; }
        // removal complète
        *pp = r->next;
        r->e->maprefs--;
        entry_free_if_dead(r->e);
        free(r);
    }
    pthread_mutex_unlock(&g_lock);
    return real_munmap(a, len);
}

// ------------------------------------------------------------------ hooks stat & access
int stat(const char *p, struct stat *b) {
    init_hooks();
    int rc = real_stat(p, b);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char x[1024];
        uint64_t o = xeno_orig_size_ex(p, x, sizeof x);
        if (o && real_stat(x, b) == 0) { b->st_size = (off_t)o; return 0; }
        errno = se;
    }
    return rc;
}
int stat64(const char *p, struct stat64 *b) {
    init_hooks();
    int rc = real_stat64(p, b);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char x[1024];
        uint64_t o = xeno_orig_size_ex(p, x, sizeof x);
        if (o && real_stat64(x, b) == 0) { b->st_size = (off64_t)o; return 0; }
        errno = se;
    }
    return rc;
}
int lstat(const char *p, struct stat *b) {
    init_hooks();
    int (*fn)(const char *, struct stat *) = real_lstat ? real_lstat : real_stat;
    int rc = fn(p, b);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char x[1024];
        uint64_t o = xeno_orig_size_ex(p, x, sizeof x);
        if (o && fn(x, b) == 0) { b->st_size = (off_t)o; return 0; }
        errno = se;
    }
    return rc;
}
int lstat64(const char *p, struct stat64 *b) {
    init_hooks();
    int (*fn)(const char *, struct stat64 *) = real_lstat64 ? real_lstat64 : real_stat64;
    int rc = fn(p, b);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char x[1024];
        uint64_t o = xeno_orig_size_ex(p, x, sizeof x);
        if (o && fn(x, b) == 0) { b->st_size = (off64_t)o; return 0; }
        errno = se;
    }
    return rc;
}
int fstatat(int d, const char *p, struct stat *b, int flags) {
    init_hooks();
    int rc = real_fstatat(d, p, b, flags);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char ab[1024], x[1024]; const char *hp = hook_path(d, p, ab, sizeof ab);
        uint64_t o = xeno_orig_size_ex(hp, x, sizeof x);
        if (o && (real_fstatat(AT_FDCWD, x, b, flags) == 0 || real_stat(x, b) == 0)) { b->st_size = (off_t)o; return 0; }
        errno = se;
    }
    return rc;
}
#ifdef __linux__
int statx(int d, const char *p, int flags, unsigned int mask, struct statx *b) {
    init_hooks();
    int rc = real_statx(d, p, flags, mask, b);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char ab[1024], x[1024]; const char *hp = hook_path(d, p, ab, sizeof ab);
        uint64_t o = xeno_orig_size_ex(hp, x, sizeof x);
        if (o && real_statx(AT_FDCWD, x, flags, mask, b) == 0) { b->stx_size = (off_t)o; return 0; }
        errno = se;
    }
    return rc;
}
#endif
int access(const char *p, int mode) {
    init_hooks();
    int (*fn)(const char *, int) = real_access;
#ifdef __NR_access
    int rc = fn ? fn(p, mode) : (int)syscall(__NR_access, p, mode);
#else
    int rc = fn ? fn(p, mode) : (int)syscall(__NR_faccessat, AT_FDCWD, p, mode);
#endif
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char x[1024];
        if (xeno_orig_size_ex(p, x, sizeof x)) {
            if (mode & (W_OK | X_OK)) { errno = EACCES; return -1; }
#ifdef __NR_access
            return fn ? fn(x, mode) : (int)syscall(__NR_access, x, mode);
#else
            return fn ? fn(x, mode) : (int)syscall(__NR_faccessat, AT_FDCWD, x, mode);
#endif
        }
        errno = se;
    }
    return rc;
}
int faccessat(int d, const char *p, int mode, int flags) {
    init_hooks();
    int (*fn)(int, const char *, int, int) = real_faccessat;
    int rc = fn ? fn(d, p, mode, flags) : (int)syscall(__NR_faccessat, d, p, mode);
    if (rc != 0 && errno == ENOENT) {
        int se = errno;
        char ab[1024]; const char *hp = hook_path(d, p, ab, sizeof ab);
        char x[1024];
        if (xeno_orig_size_ex(hp, x, sizeof x)) {
            if (mode & (W_OK | X_OK)) { errno = EACCES; return -1; }
            return fn ? fn(AT_FDCWD, x, mode, flags) : (int)syscall(__NR_faccessat, AT_FDCWD, x, mode);
        }
        errno = se;
    }
    return rc;
}
