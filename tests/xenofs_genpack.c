// xenofs_genpack.c — génère de GROS modèles virtuels directement au format XENO-OS,
// sans jamais matérialiser l'original (pour tester le mode LAZY : modèles >> RAM).
//
//   gcc -O2 tests/xenofs_genpack.c -o genpack -lm
//   ./genpack xn2g-mix   <out.xeno> <manifest> <gauss_mib> <zero_mib>
//   ./genpack xnf2-gauss <out.xeno> <manifest> <mib>
//
// Manifest (texte) :
//   TOTAL <sha256 du flux virtuel complet>
//   RANGE <offset> <len> <sha256 de cette plage virtuelle>     (échantillons)
// Le contenu gaussien est DÉTERMINISTE (seed fixe) : exposants tirés d'un
// histogramme gaussien bf16, mantisses LCG — généré à ~4 ns/mot.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif
#include "../core/xeno_core.h"
#include "sha256mini.h"

#define UNIT (2u<<20)   // chunk XN2G

static uint32_t st = 0xC0FFEE;
static inline uint32_t rnd(void) { st ^= st<<13; st ^= st>>17; st ^= st<<5; return st; }

// table d'exposants bf16 plausibles pour poids gaussiens sigma=0.02 :
// octets (w>>7) concentrés autour de 0x7A..0x84
static uint8_t exp_tab[256]; static int exp_n;
static void build_exp_table(void) {
    double hist[256] = {0};
    for (int e = 0; e < 256; e++) {
        // gaussienne centrée 0x7F (sigma 2.2) — bornée aux octets réels
        int c = e; if (c > 128) c -= 128; if (c < 0) c += 128; // +- signe bf16
        double x = (double)(c - 128);
        hist[e] = exp(-x*x/(2*2.2*2.2));
        if (e < 116 || (e > 142 && e < 250)) hist[e] = 1e-9;
    }
    double tot = 0; for (int i = 0; i < 256; i++) tot += hist[i];
    double acc = 0; exp_n = 0;
    for (int i = 0; i < 256; i++) { acc += hist[i]/tot; if (acc*256.0 > exp_n) { exp_tab[exp_n++] = (uint8_t)i; } }
    exp_n = 256;
}
static inline void gen_words(uint16_t *w, size_t nw) {
    for (size_t i = 0; i < nw; i++) {
        uint8_t e = exp_tab[(rnd() >> 13) & 0xFF];
        w[i] = (uint16_t)(((uint32_t)e << 7) | (rnd() & 0x7F));
    }
}

static FILE *g_man;
static void manifest_total(const uint8_t d[32]) { char h[65]; sha256_hex(d, h); fprintf(g_man, "TOTAL %s\n", h); }
static void manifest_range(uint64_t off, uint32_t len, const uint8_t d[32]) {
    char h[65]; sha256_hex(d, h); fprintf(g_man, "RANGE %llu %u %s\n", (unsigned long long)off, len, h);
}
static void manifest_sample(void *buf, uint64_t off, uint32_t len) {
    sha256_ctx c; sha256_init(&c); sha256_update(&c, buf, len);
    uint8_t d[32]; sha256_final(&c, d); manifest_range(off, len, d);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s xn2g-mix|xnf2-gauss <out.xeno> <manifest> <gauss_mib> [zero_mib]\n", argv[0]); return 1; }
    const char *mode = argv[1];
    FILE *fo = fopen(argv[2], "wb"); if (!fo) { perror("out"); return 1; }
    g_man = fopen(argv[3], "w"); if (!g_man) { perror("manifest"); return 1; }
    long mib = atol(argv[4]);
    long zero_mib = argc > 5 ? atol(argv[5]) : 0;
    build_exp_table();

    sha256_ctx tot; sha256_init(&tot);
    uint8_t *buf = malloc(UNIT + 64);

    if (!strcmp(mode, "xn2g-mix")) {
        uint64_t nchk = (uint64_t)mib + (uint64_t)zero_mib; // 1 unit = 1 MiB virtuel ? non : chunk=2MiB -> on compose par chunks de 2 MiB
        (void)nchk;
        uint64_t gauss_chunks = ((uint64_t)mib + 1) / 2;   // chunks de 2 MiB
        uint64_t zero_chunks = ((uint64_t)zero_mib + 1) / 2;
        uint64_t n = gauss_chunks + zero_chunks;
        uint64_t orig = n * UNIT;
        uint8_t *cbuf = malloc((size_t)UNIT*2 + 65536);
        uint64_t *offs = malloc((size_t)n * 8);
        fwrite("XN2G", 1, 4, fo); fwrite(&orig, 8, 1, fo);
        uint32_t ch = UNIT; uint32_t nn = (uint32_t)n;
        fwrite(&ch, 4, 1, fo); fwrite(&nn, 4, 1, fo);
        fseek(fo, (long)(20 + n*8), SEEK_SET);
        uint64_t cur = 20 + n*8;
        // SHA des plages échantillons : début, milieu gaussien, milieu zéros, fin
        uint64_t samps[5]; uint32_t slen[5]; int ns = 0;
        samps[ns]=0; slen[ns]=4096; ns++;
        if (gauss_chunks) { samps[ns]=(gauss_chunks-1)*UNIT; slen[ns]=1<<20; ns++; }
        if (zero_chunks) { samps[ns]=gauss_chunks*UNIT; slen[ns]=1<<20; ns++; }
        samps[ns]=orig-4096; slen[ns]=4096; ns++;
        for (uint64_t u = 0; u < n; u++) {
            size_t in = UNIT;
            if (u < gauss_chunks) gen_words((uint16_t *)buf, UNIT/2);
            else memset(buf, 0, UNIT);
            sha256_update(&tot, buf, UNIT);
            for (int k = 0; k < ns; k++) { if (samps[k] == u*UNIT) { sha256_ctx sc=tot; /* copie impossible : recalcul */ } }
            uint8_t md = 0;
            size_t csz = xeno_compress_auto(buf, in, cbuf, &md);
            offs[u] = cur; cur += csz;
            fwrite(cbuf, 1, csz, fo);
        }
        // recalcul des échantillons (2e passe sur le générateur — déterministe)
        st = 0xC0FFEE;
        for (uint64_t u = 0; u < n; u++) {
            if (u < gauss_chunks) gen_words((uint16_t *)buf, UNIT/2); else memset(buf, 0, UNIT);
            for (int k = 0; k < ns; k++) {
                uint64_t rel = samps[k] - u*UNIT;
                if (samps[k] >= u*UNIT && rel < UNIT) manifest_sample(buf + rel, samps[k], slen[k] > UNIT - rel ? (uint32_t)(UNIT - rel) : slen[k]);
            }
        }
        fseek(fo, 20, SEEK_SET); fwrite(offs, 8, (size_t)n, fo);
        uint8_t td[32]; // final du total : attention sha256_final ici utilise tot déjà màj
        // padding final propre : refaire un final à la main (la fonction final modifie tot)
        {
            uint64_t bits = tot.n*8; uint8_t p = 0x80;
            sha256_update(&tot, &p, 1); p = 0;
            while (tot.bl != 56) sha256_update(&tot, &p, 1);
            uint8_t lenb[8]; for (int i2 = 0; i2 < 8; i2++) lenb[i2] = (uint8_t)(bits >> (56 - i2*8));
            memcpy(tot.buf + 56, lenb, 8); sha256_compress(&tot, tot.buf);
            for (int i2 = 0; i2 < 8; i2++) { td[i2*4]=(uint8_t)(tot.h[i2]>>24); td[i2*4+1]=(uint8_t)(tot.h[i2]>>16); td[i2*4+2]=(uint8_t)(tot.h[i2]>>8); td[i2*4+3]=(uint8_t)tot.h[i2]; }
        }
        manifest_total(td);
        printf("xn2g-mix : %llu Mo virtuels (%llu chunks gauss + %llu chunks zeros) -> %s\n",
               (unsigned long long)(n/2), (unsigned long long)gauss_chunks, (unsigned long long)zero_chunks, argv[2]);
    } else if (!strcmp(mode, "xnf2-gauss")) {
        uint64_t nbytes = (uint64_t)mib << 20;
        uint64_t nw = nbytes/2, nblk = (nw + 16383) / 16384;
        uint64_t orig = nbytes;
        // XNF2 v2 : entête 24 o + offs + lead(1 si impair... mib pair => shift 0)
        uint8_t shift = 0;
        uint8_t hdr[24]; memcpy(hdr, "XNF2", 4); hdr[4] = 2; hdr[5] = shift;
        uint16_t flags = 0; memcpy(hdr+6, &flags, 2);
        memcpy(hdr+8, &orig, 8); memcpy(hdr+16, &nblk, 8);
        fwrite(hdr, 1, 24, fo);
        uint64_t *offs = malloc((size_t)nblk*8);
        fseek(fo, (long)(24 + nblk*8), SEEK_SET);
        uint64_t cur = 24 + nblk*8;
        uint16_t *w = malloc(16384*2);
        uint16_t *wlut = malloc((size_t)16384*32*2); // 1 Mo pour calibrer la LUT
        uint8_t *blk = malloc(sizeof(XenoV7Hdr) + 16384/2 + 16384 + 3*16384);
        uint32_t cnt[256] = {0}; uint8_t lut[16]; xeno_v7_lut_vec_t vl[15];
        // LUT calibrée sur 1 Mo de flux
        gen_words(wlut, 16384*32);
        for (size_t i = 0; i < 16384*32; i++) cnt[(wlut[i]>>7)&0xFF]++;
        for (int k = 0; k < 15; k++) { int b = 0; for (int s2 = 1; s2 < 256; s2++) if (cnt[s2] > cnt[b]) b = s2; lut[k] = (uint8_t)b;
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
            vl[k] = _mm256_set1_epi8((char)b);
#else
            vl[k] = (uint8_t)b;
#endif
            cnt[b] = 0; }
        st = 0xC0FFEE; // reset pour determinisme du flux final
        for (uint64_t b = 0; b < nblk; b++) {
            offs[b] = cur;
            gen_words(w, 16384);
            sha256_update(&tot, w, 16384*2);
            uint64_t at = (uint64_t)b*16384*2;
            cur += xeno_v7_enc_blk(w, blk, lut, vl);
            fwrite(blk, 1, ((XenoV7Hdr*)blk)->total_bytes, fo);
            (void)at;
        }
        fseek(fo, 24, SEEK_SET); fwrite(offs, 8, (size_t)nblk, fo);
        // échantillons (2e passe déterministe)
        st = 0xC0FFEE;
        uint64_t samps[4]; uint32_t slen[4]; int ns = 0;
        samps[ns]=0; slen[ns]=4096; ns++;
        samps[ns]=(nblk/2)*32768; slen[ns]=1<<20; ns++;
        samps[ns]=orig-4096; slen[ns]=4096; ns++;
        uint16_t *w2 = malloc(16384*2); uint64_t done = 0;
        for (uint64_t b = 0; b < nblk; b++) {
            gen_words(w2, 16384); done += 32768;
            for (int k = 0; k < ns; k++) {
                uint64_t rel = samps[k] - (done - 32768);
                if (samps[k] >= done-32768 && rel < 32768) {
                    uint32_t L = slen[k] > 32768 - rel ? (uint32_t)(32768 - rel) : slen[k];
                    manifest_sample((uint8_t*)w2 + rel, samps[k], L);
                }
            }
        }
        uint8_t td[32];
        {
            uint64_t bits = tot.n*8; uint8_t p = 0x80;
            sha256_update(&tot, &p, 1); p = 0;
            while (tot.bl != 56) sha256_update(&tot, &p, 1);
            uint8_t lenb[8]; for (int i2 = 0; i2 < 8; i2++) lenb[i2] = (uint8_t)(bits >> (56 - i2*8));
            memcpy(tot.buf + 56, lenb, 8); sha256_compress(&tot, tot.buf);
            for (int i2 = 0; i2 < 8; i2++) { td[i2*4]=(uint8_t)(tot.h[i2]>>24); td[i2*4+1]=(uint8_t)(tot.h[i2]>>16); td[i2*4+2]=(uint8_t)(tot.h[i2]>>8); td[i2*4+3]=(uint8_t)tot.h[i2]; }
        }
        manifest_total(td);
        printf("xnf2-gauss : %lu Mo virtuels, %llu blocs -> %s\n", mib, (unsigned long long)nblk, argv[2]);
    } else { fprintf(stderr, "mode inconnu\n"); return 1; }
    fclose(fo); fclose(g_man);
    return 0;
}
