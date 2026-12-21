// xeno_uffd.c - Linux userfaultfd lazy VFS for XENO .xeno (XLP1) containers.
// See xeno_uffd.h for the design. Linux-only. Container format = XLP1 (osfs/win/xeno_lazy.c).
//
// Build (from repo root):
//   gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore -shared -fPIC \
//       osfs/linux/xeno_uffd.c -o osfs/linux/libxeno_uffd.so -lm -lpthread
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <linux/userfaultfd.h>

#include "xeno_core.h"      // xeno_compress_auto / xeno_decompress_auto (AVX2/OpenMP)
#include "xeno_uffd.h"

struct XenoUffd {
    // container, mmap read-only (never fully decoded)
    const uint8_t *blob; size_t blob_len;
    unsigned page_size, n_pages;          // XENO page size / count
    unsigned long long orig_size;         // unpacked file size
    unsigned *off;                        // n_pages+1 absolute offsets (host order)
    // decoded cache, one slot per XENO page; resident[p] <=> cache[p] != NULL
    uint8_t **cache;
    uint8_t *resident;
    unsigned long long *last;             // LRU timestamp per page
    unsigned long long lru_clock;
    unsigned long long n_resident;
    // lazy view + userfaultfd
    void *view; size_t view_len; int viewed;
    int uffd;
    pthread_t handler_th;
    volatile int stop;
    size_t window_bytes;                  // 0 = unbounded
    unsigned max_resident;                // window_bytes / page_size
    // stats
    unsigned long long n_faults, n_decodes, n_evictions;
};

// ---------------------------------------------------------------- pack (XLP1)
// Byte-identical to xl_pack in osfs/win/xeno_lazy.c so containers interoperate.
int xlf_pack(const char *in, const char *out, unsigned page_size) {
    if (!in || !out || page_size == 0) return 1;
    FILE *f = fopen(in, "rb"); if (!f) return 1;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return 1; }
    uint8_t *src = malloc((size_t)sz);
    if (!src || fread(src, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(src); return 1; }
    fclose(f);
    unsigned n_pages = (unsigned)(((size_t)sz + page_size - 1) / page_size);
    uint8_t **comp = calloc(n_pages, sizeof(uint8_t *));
    unsigned *clen = calloc(n_pages, sizeof(unsigned));
    uint8_t *outb = malloc((size_t)page_size * 2 + 4096);
    if (!comp || !clen || !outb) { free(comp); free(clen); free(outb); free(src); return 1; }
    for (unsigned p = 0; p < n_pages; p++) {
        size_t len = (size_t)page_size;
        if ((size_t)(p + 1) * page_size > (size_t)sz) len = (size_t)sz - (size_t)p * page_size;
        uint8_t mode = 0;
        size_t c = xeno_compress_auto(src + (size_t)p * page_size, len, outb, &mode);
        if (c == 0 || c > 0xFFFFFFFFULL) { for (unsigned j = 0; j < p; j++) free(comp[j]); free(comp); free(clen); free(outb); free(src); return 1; }
        comp[p] = malloc(c);
        if (!comp[p]) { for (unsigned j = 0; j < p; j++) free(comp[j]); free(comp); free(clen); free(outb); free(src); return 1; }
        memcpy(comp[p], outb, c); clen[p] = (unsigned)c;
    }
    FILE *g = fopen(out, "wb");
    if (!g) { for (unsigned p = 0; p < n_pages; p++) free(comp[p]); free(comp); free(clen); free(outb); free(src); return 1; }
    fwrite("XLP1", 1, 4, g);
    unsigned hdr[2] = { page_size, n_pages }; fwrite(hdr, 4, 2, g);
    unsigned long long os = (unsigned long long)sz; fwrite(&os, 8, 1, g);
    unsigned off = 4 + 8 + 8 + 4 * (n_pages + 1);
    for (unsigned p = 0; p <= n_pages; p++) { fwrite(&off, 4, 1, g); if (p < n_pages) off += clen[p]; }
    for (unsigned p = 0; p < n_pages; p++) fwrite(comp[p], 1, clen[p], g);
    int werr = fclose(g);
    for (unsigned p = 0; p < n_pages; p++) free(comp[p]);
    free(comp); free(clen); free(outb); free(src);
    return werr == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- open / close
XenoUffd *xlf_open(const char *path) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 20) { close(fd); return NULL; }
    uint8_t hdr[20];
    if (pread(fd, hdr, sizeof hdr, 0) != (ssize_t)sizeof hdr) { close(fd); return NULL; }
    if (memcmp(hdr, "XLP1", 4)) { close(fd); return NULL; }
    unsigned page_size, n_pages; unsigned long long orig_size;
    memcpy(&page_size, hdr + 4, 4);
    memcpy(&n_pages, hdr + 8, 4);
    memcpy(&orig_size, hdr + 12, 8);
    if (page_size == 0 || n_pages == 0 || orig_size == 0 || n_pages == 0xFFFFFFFFU) { close(fd); return NULL; }
    // offset table must lie within the file: 4*(n_pages+1) bytes at offset 20 (64-bit math avoids wrap)
    if (20ULL + 4ULL * ((unsigned long long)n_pages + 1ULL) > (unsigned long long)st.st_size) { close(fd); return NULL; }
    const uint8_t *blob = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (blob == MAP_FAILED) return NULL;
    XenoUffd *x = calloc(1, sizeof *x);
    if (!x) { munmap((void *)blob, (size_t)st.st_size); return NULL; }
    x->blob = blob; x->blob_len = (size_t)st.st_size;
    x->page_size = page_size; x->n_pages = n_pages; x->orig_size = orig_size;
    x->uffd = -1;
    // copy the offset table into host-order u32 (file is little-endian, as in xeno_lazy.c)
    x->off = malloc(((size_t)n_pages + 1) * 4);
    x->cache = calloc(n_pages, sizeof(uint8_t *));
    x->resident = calloc(n_pages, 1);
    x->last = calloc(n_pages, sizeof(unsigned long long));
    if (!x->off || !x->cache || !x->resident || !x->last) { xlf_close(x); return NULL; }
    memcpy(x->off, blob + 20, ((size_t)n_pages + 1) * 4);
    return x;
}

void xlf_close(XenoUffd *x) {
    if (!x) return;
    if (x->viewed) {
        x->stop = 1;
        pthread_join(x->handler_th, NULL);
        munmap(x->view, x->view_len);
        if (x->uffd >= 0) close(x->uffd);
    }
    for (unsigned p = 0; x->cache && p < x->n_pages; p++) free(x->cache[p]);
    free(x->cache); free(x->resident); free(x->last); free(x->off);
    if (x->blob) munmap((void *)x->blob, x->blob_len);
    free(x);
}

size_t xlf_size(const XenoUffd *x) { return (size_t)x->orig_size; }
unsigned xlf_page_count(const XenoUffd *x) { return x->n_pages; }
unsigned xlf_page_size(const XenoUffd *x) { return x->page_size; }
unsigned long long xlf_faults(const XenoUffd *x) { return x->n_faults; }
unsigned long long xlf_decodes(const XenoUffd *x) { return x->n_decodes; }
unsigned long long xlf_evictions(const XenoUffd *x) { return x->n_evictions; }

// ---------------------------------------------------------------- decode / evict
// Decode XENO page p into cache[p] (zero-padded to a full page). Returns 0 on success.
static int decode_page(XenoUffd *x, unsigned p) {
    unsigned long long o0 = x->off[p], o1 = x->off[p + 1];
    unsigned long long tab_end = 20ULL + 4ULL * (x->n_pages + 1); // compressed data starts here
    if (o0 < tab_end || o1 > x->blob_len || o1 < o0) return 1;    // corrupt table
    size_t clen = (size_t)(o1 - o0);
    size_t len = (size_t)x->page_size;
    if ((unsigned long long)(p + 1) * x->page_size > x->orig_size)
        len = (size_t)(x->orig_size - (unsigned long long)p * x->page_size);
    uint8_t *buf = calloc(1, x->page_size);                    // zero padding for short last page
    if (!buf) return 1;
    size_t got = xeno_decompress_auto(x->blob + o0, clen, buf);
    if (got != len) { free(buf); return 1; }                   // corrupt payload
    x->cache[p] = buf;
    return 0;
}

// Evict the least-recently-used resident XENO page (other than `keep`), discarding its
// view pages with MADV_DONTNEED so they re-fault on demand.
static void evict_lru(XenoUffd *x, unsigned keep) {
    int victim = -1; unsigned long long best = ~0ULL;
    for (unsigned p = 0; p < x->n_pages; p++)
        if (x->resident[p] && p != keep && x->last[p] < best) { best = x->last[p]; victim = (int)p; }
    if (victim < 0) return;
    unsigned SP = (unsigned)sysconf(_SC_PAGESIZE);
    unsigned long long start = (unsigned long long)victim * x->page_size;
    unsigned long long end = start + x->page_size;
    if (end > x->orig_size) end = x->orig_size;
    unsigned long long vs = start & ~((unsigned long long)SP - 1);
    unsigned long long ve = (end + SP - 1) & ~((unsigned long long)SP - 1);
    if (ve > x->view_len) ve = x->view_len;
    if (ve > vs) madvise((char *)x->view + vs, (size_t)(ve - vs), MADV_DONTNEED);
    free(x->cache[victim]); x->cache[victim] = NULL;
    x->resident[victim] = 0; x->n_resident--; x->n_evictions++;
}

// ---------------------------------------------------------------- uffd handler
static void handle_fault(XenoUffd *x, unsigned long addr) {
    unsigned SP = (unsigned)sysconf(_SC_PAGESIZE);
    addr &= ~((unsigned long)SP - 1);                          // fault is page-aligned
    unsigned long long delta = (unsigned long long)(addr - (unsigned long)x->view);
    unsigned long long xpage = delta / x->page_size;
    unsigned long long xoff = delta % x->page_size;            // multiple of SP (page_size % SP == 0)
    if (xpage >= x->n_pages) return;
    x->n_faults++;
    if (!x->resident[xpage]) {
        if (x->window_bytes && x->n_resident >= x->max_resident)
            evict_lru(x, (unsigned)xpage);
        if (decode_page(x, (unsigned)xpage)) return;           // corrupt: leave page absent
        x->resident[xpage] = 1; x->n_resident++; x->n_decodes++;
    }
    x->last[xpage] = ++x->lru_clock;
    struct uffdio_copy c = {
        .src = (unsigned long)(x->cache[xpage] + xoff),
        .dst = addr,
        .len = SP,
    };
    if (ioctl(x->uffd, UFFDIO_COPY, &c) < 0)
        fprintf(stderr, "xeno_uffd: UFFDIO_COPY failed: %s\n", strerror(errno));
}

static void *uffd_handler(void *arg) {
    XenoUffd *x = arg;
    struct uffd_msg msg;
    while (!x->stop) {
        struct pollfd pfd = { .fd = x->uffd, .events = POLLIN };
        int pr = poll(&pfd, 1, 100);                           // periodic wake to observe stop
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (pr == 0) continue;
        if (!(pfd.revents & POLLIN)) {                          // error/hangup, not data
            if (pfd.revents & (POLLERR | POLLHUP)) break;
            continue;
        }
        ssize_t r = read(x->uffd, &msg, sizeof msg);            // O_NONBLOCK: never blocks
        if (r == (ssize_t)sizeof msg) {
            if (msg.event != UFFD_EVENT_PAGEFAULT) continue;
            if (msg.arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WP) continue; // we never register WP
            handle_fault(x, (unsigned long)msg.arg.pagefault.address);
        } else if (r < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;    // spurious wakeup / no data
            break;
        } else break;                                           // short read: unexpected
    }
    return NULL;
}

// ---------------------------------------------------------------- view
void *xlf_view(XenoUffd *x, size_t window_bytes) {
    if (!x) { errno = EINVAL; return MAP_FAILED; }
    unsigned SP = (unsigned)sysconf(_SC_PAGESIZE);
    if (x->page_size % SP != 0) { errno = EINVAL; return MAP_FAILED; } // slicing requires page_size % SP == 0
    if (x->orig_size > (unsigned long long)(SIZE_MAX - SP)) { errno = EOVERFLOW; return MAP_FAILED; }
    size_t view_len = ((size_t)x->orig_size + SP - 1) & ~((size_t)SP - 1);
    void *view = mmap(NULL, view_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (view == MAP_FAILED) return MAP_FAILED;
    int uffd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK);
    if (uffd < 0) { munmap(view, view_len); return MAP_FAILED; }
    struct uffdio_api api = { .api = UFFD_API };
    if (ioctl(uffd, UFFDIO_API, &api) < 0) {
        int e = errno; close(uffd); munmap(view, view_len); errno = e; return MAP_FAILED;
    }
    struct uffdio_register reg = { .range = { (unsigned long)view, view_len }, .mode = UFFDIO_REGISTER_MODE_MISSING };
    if (ioctl(uffd, UFFDIO_REGISTER, &reg) < 0) {
        int e = errno; close(uffd); munmap(view, view_len); errno = e; return MAP_FAILED;
    }
    x->view = view; x->view_len = view_len; x->viewed = 1;
    x->uffd = uffd;
    x->window_bytes = window_bytes;
    x->max_resident = window_bytes ? (unsigned)(window_bytes / x->page_size) : 0;
    x->stop = 0;
    if (pthread_create(&x->handler_th, NULL, uffd_handler, x) != 0) {
        close(uffd); munmap(view, view_len);
        x->view = NULL; x->viewed = 0; x->uffd = -1;
        return MAP_FAILED;
    }
    return view;
}
