// xeno_lazy.c - lazy paged store: a .xeno payload is split into pages, each page
// compressed with the XENO auto-router, and decoded only when a read touches it.
// This is the Windows user-mode half of the lazy VFS idea; the kernel/file-system
// half (ProjFS) needs admin rights and the projectedfslib headers, see issue #ProjFS.
// Build: gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore xeno_lazy.c -o xeno_lazy_test.exe -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xeno_core.h"
#include "xeno_lazy.h"

struct XenoLazy {
    unsigned char *blob; size_t blob_len;
    unsigned page_size, n_pages;
    unsigned long long orig_size;
    unsigned *off;                 // n_pages + 1, absolute
    unsigned char **page;          // decoded cache
    unsigned char *decoded;
    unsigned long long n_decoded;
};

int xl_pack(const char *in, const char *out, unsigned page_size) {
    FILE *f = fopen(in, "rb"); if (!f) return 1;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *src = malloc((size_t)sz);
    if (fread(src, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return 1; }
    fclose(f);
    unsigned n_pages = (unsigned)(((size_t)sz + page_size - 1) / page_size);
    unsigned char **comp = malloc(n_pages * sizeof(unsigned char *));
    unsigned *clen = malloc(n_pages * sizeof(unsigned));
    unsigned char *outb = malloc((size_t)page_size * 2 + 4096), *work = malloc((size_t)page_size * 6 + 65536);
    for (unsigned p = 0; p < n_pages; p++) {
        size_t len = (p + 1) * (size_t)page_size <= (size_t)sz ? page_size : (size_t)sz - (size_t)p * page_size;
        uint8_t mode = 0;
        size_t c = xeno_compress_auto(src + (size_t)p * page_size, len, outb, &mode);
        comp[p] = malloc(c); memcpy(comp[p], outb, c); clen[p] = (unsigned)c;
    }
    FILE *g = fopen(out, "wb"); if (!g) return 1;
    fwrite("XLP1", 1, 4, g);
    unsigned hdr[2] = {page_size, n_pages}; fwrite(hdr, 4, 2, g);
    unsigned long long os = (unsigned long long)sz; fwrite(&os, 8, 1, g);
    unsigned off = 4 + 8 + 8 + 4 * (n_pages + 1);
    for (unsigned p = 0; p <= n_pages; p++) { fwrite(&off, 4, 1, g); if (p < n_pages) off += clen[p]; }
    for (unsigned p = 0; p < n_pages; p++) fwrite(comp[p], 1, clen[p], g);
    fclose(g);
    for (unsigned p = 0; p < n_pages; p++) free(comp[p]);
    free(comp); free(clen); free(outb); free(work); free(src);
    return 0;
}

XenoLazy *xl_open(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)sz);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
    fclose(f);
    if (memcmp(b, "XLP1", 4)) { free(b); return NULL; }
    XenoLazy *x = calloc(1, sizeof *x); x->blob = b; x->blob_len = (size_t)sz;
    memcpy(&x->page_size, b + 4, 4); memcpy(&x->n_pages, b + 8, 4);
    memcpy(&x->orig_size, b + 12, 8);
    x->off = malloc((x->n_pages + 1) * 4); memcpy(x->off, b + 20, (x->n_pages + 1) * 4);
    x->page = calloc(x->n_pages, sizeof(unsigned char *));
    x->decoded = calloc(x->n_pages, 1);
    return x;
}
void xl_close(XenoLazy *x) {
    if (!x) return;
    for (unsigned p = 0; p < x->n_pages; p++) free(x->page[p]);
    free(x->page); free(x->decoded); free(x->off); free(x->blob); free(x);
}
size_t xl_size(const XenoLazy *x) { return (size_t)x->orig_size; }
unsigned xl_page_count(const XenoLazy *x) { return x->n_pages; }
unsigned long long xl_pages_decoded(const XenoLazy *x) { return x->n_decoded; }

static const unsigned char *page_ptr(XenoLazy *x, unsigned p) {
    if (!x->decoded[p]) {
        size_t clen = (size_t)x->off[p + 1] - x->off[p];
        size_t len = (p + 1) * (size_t)x->page_size <= x->orig_size ? x->page_size : (size_t)(x->orig_size - (unsigned long long)p * x->page_size);
        x->page[p] = malloc(len);
        xeno_decompress_auto(x->blob + x->off[p], clen, x->page[p]);
        x->decoded[p] = 1; x->n_decoded++;
    }
    return x->page[p];
}

size_t xl_read(XenoLazy *x, void *buf, size_t n, long long off) {
    if (off < 0 || (unsigned long long)off >= x->orig_size) return 0;
    if ((unsigned long long)off + n > x->orig_size) n = (size_t)(x->orig_size - (unsigned long long)off);
    size_t done = 0; unsigned char *dst = buf;
    while (done < n) {
        unsigned p = (unsigned)(((unsigned long long)off + done) / x->page_size);
        size_t po = (size_t)(((unsigned long long)off + done) % x->page_size);
        const unsigned char *pp = page_ptr(x, p);
        size_t len = (p + 1) * (size_t)x->page_size <= x->orig_size ? x->page_size : (size_t)(x->orig_size - (unsigned long long)p * x->page_size);
        size_t take = len - po; if (take > n - done) take = n - done;
        memcpy(dst + done, pp + po, take); done += take;
    }
    return done;
}
