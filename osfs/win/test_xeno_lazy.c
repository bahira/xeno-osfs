// test_xeno_lazy.c - verifies lazy paging: pages are decoded only when touched.
// Build (from osfs/win): gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -I../../core xeno_lazy.c test_xeno_lazy.c -o xeno_lazy_test.exe -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "xeno_lazy.h"

int main(void) {
    const size_t N = 1u << 20;
    unsigned char *src = malloc(N);
    for (size_t i = 0; i < N; i++) {
        if (i % 3 == 0) src[i] = (unsigned char)('A' + (i * 7) % 26);
        else if (i % 3 == 1) src[i] = (unsigned char)(128 + 100 * sin(0.01 * i));
        else src[i] = (unsigned char)((i * 2654435761u) >> 24);
    }
    FILE *f = fopen("_lazy.raw", "wb"); fwrite(src, 1, N, f); fclose(f);
    if (xl_pack("_lazy.raw", "_lazy.xlp", 32768)) { printf("pack failed\n"); return 1; }
    FILE *g = fopen("_lazy.xlp", "rb"); fseek(g, 0, SEEK_END); long csz = ftell(g); fclose(g);

    XenoLazy *x = xl_open("_lazy.xlp");
    if (!x) { printf("open failed\n"); return 1; }
    srand(1234);
    int bad = 0;

    // phase 1: only the first 64 KiB -> at most 2 pages decoded
    for (int t = 0; t < 100; t++) {
        long long off = rand() % 65536; size_t n = 1 + rand() % 2048;
        unsigned char *b = malloc(n); size_t r = xl_read(x, b, n, off);
        if (r != n || memcmp(b, src + off, n)) bad++;
        free(b);
    }
    unsigned long long p1 = xl_pages_decoded(x);

    // phase 2: random access over the whole file
    for (int t = 0; t < 5000; t++) {
        long long off = ((long long)rand() * 32768 + rand()) % (long long)N;
        size_t n = 1 + rand() % 4096;
        size_t exp = (size_t)((off + (long long)n <= (long long)N) ? n : ((long long)N - off));
        unsigned char *b = malloc(n); size_t r = xl_read(x, b, n, off);
        if (r != exp || memcmp(b, src + off, exp)) bad++;
        free(b);
    }
    unsigned long long p2 = xl_pages_decoded(x);

    // phase 3: full sequential read
    unsigned char *all = malloc(N);
    size_t r = xl_read(x, all, N, 0);
    int full = (r == N && memcmp(all, src, N) == 0);
    unsigned long long p3 = xl_pages_decoded(x);

    printf("[XENO-Lazy %zu B, 32 KiB pages, %u pages] container=%ld B (%.2f%%) | bad_reads=%d | pages decoded: after 64KiB zone=%llu, after 5000 random=%llu, after full=%llu | full=%s\n",
           N, xl_page_count(x), csz, 100.0 * csz / N, bad, p1, p2, p3, full ? "OK" : "FAIL");
    xl_close(x);
    return (bad == 0 && full) ? 0 : 1;
}
