// test_xeno_uffd.c - deterministic validation of the userfaultfd lazy VFS.
//
// Usage:  test_xeno_uffd [original_file] [window_mb] [gen_mb]
//   original_file : file to pack+serve lazily ("-" or omitted = generate a
//                   deterministic pseudo-random file in the scratch dir).
//   window_mb     : resident decoded budget in MiB (default 1). 0 = unbounded.
//   gen_mb        : size in MiB of the generated file (default 8).
//
// Phases (each on a fresh open, so stats are clean):
//   A. sequential full read of the lazy view, bit-exact vs the original (chunked pread).
//   B. pseudo-random 4 KiB reads, bit-exact vs the original.
// Prints fault count, decode count, eviction count, fault rate and decode throughput.
// Exit 0 iff every byte matched (bit-exact) in both phases.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include "xeno_uffd.h"

#define XLP_PAGE 32768u          // XENO page size (matches osfs/win/_lazy.xlp)
#define CHUNK (64u * 1024u)       // sequential read chunk
#define N_RANDOM 4096             // random-access probes
#define RND_LEN 4096u             // random-access read length

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill_rand(uint8_t *b, size_t n, uint64_t seed) {
    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ULL;   // xorshift64*
    for (size_t i = 0; i < n; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[i] = (uint8_t)(s >> 24); }
}

static uint64_t rng_state = 0x12345678ULL;
static uint32_t rnd32(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 16); }

// Run one phase against a freshly opened lazy view. Returns 0 on bit-exact success.
static int run_phase(const char *xlp, const char *orig, size_t orig_size, size_t window_bytes,
                     int random_phase, const char *label) {
    XenoUffd *x = xlf_open(xlp);
    if (!x) { fprintf(stderr, "%s: xlf_open failed: %s\n", label, strerror(errno)); return 1; }
    void *view = xlf_view(x, window_bytes);
    if (view == MAP_FAILED) { fprintf(stderr, "%s: xlf_view failed: %s\n", label, strerror(errno)); xlf_close(x); return 1; }
    int ofd = open(orig, O_RDONLY);
    if (ofd < 0) { fprintf(stderr, "%s: open orig failed: %s\n", label, strerror(errno)); xlf_close(x); return 1; }

    uint8_t *a = malloc(CHUNK > RND_LEN ? CHUNK : RND_LEN);   // from lazy view
    uint8_t *b = malloc(CHUNK > RND_LEN ? CHUNK : RND_LEN);   // from original (pread)
    int ok = 1; unsigned long long mism = 0;
    double t0 = now_sec();

    if (!random_phase) {
        for (size_t off = 0; off < orig_size; off += CHUNK) {
            size_t n = orig_size - off; if (n > CHUNK) n = CHUNK;
            memcpy(a, (char *)view + off, n);
            if (pread(ofd, b, n, (off_t)off) != (ssize_t)n) { ok = 0; break; }
            if (memcmp(a, b, n)) { mism++; ok = 0; }
        }
    } else {
        for (int i = 0; i < N_RANDOM; i++) {
            size_t off = (orig_size > RND_LEN) ? (size_t)(rnd32()) % (orig_size - RND_LEN) : 0;
            memcpy(a, (char *)view + off, RND_LEN);
            if (pread(ofd, b, RND_LEN, (off_t)off) != (ssize_t)RND_LEN) { ok = 0; break; }
            if (memcmp(a, b, RND_LEN)) { mism++; ok = 0; }
        }
    }
    double dt = now_sec() - t0;

    unsigned long long f = xlf_faults(x), d = xlf_decodes(x), e = xlf_evictions(x);
    double mib = (double)orig_size / 1048576.0;
    printf("[%s] %s  bytes=%llu  window=%zu MiB\n",
           label, ok && !mism ? "BIT-EXACT" : "MISMATCH", (unsigned long long)orig_size, window_bytes >> 20);
    printf("    faults=%llu  decodes=%llu  evictions=%llu  mismatches=%llu\n", f, d, e, mism);
    printf("    fault_rate=%.1f faults/MiB  cache_hit=%.1f%%  decode_throughput=%.1f MiB/s\n",
           f / mib, f ? 100.0 * (double)(f - d) / (double)f : 0.0, (d * (double)XLP_PAGE / 1048576.0) / (dt > 0 ? dt : 1e-9));
    fflush(stdout);
    free(a); free(b); close(ofd); xlf_close(x);
    return ok && !mism ? 0 : 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *orig = argc > 1 ? argv[1] : NULL;
    size_t window_mb = argc > 2 ? (size_t)strtoull(argv[2], NULL, 10) : 1;
    size_t gen_mb = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : 8;
    char gen_orig[256], gen_xlp[256];
    int generated = (!orig || !strcmp(orig, "-"));
    if (generated) {
        // deterministic pseudo-random file
        const char *tmp = getenv("TMPDIR"); if (!tmp) tmp = "/tmp";
        snprintf(gen_orig, sizeof gen_orig, "%s/xeno_uffd_orig.bin", tmp);
        snprintf(gen_xlp, sizeof gen_xlp, "%s/xeno_uffd_test.xlp", tmp);
        orig = gen_orig;
        size_t n = gen_mb * 1024u * 1024u;
        uint8_t *buf = malloc(n); fill_rand(buf, n, 0xC0FFEEULL);
        FILE *f = fopen(gen_orig, "wb"); if (!f) { perror("fopen gen"); return 2; }
        fwrite(buf, 1, n, f); fclose(f); free(buf);
        generated = 1;
    }
    char xlp[256];
    if (generated) strcpy(xlp, gen_xlp);
    else { snprintf(xlp, sizeof xlp, "%s.xlp", orig); }

    struct stat st;
    if (stat(orig, &st) != 0) { fprintf(stderr, "orig not found: %s\n", orig); return 2; }
    size_t orig_size = (size_t)st.st_size;

    printf("== xeno_uffd lazy VFS test ==\n");
    printf("original : %s (%zu bytes)\n", orig, orig_size);
    printf("packing  : page_size=%u -> %s\n", XLP_PAGE, xlp);
    double t0 = now_sec();
    if (xlf_pack(orig, xlp, XLP_PAGE) != 0) { fprintf(stderr, "xlf_pack failed\n"); return 2; }
    struct stat cst; stat(xlp, &cst);
    printf("packed   : %lld bytes (%.1f%% of original) in %.2fs\n",
           (long long)cst.st_size, 100.0 * (double)cst.st_size / (double)orig_size, now_sec() - t0);

    size_t window_bytes = window_mb * 1024u * 1024u;
    int r1 = run_phase(xlp, orig, orig_size, window_bytes, 0, "seq");
    int r2 = run_phase(xlp, orig, orig_size, window_bytes, 1, "rand");

    if (generated) { unlink(gen_orig); unlink(gen_xlp); } else { unlink(xlp); }
    printf("== %s ==\n", (r1 == 0 && r2 == 0) ? "ALL PASS (bit-exact)" : "FAIL");
    return (r1 == 0 && r2 == 0) ? 0 : 1;
}
