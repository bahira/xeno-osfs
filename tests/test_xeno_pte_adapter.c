/*
 * test_xeno_pte_adapter.c — Validation & benchmark for XENO-PTE (M1).
 *
 * Tests:
 *   1. 16 MiB BF16 backing (4096 x 2048 matrix, 2048 rows x 4096 cols or 4096x2048).
 *   2. Two serialized XPTE adapters (64 page swaps each), parsed & CRC-32C validated.
 *   3. Exact 0-bit parity (memcmp == 0) of both the full 16 MiB virtual view and
 *      xeno_pte_gemv_bf16() against a memcpy-remapped reference backing.
 *   4. Hot-switch latency measurement (median microseconds over 200 switches).
 *   5. Linux /proc/self/smaps_rollup Private_Dirty == 0 kB check (when readable).
 *   6. Rejection of corrupted CRC-32C, bad magic, bad version, bad page_size,
 *      and out-of-bounds swap indices.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_pte_adapter.h"

static uint32_t g_rng = 0x13579BDFu;
static uint32_t rng_next(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#ifdef __linux__
static long read_private_dirty_kb(void) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long val = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "Private_Dirty:", 14) == 0) {
            val = atol(line + 14);
            break;
        }
    }
    fclose(f);
    return val;
}
#endif

static void make_swaps(XenoPteSwap *swaps, uint32_t n_swaps, uint32_t num_pages, uint32_t seed_off) {
    /* Deterministic bijection-like remaps using distinct virt_page indices. */
    for (uint32_t i = 0; i < n_swaps; i++) {
        uint32_t vp = (i * 53u + seed_off) % num_pages;
        uint32_t pp = (num_pages - 1u - vp + seed_off * 17u) % num_pages;
        swaps[i].virt_page = vp;
        swaps[i].phys_page = pp;
    }
}

static void apply_memcpy_ref(
    uint8_t *dst, const uint8_t *base, size_t page_size, size_t num_pages,
    const XenoPteAdapter *ad) {
    memcpy(dst, base, page_size * num_pages);
    for (uint32_t i = 0; i < ad->num_swaps; i++) {
        memcpy(dst + (size_t)ad->swaps[i].virt_page * page_size,
               base + (size_t)ad->swaps[i].phys_page * page_size,
               page_size);
    }
}

int main(void) {
    const size_t total_bytes = 16u * 1024u * 1024u; /* 16 MiB BF16 */
    size_t os_pg = xeno_pte_os_pagesize();
    size_t page_size = (os_pg >= 16384u) ? os_pg : 16384u; /* works identically on 4 KiB & 16 KiB MMU */
    size_t num_pages = total_bytes / page_size;
    const size_t rows = 2048u;
    const size_t cols = 4096u; /* 2048 * 4096 * 2 = 16 MiB */
    const uint32_t n_swaps = 64u;

    uint8_t *weights = (uint8_t *)malloc(total_bytes);
    uint8_t *ref_buf = (uint8_t *)malloc(total_bytes);
    float *x = (float *)malloc(cols * sizeof(float));
    float *y_pte = (float *)malloc(rows * sizeof(float));
    float *y_ref = (float *)malloc(rows * sizeof(float));
    if (!weights || !ref_buf || !x || !y_pte || !y_ref) {
        fprintf(stderr, "OOM\n");
        return 1;
    }

    /* Realistic small BF16 values (~[-0.5, 0.5]) so GEMV never overflows. */
    uint16_t *w16 = (uint16_t *)weights;
    for (size_t i = 0; i < total_bytes / 2u; i++) {
        uint16_t sign = (uint16_t)((rng_next() & 1u) << 15);
        uint16_t exp = (uint16_t)((120u + (rng_next() % 7u)) << 7);
        uint16_t mant = (uint16_t)(rng_next() & 0x7Fu);
        w16[i] = (uint16_t)(sign | exp | mant);
    }
    for (size_t c = 0; c < cols; c++) {
        x[c] = 0.015625f * (float)((int)(c % 33u) - 16);
    }

    XenoPteSwap sw_a[64], sw_b[64];
    make_swaps(sw_a, n_swaps, (uint32_t)num_pages, 7u);
    make_swaps(sw_b, n_swaps, (uint32_t)num_pages, 19u);

    uint8_t *blob_a = NULL, *blob_b = NULL;
    size_t len_a = 0, len_b = 0;
    if (xeno_pte_serialize_adapter((uint32_t)page_size, (uint32_t)num_pages, sw_a, n_swaps, &blob_a, &len_a) != 0 ||
        xeno_pte_serialize_adapter((uint32_t)page_size, (uint32_t)num_pages, sw_b, n_swaps, &blob_b, &len_b) != 0) {
        fprintf(stderr, "serialize failed\n");
        return 1;
    }

    XenoPteAdapter ad_a, ad_b;
    if (xeno_pte_parse_adapter(blob_a, len_a, &ad_a) != 0 ||
        xeno_pte_parse_adapter(blob_b, len_b, &ad_b) != 0) {
        fprintf(stderr, "parse failed\n");
        return 1;
    }

    /* Validation rejection tests: corrupt CRC, bad magic, bad version, OOB swap, bad page_size. */
    {
        XenoPteAdapter bad;
        uint8_t *corrupt = (uint8_t *)malloc(len_a);
        memcpy(corrupt, blob_a, len_a);
        corrupt[len_a - 1u] ^= 0x01u;
        if (xeno_pte_parse_adapter(corrupt, len_a, &bad) == 0) { fprintf(stderr, "corrupt CRC accepted!\n"); return 1; }
        memcpy(corrupt, blob_a, len_a);
        corrupt[0] = 'Z';
        if (xeno_pte_parse_adapter(corrupt, len_a, &bad) == 0) { fprintf(stderr, "bad magic accepted!\n"); return 1; }
        memcpy(corrupt, blob_a, len_a);
        xeno_pte_wr_u32(corrupt + 4, 99u);
        if (xeno_pte_parse_adapter(corrupt, len_a, &bad) == 0) { fprintf(stderr, "bad version accepted!\n"); return 1; }
        /* Valid CRC but OOB swap index. */
        memcpy(corrupt, blob_a, len_a);
        xeno_pte_wr_u32(corrupt + XENO_PTE_HDR_BYTES, (uint32_t)num_pages);
        uint32_t crc = xeno_pte_crc32c_update(0u, corrupt, 20u);
        crc = xeno_pte_crc32c_update(crc, corrupt + XENO_PTE_HDR_BYTES, len_a - XENO_PTE_HDR_BYTES);
        xeno_pte_wr_u32(corrupt + 20, crc);
        if (xeno_pte_parse_adapter(corrupt, len_a, &bad) == 0) { fprintf(stderr, "OOB swap accepted!\n"); return 1; }
        /* Valid CRC but non-aligned page_size (POSIX). */
        memcpy(corrupt, blob_a, len_a);
        xeno_pte_wr_u32(corrupt + 8, 123u);
        crc = xeno_pte_crc32c_update(0u, corrupt, 20u);
        crc = xeno_pte_crc32c_update(crc, corrupt + XENO_PTE_HDR_BYTES, len_a - XENO_PTE_HDR_BYTES);
        xeno_pte_wr_u32(corrupt + 20, crc);
        if (xeno_pte_parse_adapter(corrupt, len_a, &bad) == 0) { fprintf(stderr, "bad page_size accepted!\n"); return 1; }
        free(corrupt);
    }

    XenoPteStore store, ref_store;
    if (xeno_pte_open(&store, weights, page_size, num_pages) != 0) {
        fprintf(stderr, "xeno_pte_open failed\n");
        return 1;
    }

    /* Check adapter A & B bit-exactness (full bytes + GEMV BF16). */
    const XenoPteAdapter *ads[2] = { &ad_a, &ad_b };
    const char *names[2] = { "adapter_A", "adapter_B" };
    for (int k = 0; k < 2; k++) {
        if (xeno_pte_apply(&store, ads[k]) != 0) { fprintf(stderr, "apply %s failed\n", names[k]); return 1; }
        apply_memcpy_ref(ref_buf, weights, page_size, num_pages, ads[k]);
        for (size_t p = 0; p < num_pages; p++) {
            if (memcmp(xeno_pte_page_ptr(&store, p), ref_buf + p * page_size, page_size) != 0) {
                fprintf(stderr, "byte mismatch %s page %zu\n", names[k], p);
                return 1;
            }
        }
        if (xeno_pte_open(&ref_store, ref_buf, page_size, num_pages) != 0) {
            fprintf(stderr, "ref open failed\n");
            return 1;
        }
        if (xeno_pte_gemv_bf16(&store, x, y_pte, rows, cols) != 0 ||
            xeno_pte_gemv_bf16(&ref_store, x, y_ref, rows, cols) != 0) {
            fprintf(stderr, "gemv failed\n");
            return 1;
        }
        if (memcmp(y_pte, y_ref, rows * sizeof(float)) != 0) {
            fprintf(stderr, "GEMV bit mismatch on %s\n", names[k]);
            return 1;
        }
        xeno_pte_close(&ref_store);
    }

#ifdef __linux__
    long dirty_before = read_private_dirty_kb();
#endif

    /* Benchmark hot-switch latency (200 switches A <-> B, 64 swaps each). */
    const int n_iters = 200;
    double times_us[200];
    for (int i = 0; i < n_iters; i++) {
        const XenoPteAdapter *ad = (i & 1) ? &ad_b : &ad_a;
        double t0 = now_us();
        if (xeno_pte_apply(&store, ad) != 0) return 1;
        times_us[i] = now_us() - t0;
    }
    qsort(times_us, (size_t)n_iters, sizeof(double), cmp_double);
    double med_us = times_us[n_iters / 2];
    double p95_us = times_us[(n_iters * 95) / 100];

    /* Benchmark memcpy baseline (16 MiB copy vs O(64) swaps). */
    double t_mc0 = now_us();
    for (int i = 0; i < 20; i++) {
        apply_memcpy_ref(ref_buf, weights, page_size, num_pages, (i & 1) ? &ad_b : &ad_a);
    }
    double memcpy_us = (now_us() - t_mc0) / 20.0;

#ifdef __linux__
    /* Check Private_Dirty of the actual mapped view in /proc/self/smaps. */
    long view_dirty_kb = -1;
    FILE *sf = fopen("/proc/self/smaps", "r");
    if (sf) {
        char line[512];
        int in_view = 0;
        uintptr_t vaddr = (uintptr_t)store.view;
        uintptr_t vend = vaddr + store.total_bytes;
        while (fgets(line, sizeof line, sf)) {
            unsigned long s0 = 0, s1 = 0;
            if (sscanf(line, "%lx-%lx ", &s0, &s1) == 2) {
                in_view = (s0 >= vaddr && s1 <= vend);
            } else if (in_view && strncmp(line, "Private_Dirty:", 14) == 0) {
                if (view_dirty_kb < 0) view_dirty_kb = 0;
                view_dirty_kb += atol(line + 14);
            }
        }
        fclose(sf);
    }
    printf("XENO-PTE PASS: os_pg=%zu page_size=%zu num_pages=%zu swaps=%u | "
           "switch median=%.1f us p95=%.1f us (memcpy=%.1f us, speedup=%.1fx) | "
           "view_Private_Dirty=%ld kB proc_Private_Dirty=%ld kB | 0-bit diff + CRC32C guards OK\n",
           os_pg, page_size, num_pages, n_swaps,
           med_us, p95_us, memcpy_us, memcpy_us / (med_us > 0.0 ? med_us : 1.0),
           view_dirty_kb, dirty_before);
    if (view_dirty_kb > 0) {
        fprintf(stderr, "FAIL: expected view Private_Dirty == 0 kB, got %ld kB\n", view_dirty_kb);
        return 1;
    }
#else
    printf("XENO-PTE PASS: os_pg=%zu page_size=%zu num_pages=%zu swaps=%u | "
           "switch median=%.1f us p95=%.1f us (memcpy=%.1f us, speedup=%.1fx) | "
           "0-bit diff + CRC32C guards OK\n",
           os_pg, page_size, num_pages, n_swaps,
           med_us, p95_us, memcpy_us, memcpy_us / (med_us > 0.0 ? med_us : 1.0));
#endif

    xeno_pte_close(&store);
    xeno_pte_adapter_free(&ad_a);
    xeno_pte_adapter_free(&ad_b);
    free(blob_a); free(blob_b);
    free(weights); free(ref_buf); free(x); free(y_pte); free(y_ref);
    return 0;
}
