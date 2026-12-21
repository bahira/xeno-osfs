/*
 * xeno_pte_adapter.h — XENO-PTE zero-copy page-table adapter switching (M1).
 *
 * Clean-room ISO C99 implementation using only public POSIX mmap / Win32 specs
 * and standard Castagnoli CRC-32C (polynomial 0x82F63B78).
 *
 * Binary format ("XPTE", little-endian, 24-byte header + 8 * num_swaps body):
 *   [0..4)   magic     = "XPTE"
 *   [4..8)   version   = 1 (uint32_t)
 *   [8..12)  page_size (uint32_t; >0; POSIX requires multiple of _SC_PAGESIZE)
 *   [12..16) num_pages (uint32_t; >0)
 *   [16..20) num_swaps (uint32_t)
 *   [20..24) crc32c    (uint32_t; CRC-32C over header[0..20) || body)
 *   [24..)   pairs of (uint32_t virt_page, uint32_t phys_page)
 */
#ifndef XENO_PTE_ADAPTER_H
#define XENO_PTE_ADAPTER_H

#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#define XENO_PTE_MAGIC "XPTE"
#define XENO_PTE_VERSION 1u
#define XENO_PTE_HDR_BYTES 24u
#define XENO_PTE_MAX_SWAPS (1u << 20)

typedef struct {
    uint32_t virt_page;
    uint32_t phys_page;
} XenoPteSwap;

typedef struct {
    uint32_t page_size;
    uint32_t num_pages;
    uint32_t num_swaps;
    uint32_t crc32c;
    XenoPteSwap *swaps;
} XenoPteAdapter;

typedef struct {
    size_t os_pg;
    size_t page_size;
    size_t num_pages;
    size_t total_bytes;
#ifndef _WIN32
    int fd;
    void *view;
#else
    uint8_t *backing;
    const uint8_t **page_ptrs;
#endif
} XenoPteStore;

/* Self-contained little-endian helpers & Castagnoli CRC-32C (no global state). */
static inline uint32_t xeno_pte_rd_u32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void xeno_pte_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t xeno_pte_crc32c_update(uint32_t crc, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    uint32_t c = ~crc;
    for (size_t i = 0; i < n; i++) {
        c ^= (uint32_t)p[i];
        for (int k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

static inline size_t xeno_pte_os_pagesize(void) {
#ifndef _WIN32
    long pg = sysconf(_SC_PAGESIZE);
    return (pg > 0) ? (size_t)pg : 4096u;
#else
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t)si.dwPageSize : 4096u;
#endif
}

static inline void xeno_pte_adapter_free(XenoPteAdapter *ad) {
    if (!ad) return;
    free(ad->swaps);
    memset(ad, 0, sizeof *ad);
}

static inline int xeno_pte_serialize_adapter(
    uint32_t page_size, uint32_t num_pages,
    const XenoPteSwap *swaps, uint32_t num_swaps,
    uint8_t **out_buf, size_t *out_len) {
    if (!out_buf || !out_len || page_size == 0u || num_pages == 0u) return -1;
    if (num_swaps > XENO_PTE_MAX_SWAPS) return -1;
    if (num_swaps > 0u && !swaps) return -1;
    size_t len = XENO_PTE_HDR_BYTES + (size_t)num_swaps * 8u;
    uint8_t *b = (uint8_t *)malloc(len);
    if (!b) return -1;
    memcpy(b, XENO_PTE_MAGIC, 4u);
    xeno_pte_wr_u32(b + 4, XENO_PTE_VERSION);
    xeno_pte_wr_u32(b + 8, page_size);
    xeno_pte_wr_u32(b + 12, num_pages);
    xeno_pte_wr_u32(b + 16, num_swaps);
    for (uint32_t i = 0; i < num_swaps; i++) {
        if (swaps[i].virt_page >= num_pages || swaps[i].phys_page >= num_pages) {
            free(b);
            return -1;
        }
        xeno_pte_wr_u32(b + XENO_PTE_HDR_BYTES + (size_t)i * 8u, swaps[i].virt_page);
        xeno_pte_wr_u32(b + XENO_PTE_HDR_BYTES + (size_t)i * 8u + 4u, swaps[i].phys_page);
    }
    uint32_t crc = xeno_pte_crc32c_update(0u, b, 20u);
    if (num_swaps > 0u) {
        crc = xeno_pte_crc32c_update(crc, b + XENO_PTE_HDR_BYTES, (size_t)num_swaps * 8u);
    }
    xeno_pte_wr_u32(b + 20, crc);
    *out_buf = b;
    *out_len = len;
    return 0;
}

static inline int xeno_pte_parse_adapter(const uint8_t *blob, size_t blob_len, XenoPteAdapter *out) {
    if (!blob || !out || blob_len < XENO_PTE_HDR_BYTES) return -1;
    memset(out, 0, sizeof *out);
    if (memcmp(blob, XENO_PTE_MAGIC, 4u) != 0) return -1;
    uint32_t ver = xeno_pte_rd_u32(blob + 4);
    uint32_t page_size = xeno_pte_rd_u32(blob + 8);
    uint32_t num_pages = xeno_pte_rd_u32(blob + 12);
    uint32_t num_swaps = xeno_pte_rd_u32(blob + 16);
    uint32_t expected_crc = xeno_pte_rd_u32(blob + 20);
    if (ver != XENO_PTE_VERSION || page_size == 0u || num_pages == 0u) return -1;
    if (num_swaps > XENO_PTE_MAX_SWAPS) return -1;
    if ((size_t)num_swaps > (blob_len - XENO_PTE_HDR_BYTES) / 8u) return -1;
#ifndef _WIN32
    size_t os_pg = xeno_pte_os_pagesize();
    if ((size_t)page_size < os_pg || ((size_t)page_size % os_pg) != 0u) return -1;
#endif
    uint32_t got_crc = xeno_pte_crc32c_update(0u, blob, 20u);
    if (num_swaps > 0u) {
        got_crc = xeno_pte_crc32c_update(got_crc, blob + XENO_PTE_HDR_BYTES, (size_t)num_swaps * 8u);
    }
    if (got_crc != expected_crc) return -1;

    XenoPteSwap *swaps = NULL;
    if (num_swaps > 0u) {
        swaps = (XenoPteSwap *)malloc((size_t)num_swaps * sizeof(XenoPteSwap));
        if (!swaps) return -1;
        for (uint32_t i = 0; i < num_swaps; i++) {
            uint32_t vp = xeno_pte_rd_u32(blob + XENO_PTE_HDR_BYTES + (size_t)i * 8u);
            uint32_t pp = xeno_pte_rd_u32(blob + XENO_PTE_HDR_BYTES + (size_t)i * 8u + 4u);
            if (vp >= num_pages || pp >= num_pages) {
                free(swaps);
                return -1;
            }
            swaps[i].virt_page = vp;
            swaps[i].phys_page = pp;
        }
    }
    out->page_size = page_size;
    out->num_pages = num_pages;
    out->num_swaps = num_swaps;
    out->crc32c = expected_crc;
    out->swaps = swaps;
    return 0;
}

static inline void xeno_pte_close(XenoPteStore *s) {
    if (!s) return;
#ifndef _WIN32
    if (s->view && s->view != MAP_FAILED && s->total_bytes > 0u) {
        munmap(s->view, s->total_bytes);
    }
    if (s->fd >= 0) close(s->fd);
    memset(s, 0, sizeof *s);
    s->fd = -1;
#else
    free(s->page_ptrs);
    free(s->backing);
    memset(s, 0, sizeof *s);
#endif
}

static inline int xeno_pte_open(XenoPteStore *s, const void *weights, size_t page_size, size_t num_pages) {
    if (!s || !weights || page_size == 0u || num_pages == 0u) return -1;
    if (page_size > SIZE_MAX / num_pages) return -1;
    memset(s, 0, sizeof *s);
    s->os_pg = xeno_pte_os_pagesize();
    s->page_size = page_size;
    s->num_pages = num_pages;
    s->total_bytes = page_size * num_pages;

#ifndef _WIN32
    s->fd = -1;
    if (page_size < s->os_pg || (page_size % s->os_pg) != 0u) return -1;
    char tmpl[] = "/tmp/xeno_pte_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return -1;
    unlink(tmpl); /* unlinked immediately: vanishes automatically on close/exit */
    const uint8_t *src = (const uint8_t *)weights;
    size_t done = 0;
    while (done < s->total_bytes) {
        ssize_t w = write(fd, src + done, s->total_bytes - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        done += (size_t)w;
    }
    void *view = mmap(NULL, s->total_bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        close(fd);
        return -1;
    }
    s->fd = fd;
    s->view = view;
    return 0;
#else
    s->backing = (uint8_t *)malloc(s->total_bytes);
    s->page_ptrs = (const uint8_t **)malloc(num_pages * sizeof(const uint8_t *));
    if (!s->backing || !s->page_ptrs) {
        xeno_pte_close(s);
        return -1;
    }
    memcpy(s->backing, weights, s->total_bytes);
    for (size_t p = 0; p < num_pages; p++) {
        s->page_ptrs[p] = s->backing + p * page_size;
    }
    return 0;
#endif
}

static inline int xeno_pte_reset(XenoPteStore *s) {
    if (!s) return -1;
#ifndef _WIN32
    if (!s->view || s->fd < 0) return -1;
    void *m = mmap(s->view, s->total_bytes, PROT_READ, MAP_FIXED | MAP_SHARED, s->fd, 0);
    return (m == MAP_FAILED) ? -1 : 0;
#else
    if (!s->backing || !s->page_ptrs) return -1;
    for (size_t p = 0; p < s->num_pages; p++) {
        s->page_ptrs[p] = s->backing + p * s->page_size;
    }
    return 0;
#endif
}

static inline int xeno_pte_apply(XenoPteStore *s, const XenoPteAdapter *ad) {
    if (!s || !ad) return -1;
    if ((size_t)ad->page_size != s->page_size || (size_t)ad->num_pages != s->num_pages) return -1;
    if (xeno_pte_reset(s) != 0) return -1;
#ifndef _WIN32
    for (uint32_t i = 0; i < ad->num_swaps; i++) {
        uint32_t vp = ad->swaps[i].virt_page;
        uint32_t pp = ad->swaps[i].phys_page;
        if ((size_t)vp >= s->num_pages || (size_t)pp >= s->num_pages) {
            (void)xeno_pte_reset(s);
            return -1;
        }
        uint8_t *dst = (uint8_t *)s->view + (size_t)vp * s->page_size;
        off_t off = (off_t)((uint64_t)pp * (uint64_t)s->page_size);
        void *m = mmap(dst, s->page_size, PROT_READ, MAP_FIXED | MAP_SHARED, s->fd, off);
        if (m == MAP_FAILED) {
            (void)xeno_pte_reset(s);
            return -1;
        }
    }
    return 0;
#else
    for (uint32_t i = 0; i < ad->num_swaps; i++) {
        uint32_t vp = ad->swaps[i].virt_page;
        uint32_t pp = ad->swaps[i].phys_page;
        if ((size_t)vp >= s->num_pages || (size_t)pp >= s->num_pages) {
            (void)xeno_pte_reset(s);
            return -1;
        }
        s->page_ptrs[vp] = s->backing + (size_t)pp * s->page_size;
    }
    return 0;
#endif
}

static inline const uint8_t *xeno_pte_page_ptr(const XenoPteStore *s, size_t page_idx) {
    if (!s || page_idx >= s->num_pages) return NULL;
#ifndef _WIN32
    return (const uint8_t *)s->view + page_idx * s->page_size;
#else
    return s->page_ptrs[page_idx];
#endif
}

/* Compute y[r] = sum_{c=0..cols-1} bf16(W[r*cols + c]) * x[c] over virtual pages. */
static inline float xeno_pte_bf16_dot_row(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m128i w16 = _mm_loadu_si128((const __m128i *)(w + i));
        __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
        __m256 xf = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(wf, xf, acc);
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    sum = (lane[0] + lane[1]) + (lane[2] + lane[3]) + (lane[4] + lane[5]) + (lane[6] + lane[7]);
#endif
    for (; i < n; i++) {
        uint32_t bits = ((uint32_t)w[i]) << 16;
        float wf;
        memcpy(&wf, &bits, 4);
        sum += wf * x[i];
    }
    return sum;
}

static inline int xeno_pte_gemv_bf16(
    const XenoPteStore *s, const float *x, float *y, size_t rows, size_t cols) {
    if (!s || !x || !y) return -1;
    if (cols == 0u || rows > SIZE_MAX / cols) return -1;
    size_t total_elems = rows * cols;
    if (total_elems > s->total_bytes / 2u) return -1;
    for (size_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        size_t elem_off = r * cols;
        size_t rem = cols;
        size_t xoff = 0;
        while (rem > 0u) {
            size_t byte_off = elem_off * 2u;
            size_t pg = byte_off / s->page_size;
            size_t pg_byte = byte_off % s->page_size;
            const uint8_t *p = xeno_pte_page_ptr(s, pg);
            if (!p) return -1;
            size_t take = (s->page_size - pg_byte) / 2u;
            if (take > rem) take = rem;
            acc += xeno_pte_bf16_dot_row((const uint16_t *)(p + pg_byte), x + xoff, take);
            elem_off += take;
            xoff += take;
            rem -= take;
        }
        y[r] = acc;
    }
    return 0;
}

#endif /* XENO_PTE_ADAPTER_H */
