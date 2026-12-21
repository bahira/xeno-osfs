// crc32c.h - CRC-32C (Castagnoli) for non-adversarial corruption checks.
//
// SHA-256 stays the cryptographic proof; CRC32C is only a cheap pre-filter
// (disk bit rot, torn writes).  The software table path is always available.
// On x86-64 built with GCC/Clang an SSE4.2 path is selected at runtime via
// __builtin_cpu_supports and matches the software path byte for byte -
// tools/xeno_crc32c.c proves the two paths agree exhaustively.
//
// Call crc32c_init() once (single-threaded) before any other function; after
// that every function is read-only and thread-safe.
#ifndef XENO_CRC32C_H
#define XENO_CRC32C_H

#include <stdint.h>
#include <stddef.h>

static uint32_t crc32c_tab[256];
static int crc32c_ready;

static void crc32c_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1)));
        crc32c_tab[i] = c;
    }
    crc32c_ready = 1;
}

// crc32c_sw(crc, buf, n): standard CRC-32C (init 0, final xor 0xFFFFFFFF),
// chainable: crc32c_sw(crc32c_sw(0, a, na), b, nb) == crc32c_sw(0, a||b, na+nb).
static uint32_t crc32c_sw(uint32_t crc, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    crc = ~crc;
    while (n--) crc = crc32c_tab[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
#include <nmmintrin.h>

static int crc32c_hw_ok(void) {
    return __builtin_cpu_supports("sse4.2") != 0;
}

__attribute__((target("sse4.2")))
static uint32_t crc32c_hw(uint32_t crc, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t c = (uint64_t)~crc;
    while (n >= 8) {
        uint64_t v;
        __builtin_memcpy(&v, p, 8);   // unaligned-safe
        c = _mm_crc32_u64(c, v);
        p += 8;
        n -= 8;
    }
    while (n--) c = _mm_crc32_u8((uint32_t)c, *p++);
    return ~(uint32_t)c;
}

// Best available implementation for this CPU, same result on both paths.
static uint32_t crc32c(uint32_t crc, const void *buf, size_t n) {
    return crc32c_hw_ok() ? crc32c_hw(crc, buf, n) : crc32c_sw(crc, buf, n);
}
#else
static inline int crc32c_hw_ok(void) { return 0; }
static inline uint32_t crc32c(uint32_t crc, const void *buf, size_t n) {
    return crc32c_sw(crc, buf, n);
}
#endif

#endif
