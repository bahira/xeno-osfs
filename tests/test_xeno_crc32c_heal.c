/*
 * test_xeno_crc32c_heal.c — Validation & benchmark for XENO-LAZARUS (M2).
 *
 * Tests:
 *   1. S^d matrix exponentiation consistency vs brute-force zero-byte CRC-32C.
 *   2. Exact binary Gaussian elimination healing 4 zeroed/corrupted bytes in a
 *      16 MiB buffer (0-bit diff vs original, measures latency in us).
 *   3. k = 1, 2, 3 byte healing and invalid/rank-deficient rejection.
 *   4. MITM 4-hole search with M = 256 candidates per hole (256^4 = 4.29e9 combos)
 *      validated by a 64-bit FNV-1a oracle (0-bit diff, measures latency in ms).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_crc32c_heal.h"

static uint32_t g_rng = 0xCAFEBABEu;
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

static uint64_t fnv1a_64(const uint8_t *buf, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int fnv_oracle(const uint8_t *buf, size_t len, void *ctx) {
    uint64_t target = *(const uint64_t *)ctx;
    return fnv1a_64(buf, len) == target;
}

int main(void) {
    crc32c_init();

    /* Silence unused crc32c_sw if only hw path is used on x86-64. */
    uint8_t tiny[32];
    for (size_t i = 0; i < sizeof tiny; i++) tiny[i] = (uint8_t)(i * 7u + 3u);
    if (crc32c_sw(0u, tiny, sizeof tiny) != crc32c(0u, tiny, sizeof tiny)) {
        fprintf(stderr, "crc32c_sw != crc32c\n");
        return 1;
    }

    /* 1. Verify S^d matches iterative byte shifting. */
    for (size_t d = 0; d <= 19; d++) {
        uint8_t a[64], b[64];
        memset(a, 0, sizeof a);
        memset(b, 0, sizeof b);
        size_t pos = 10u;
        size_t len = pos + 1u + d;
        b[pos] = 0x5Au;
        uint32_t expected_delta = crc32c(0u, a, len) ^ crc32c(0u, b, len);
        XenoGf2Mat32 sd = xeno_crc32c_zero_pow((uint64_t)d);
        uint32_t got_delta = xeno_gf2_mat_vec(&sd, xeno_crc32c_step0(0x5Au));
        if (got_delta != expected_delta) {
            fprintf(stderr, "S^%zu mismatch: got=%08x expected=%08x\n", d, got_delta, expected_delta);
            return 1;
        }
    }

    /* 2. Heal 4 corrupted/zeroed bytes inside a 16 MiB buffer. */
    const size_t len16 = 16u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(len16);
    if (!buf) { fprintf(stderr, "OOM\n"); return 1; }
    for (size_t i = 0; i < len16; i++) buf[i] = (uint8_t)(rng_next() & 0xFFu);
    uint32_t target_crc = crc32c(0u, buf, len16);

    const size_t offs4[4] = { 7123456u, 7123457u, 7123458u, 7123459u };
    uint8_t orig4[4];
    for (int i = 0; i < 4; i++) { orig4[i] = buf[offs4[i]]; buf[offs4[i]] = 0u; }
    if (crc32c(0u, buf, len16) == target_crc) { fprintf(stderr, "unexpected unchanged crc\n"); return 1; }

    double t0 = now_us();
    int rc = xeno_crc32c_heal_4bytes(buf, len16, target_crc, offs4, 4u);
    double heal_us = now_us() - t0;
    if (rc != 0 || crc32c(0u, buf, len16) != target_crc) {
        fprintf(stderr, "heal_4bytes failed rc=%d\n", rc);
        return 1;
    }
    for (int i = 0; i < 4; i++) {
        if (buf[offs4[i]] != orig4[i]) {
            fprintf(stderr, "heal byte %d mismatch: got=%02x want=%02x\n", i, buf[offs4[i]], orig4[i]);
            return 1;
        }
    }

    /* Also verify k=1,2,3 byte healing and invalid-argument rejection. */
    for (size_t k = 1; k <= 3; k++) {
        uint8_t origk[3];
        size_t offsk[3] = { 100u, 200u, 300u };
        for (size_t i = 0; i < k; i++) { origk[i] = buf[offsk[i]]; buf[offsk[i]] ^= 0xA5u; }
        if (xeno_crc32c_heal_4bytes(buf, 1024u, crc32c(0u, buf, 1024u), offsk, k) != 0) return 1;
        for (size_t i = 0; i < k; i++) buf[offsk[i]] = origk[i];
        uint32_t tc = crc32c(0u, buf, 1024u);
        for (size_t i = 0; i < k; i++) buf[offsk[i]] = 0xFFu;
        if (xeno_crc32c_heal_4bytes(buf, 1024u, tc, offsk, k) != 0) {
            fprintf(stderr, "heal k=%zu failed\n", k);
            return 1;
        }
        for (size_t i = 0; i < k; i++) {
            if (buf[offsk[i]] != origk[i]) { fprintf(stderr, "heal k=%zu byte mismatch\n", k); return 1; }
        }
    }
    {
        size_t dup[2] = { 10u, 10u };
        if (xeno_crc32c_heal_4bytes(buf, 1024u, 0u, dup, 2u) == 0) return 1;
        size_t oob[1] = { 1024u };
        if (xeno_crc32c_heal_4bytes(buf, 1024u, 0u, oob, 1u) == 0) return 1;
        if (xeno_crc32c_heal_4bytes(buf, 1024u, 0u, oob, 5u) == 0) return 1;
    }
    free(buf);

    /* 3. MITM 4-hole search: M = 256 candidates per hole (256^4 = 4,294,967,296 combinations). */
    const size_t msg_len = 4096u;
    const size_t hole_off[4] = { 128u, 1024u, 2048u, 3500u };
    const size_t hole_len[4] = { 8u, 12u, 6u, 16u };
    const size_t M = 256u;
    const size_t truth[4] = { 173u, 42u, 251u, 19u };

    uint8_t *msg = (uint8_t *)malloc(msg_len);
    uint8_t *cand_store[4];
    const uint8_t *cand_ptrs[4][256];
    const uint8_t *const *cands[4];
    if (!msg) return 1;
    for (size_t i = 0; i < msg_len; i++) msg[i] = (uint8_t)(rng_next() & 0xFFu);
    for (int h = 0; h < 4; h++) {
        cand_store[h] = (uint8_t *)malloc(M * hole_len[h]);
        if (!cand_store[h]) return 1;
        for (size_t r = 0; r < M; r++) {
            uint8_t *p = cand_store[h] + r * hole_len[h];
            for (size_t t = 0; t < hole_len[h]; t++) p[t] = (uint8_t)(rng_next() & 0xFFu);
            cand_ptrs[h][r] = p;
        }
        cands[h] = cand_ptrs[h];
        memcpy(msg + hole_off[h], cands[h][truth[h]], hole_len[h]);
    }
    uint32_t msg_crc = crc32c(0u, msg, msg_len);
    uint64_t msg_fnv = fnv1a_64(msg, msg_len);
    uint8_t *expected_msg = (uint8_t *)malloc(msg_len);
    memcpy(expected_msg, msg, msg_len);

    /* Erase all 4 holes with zeros. */
    for (int h = 0; h < 4; h++) memset(msg + hole_off[h], 0, hole_len[h]);

    size_t got_choice[4] = { 0, 0, 0, 0 };
    double tm0 = now_us();
    int mrc = xeno_crc32c_mitm_4holes(msg, msg_len, msg_crc, hole_off, hole_len, cands, M,
                                      fnv_oracle, &msg_fnv, got_choice);
    double mitm_ms = (now_us() - tm0) / 1000.0;
    if (mrc != 0) {
        fprintf(stderr, "mitm_4holes failed rc=%d\n", mrc);
        return 1;
    }
    for (int h = 0; h < 4; h++) {
        if (got_choice[h] != truth[h]) {
            fprintf(stderr, "mitm hole %d choice=%zu want=%zu\n", h, got_choice[h], truth[h]);
            return 1;
        }
    }
    if (memcmp(msg, expected_msg, msg_len) != 0) {
        fprintf(stderr, "mitm buffer mismatch\n");
        return 1;
    }

    printf("XENO-LAZARUS PASS: S^d verified | 16 MiB heal_4bytes=%.1f us (0-bit diff) | "
           "MITM 256^4 (4.29e9 combos)=%.2f ms choice=(%zu,%zu,%zu,%zu) (0-bit diff + FNV1a oracle OK)\n",
           heal_us, mitm_ms, got_choice[0], got_choice[1], got_choice[2], got_choice[3]);

    for (int h = 0; h < 4; h++) free(cand_store[h]);
    free(expected_msg);
    free(msg);
    return 0;
}
