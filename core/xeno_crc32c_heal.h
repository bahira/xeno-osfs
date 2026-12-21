/*
 * xeno_crc32c_heal.h — XENO-LAZARUS algebraic CRC-32C healing over GF(2)^32 (M2).
 *
 * Clean-room ISO C99 implementation from the public Castagnoli CRC-32C
 * polynomial (0x82F63B78u, reflected representation matching core/crc32c.h).
 *
 * Requires core/crc32c.h (call crc32c_init() once before calling these helpers).
 *
 * Features:
 *   1. Homogeneous 32x32 GF(2) zero-byte transition matrix S and fast S^d power.
 *   2. xeno_crc32c_heal_4bytes(): exact binary Gaussian elimination restoring up to
 *      4 corrupted/erased byte positions given a target CRC-32C.
 *   3. xeno_crc32c_mitm_4holes(): Meet-in-the-Middle search over 4 candidate holes
 *      (M <= 256 candidates per hole -> up to 256^4 = 4.29e9 combinations) using
 *      homogeneous delta CRC-32C + chained hash table + validation oracle callback.
 */
#ifndef XENO_CRC32C_HEAL_H
#define XENO_CRC32C_HEAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "crc32c.h"

#define XENO_CRC32C_POLY_REV 0x82F63B78u
#define XENO_MITM_MAX_CANDS 256u
#define XENO_MITM_HASH_BUCKETS 131072u /* power of 2 >= 2 * 65536 */

typedef struct {
    uint32_t cols[32]; /* cols[j] = linear effect of input bit j */
} XenoGf2Mat32;

/* Homogeneous CRC-32C transition for 1 zero byte (8 reflected division steps). */
static inline uint32_t xeno_crc32c_step0(uint32_t s) {
    for (int k = 0; k < 8; k++) {
        s = (s >> 1) ^ (XENO_CRC32C_POLY_REV & (0u - (s & 1u)));
    }
    return s;
}

/* Homogeneous CRC-32C step feeding byte delta e (linear: delta(s^0, e) = step0(s^e)). */
static inline uint32_t xeno_crc32c_step_delta(uint32_t s, uint8_t e) {
    return xeno_crc32c_step0(s ^ (uint32_t)e);
}

static inline XenoGf2Mat32 xeno_gf2_mat_id(void) {
    XenoGf2Mat32 m;
    for (int j = 0; j < 32; j++) m.cols[j] = (1u << j);
    return m;
}

static inline uint32_t xeno_gf2_mat_vec(const XenoGf2Mat32 *m, uint32_t v) {
    uint32_t out = 0u;
    while (v) {
        int j = 0;
        uint32_t lsb = v & (0u - v);
        while (((lsb >> j) & 1u) == 0u) j++;
        out ^= m->cols[j];
        v ^= lsb;
    }
    return out;
}

static inline XenoGf2Mat32 xeno_gf2_mat_mul(const XenoGf2Mat32 *a, const XenoGf2Mat32 *b) {
    XenoGf2Mat32 c;
    for (int j = 0; j < 32; j++) {
        c.cols[j] = xeno_gf2_mat_vec(a, b->cols[j]);
    }
    return c;
}

/* Build 32x32 matrix S advancing a homogeneous CRC-32C state by 1 zero byte. */
static inline XenoGf2Mat32 xeno_crc32c_zero_mat(void) {
    XenoGf2Mat32 s;
    for (int j = 0; j < 32; j++) {
        s.cols[j] = xeno_crc32c_step0(1u << j);
    }
    return s;
}

/* Fast binary exponentiation S^d in O(log d) matrix multiplies. */
static inline XenoGf2Mat32 xeno_crc32c_zero_pow(uint64_t d) {
    XenoGf2Mat32 base = xeno_crc32c_zero_mat();
    XenoGf2Mat32 acc = xeno_gf2_mat_id();
    while (d > 0u) {
        if (d & 1u) acc = xeno_gf2_mat_mul(&acc, &base);
        d >>= 1;
        if (d > 0u) base = xeno_gf2_mat_mul(&base, &base);
    }
    return acc;
}

/*
 * Solve for XOR masks at k <= 4 distinct byte offsets so crc32c(0, buf, len) == target_crc.
 * Returns:
 *   0  on success (buf updated in place and CRC-32C verified)
 *  -1  invalid arguments
 *  -2  GF(2) system inconsistent or rank-deficient (buf left untouched)
 */
static inline int xeno_crc32c_heal_4bytes(
    uint8_t *buf, size_t len, uint32_t target_crc,
    const size_t *offsets, size_t k) {
    if (!buf || !offsets || len == 0u || k == 0u || k > 4u) return -1;
    if (!crc32c_ready) crc32c_init();
    for (size_t i = 0; i < k; i++) {
        if (offsets[i] >= len) return -1;
        for (size_t j = i + 1u; j < k; j++) {
            if (offsets[i] == offsets[j]) return -1;
        }
    }

    uint32_t cur_crc = crc32c(0u, buf, len);
    uint32_t rhs = cur_crc ^ target_crc;
    if (rhs == 0u) return 0;

    size_t nvars = k * 8u; /* <= 32 */
    uint32_t cols[32];
    for (size_t i = 0; i < k; i++) {
        uint64_t suffix = (uint64_t)(len - 1u - offsets[i]);
        XenoGf2Mat32 sd = xeno_crc32c_zero_pow(suffix);
        for (size_t b = 0; b < 8u; b++) {
            uint32_t e = xeno_crc32c_step0(1u << b);
            cols[i * 8u + b] = xeno_gf2_mat_vec(&sd, e);
        }
    }

    /* Augmented matrix: 32 rows, bits [0..nvars-1] = coeffs, bit nvars = rhs. */
    uint64_t rows[32];
    for (size_t r = 0; r < 32u; r++) {
        uint64_t row = 0u;
        for (size_t v = 0; v < nvars; v++) {
            if ((cols[v] >> r) & 1u) row |= (1ULL << v);
        }
        if ((rhs >> r) & 1u) row |= (1ULL << nvars);
        rows[r] = row;
    }

    /* Binary Gaussian elimination (RREF). */
    size_t pivot_row_of_col[32];
    for (size_t v = 0; v < 32u; v++) pivot_row_of_col[v] = 32u;
    size_t pr = 0u;
    for (size_t v = 0; v < nvars && pr < 32u; v++) {
        size_t sel = 32u;
        for (size_t r = pr; r < 32u; r++) {
            if ((rows[r] >> v) & 1ULL) { sel = r; break; }
        }
        if (sel == 32u) continue;
        if (sel != pr) {
            uint64_t tmp = rows[pr];
            rows[pr] = rows[sel];
            rows[sel] = tmp;
        }
        for (size_t r = 0; r < 32u; r++) {
            if (r != pr && ((rows[r] >> v) & 1ULL)) {
                rows[r] ^= rows[pr];
            }
        }
        pivot_row_of_col[v] = pr;
        pr++;
    }

    uint64_t coeff_mask = (1ULL << nvars) - 1ULL;
    for (size_t r = 0; r < 32u; r++) {
        if ((rows[r] & coeff_mask) == 0ULL && ((rows[r] >> nvars) & 1ULL)) {
            return -2; /* inconsistent system */
        }
    }

    uint8_t saved[4];
    for (size_t i = 0; i < k; i++) {
        saved[i] = buf[offsets[i]];
        uint8_t mask = 0u;
        for (size_t b = 0; b < 8u; b++) {
            size_t prow = pivot_row_of_col[i * 8u + b];
            if (prow < 32u && ((rows[prow] >> nvars) & 1ULL)) {
                mask |= (uint8_t)(1u << b);
            }
        }
        buf[offsets[i]] ^= mask;
    }

    if (crc32c(0u, buf, len) != target_crc) {
        for (size_t i = 0; i < k; i++) buf[offsets[i]] = saved[i];
        return -2;
    }
    return 0;
}

typedef int (*XenoHealOracleFn)(const uint8_t *buf, size_t len, void *ctx);

/*
 * Meet-in-the-Middle recovery of 4 candidate-indexed holes (M <= 256 per hole,
 * up to 256^4 = 4.29e9 combinations) matching target_crc and validated by oracle.
 *
 * Returns:
 *   0  on success (buf updated in place, out_choice[0..3] populated)
 *  -1  invalid arguments
 *  -2  no candidate quadruplet matched CRC-32C + oracle (buf left untouched)
 *  -3  out of memory
 */
static inline int xeno_crc32c_mitm_4holes(
    uint8_t *buf, size_t len, uint32_t target_crc,
    const size_t hole_off[4], const size_t hole_len[4],
    const uint8_t *const *cands[4], size_t M,
    XenoHealOracleFn oracle, void *oracle_ctx,
    size_t out_choice[4]) {
    if (!buf || !hole_off || !hole_len || !cands || !oracle || !out_choice) return -1;
    if (len == 0u || M == 0u || M > XENO_MITM_MAX_CANDS) return -1;
    if (!crc32c_ready) crc32c_init();
    for (int h = 0; h < 4; h++) {
        if (!cands[h] || hole_len[h] == 0u || hole_off[h] > len || hole_len[h] > len - hole_off[h]) {
            return -1;
        }
        for (size_t r = 0; r < M; r++) {
            if (!cands[h][r]) return -1;
        }
        for (int g = h + 1; g < 4; g++) {
            size_t a0 = hole_off[h], a1 = hole_off[h] + hole_len[h];
            size_t b0 = hole_off[g], b1 = hole_off[g] + hole_len[g];
            if (a0 < b1 && b0 < a1) return -1; /* overlapping holes */
        }
    }

    uint32_t base_crc = crc32c(0u, buf, len);
    uint32_t target_delta = base_crc ^ target_crc;

    /* Precompute homogeneous CRC-32C deltas: 4 * M evaluations total. */
    uint32_t d[4][XENO_MITM_MAX_CANDS];
    for (int h = 0; h < 4; h++) {
        uint64_t suffix = (uint64_t)(len - (hole_off[h] + hole_len[h]));
        XenoGf2Mat32 sd = xeno_crc32c_zero_pow(suffix);
        for (size_t r = 0; r < M; r++) {
            uint32_t s = 0u;
            for (size_t t = 0; t < hole_len[h]; t++) {
                uint8_t diff = (uint8_t)(buf[hole_off[h] + t] ^ cands[h][r][t]);
                s = xeno_crc32c_step_delta(s, diff);
            }
            d[h][r] = xeno_gf2_mat_vec(&sd, s);
        }
    }

    /* Chained hash table for M^2 <= 65536 left pairs (no per-node malloc). */
    size_t n_pairs = M * M;
    uint32_t *buckets = (uint32_t *)malloc(XENO_MITM_HASH_BUCKETS * sizeof(uint32_t));
    uint32_t *keys = (uint32_t *)malloc(n_pairs * sizeof(uint32_t));
    uint32_t *next = (uint32_t *)malloc(n_pairs * sizeof(uint32_t));
    uint16_t *pair_id = (uint16_t *)malloc(n_pairs * sizeof(uint16_t));
    if (!buckets || !keys || !next || !pair_id) {
        free(buckets); free(keys); free(next); free(pair_id);
        return -3;
    }
    memset(buckets, 0xFF, XENO_MITM_HASH_BUCKETS * sizeof(uint32_t));

    size_t idx = 0u;
    for (size_t r0 = 0; r0 < M; r0++) {
        for (size_t r1 = 0; r1 < M; r1++) {
            uint32_t k = d[0][r0] ^ d[1][r1];
            uint32_t b = (k * 2654435761u) & (XENO_MITM_HASH_BUCKETS - 1u);
            keys[idx] = k;
            pair_id[idx] = (uint16_t)((r0 << 8) | r1);
            next[idx] = buckets[b];
            buckets[b] = (uint32_t)idx;
            idx++;
        }
    }

    /* Save original hole bytes so non-oracle collisions restore cleanly. */
    uint8_t *saved[4] = {NULL, NULL, NULL, NULL};
    for (int h = 0; h < 4; h++) {
        saved[h] = (uint8_t *)malloc(hole_len[h]);
        if (!saved[h]) {
            for (int g = 0; g < h; g++) free(saved[g]);
            free(buckets); free(keys); free(next); free(pair_id);
            return -3;
        }
        memcpy(saved[h], buf + hole_off[h], hole_len[h]);
    }

    int rc = -2;
    for (size_t r2 = 0; r2 < M && rc != 0; r2++) {
        for (size_t r3 = 0; r3 < M && rc != 0; r3++) {
            uint32_t want = target_delta ^ d[2][r2] ^ d[3][r3];
            uint32_t b = (want * 2654435761u) & (XENO_MITM_HASH_BUCKETS - 1u);
            for (uint32_t node = buckets[b]; node != 0xFFFFFFFFu; node = next[node]) {
                if (keys[node] != want) continue;
                size_t r0 = (size_t)(pair_id[node] >> 8);
                size_t r1 = (size_t)(pair_id[node] & 0xFFu);
                memcpy(buf + hole_off[0], cands[0][r0], hole_len[0]);
                memcpy(buf + hole_off[1], cands[1][r1], hole_len[1]);
                memcpy(buf + hole_off[2], cands[2][r2], hole_len[2]);
                memcpy(buf + hole_off[3], cands[3][r3], hole_len[3]);
                if (crc32c(0u, buf, len) == target_crc && oracle(buf, len, oracle_ctx)) {
                    out_choice[0] = r0;
                    out_choice[1] = r1;
                    out_choice[2] = r2;
                    out_choice[3] = r3;
                    rc = 0;
                    break;
                }
                for (int h = 0; h < 4; h++) {
                    memcpy(buf + hole_off[h], saved[h], hole_len[h]);
                }
            }
        }
    }

    for (int h = 0; h < 4; h++) free(saved[h]);
    free(buckets); free(keys); free(next); free(pair_id);
    return rc;
}

#endif /* XENO_CRC32C_HEAL_H */
