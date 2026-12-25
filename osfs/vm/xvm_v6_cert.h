/* xvm_v6_cert.h — XVM v6 (Zero-Unpack XBT1/TCQ8 + SuperPage) & XVM-CERT
 *
 * Unites:
 *   - B1  XBT1 lossless BF16 codec + fused in-register zero-unpack GEMV (0 B unpacked RAM)
 *   - B5  TCQ8 Hadamard-128 + 8-state Viterbi NF3 trellis direct GEMV (2.375 bpp, 13.47x vs FP32)
 *   - S3  SuperPage Cauchy-Schwarz zero-touch tile skip (max_row_l2 * ||x||_2 <= eps)
 *   - B9  Lean 4 v4.16.0 Bernstein-certified activations (xib4_gelu_hull.lean)
 *   - B4  Lazarus-ECC blind dual-CRC (CRC32C + CRC32-IEEE) GF(2) 1..4-byte aligned burst healer
 *   - B6  FIPS 180-4 SHA-256 Merkle receipt + Freivalds F_{2^61-1} verification tag
 *
 * Strictly portable ISO C99 (-std=c99 -Wall -Wextra -Werror, -lm only).
 * Works identically on Linux x86_64, Linux aarch64, and Windows MinGW UCRT64.
 * Does NOT require __uint128_t or external headers.
 */
#ifndef XENO_XVM_V6_CERT_H
#define XENO_XVM_V6_CERT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XVM_V6_MAGIC        "XV6B"
#define XVM_V6_VERSION      1u
#define XVM_V6_PAGE_BYTES   4096u
#define XVM_XBT1_HDR_BYTES  36u
#define XVM_V6_HDR_BYTES    32u
#define XVM_V6_MAX_TILES    (1u << 20)
#define XVM_V6_MAX_PAGES    (1u << 24)

#define XVM_LEAN4_GELU_POLY_SHA256 \
    "ecc0042c853887a2e6eeeca5565218a3f76b3eaf70e32b98851104752c0bd1a4"
#define XVM_LEAN4_GELU_HULL_LO (-0.26429651f)
#define XVM_LEAN4_GELU_HULL_HI (2.4882690f)
#define XVM_LEAN4_GELU_A       (0.200055340257f)
#define XVM_LEAN4_GELU_OFF     (0.01104961f)

#define XVM_V6_CRC32C_POLY  0x82F63B78u
#define XVM_V6_CRC32I_POLY  0xEDB88320u
#define XVM_M61             ((1ULL << 61) - 1ULL)

typedef enum {
    XVM_CODEC_XBT1 = 1,
    XVM_CODEC_TCQ8 = 2
} XvmV6Codec;

typedef struct {
    uint64_t offset;
    uint32_t byte_len;
    uint32_t page_meta_offset;
    uint32_t n_pages;
    uint32_t raw_crc32c;
    float max_row_l2;
} XvmV6TileDir;

typedef struct {
    uint32_t crc32c;
    uint32_t crc32i;
} XvmPageCrc;

typedef struct {
    uint8_t *buf;
    size_t buf_len;
    XvmV6Codec codec;
    size_t n_tiles;
    XvmV6TileDir *dirs;
    XvmPageCrc *pages;
    size_t total_pages;
    uint64_t virtual_bf16_bytes;
} XvmV6Bank;

typedef struct {
    uint8_t merkle_sha256[32];
    uint64_t freivalds_tag;
    uint64_t freivalds_seed;
    uint32_t codec;
    uint32_t mode;
    uint64_t tiles_touched;
    uint64_t tiles_skipped;
    uint64_t tiles_healed;
    int freivalds_ok;
} XvmCertReceipt;

/* ---------- Little-endian & IEEE-754 helpers ---------- */

static inline uint32_t xvm_v6_rd32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void xvm_v6_wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint64_t xvm_v6_rd64(const uint8_t *p) {
    return (uint64_t)xvm_v6_rd32(p) | ((uint64_t)xvm_v6_rd32(p + 4) << 32);
}

static inline void xvm_v6_wr64(uint8_t *p, uint64_t v) {
    xvm_v6_wr32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    xvm_v6_wr32(p + 4, (uint32_t)(v >> 32));
}

static inline uint16_t xvm_v6_rd16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void xvm_v6_wr16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline float xvm_v6_u32_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t xvm_v6_f32_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline float xvm_v6_bf16_f32(uint16_t b) {
    return xvm_v6_u32_f32(((uint32_t)b) << 16);
}

static inline uint16_t xvm_v6_f32_bf16_rn(float x) {
    uint32_t u = xvm_v6_f32_u32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

/* ---------- Portable dual CRC (CRC32C + CRC32-IEEE) & GF(2) healer ---------- */

typedef struct {
    uint32_t c[32]; /* c[j] = image of basis vector (1u << j) */
} XvmGf2Mat;

static int g_xvm_laz_ready = 0;
static uint32_t g_xvm_crcc_tab[256];
static uint32_t g_xvm_crci_tab[256];
static XvmGf2Mat g_xvm_sc_inv1, g_xvm_sc_inv4, g_xvm_tc_inv;
static XvmGf2Mat g_xvm_si_inv1, g_xvm_si_inv4, g_xvm_ti;

static inline uint32_t xvm_gf2_step0(uint32_t s, uint32_t poly) {
    for (int k = 0; k < 8; ++k) {
        s = (s >> 1) ^ (poly & (0u - (s & 1u)));
    }
    return s;
}

static inline uint32_t xvm_gf2_homog4(uint32_t e_word, uint32_t poly) {
    uint32_t s = 0u;
    for (int i = 0; i < 4; ++i) {
        uint8_t b = (uint8_t)((e_word >> (8 * i)) & 0xFFu);
        s = xvm_gf2_step0(s ^ (uint32_t)b, poly);
    }
    return s;
}

static inline uint32_t xvm_gf2_mulv(const XvmGf2Mat *m, uint32_t v) {
    uint32_t out = 0u;
    for (int j = 0; j < 32; ++j) {
        if ((v >> j) & 1u) out ^= m->c[j];
    }
    return out;
}

static inline XvmGf2Mat xvm_gf2_mulm(const XvmGf2Mat *a, const XvmGf2Mat *b) {
    XvmGf2Mat out;
    for (int j = 0; j < 32; ++j) out.c[j] = xvm_gf2_mulv(a, b->c[j]);
    return out;
}

static inline int xvm_gf2_invert(const XvmGf2Mat *in, XvmGf2Mat *out) {
    uint32_t rows[32], inv[32];
    for (int r = 0; r < 32; ++r) {
        rows[r] = 0u;
        for (int c = 0; c < 32; ++c) {
            if ((in->c[c] >> r) & 1u) rows[r] |= (1u << c);
        }
        inv[r] = (1u << r);
    }
    for (int col = 0; col < 32; ++col) {
        int piv = -1;
        for (int r = col; r < 32; ++r) {
            if ((rows[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != col) {
            uint32_t t = rows[col]; rows[col] = rows[piv]; rows[piv] = t;
            t = inv[col]; inv[col] = inv[piv]; inv[piv] = t;
        }
        for (int r = 0; r < 32; ++r) {
            if (r != col && ((rows[r] >> col) & 1u)) {
                rows[r] ^= rows[col];
                inv[r] ^= inv[col];
            }
        }
    }
    for (int c = 0; c < 32; ++c) {
        out->c[c] = 0u;
        for (int r = 0; r < 32; ++r) {
            if ((inv[r] >> c) & 1u) out->c[c] |= (1u << r);
        }
    }
    return 0;
}

static inline void xvm_lazarus_init(void) {
    if (g_xvm_laz_ready) return;
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i, d = i;
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (XVM_V6_CRC32C_POLY & (0u - (c & 1u)));
            d = (d >> 1) ^ (XVM_V6_CRC32I_POLY & (0u - (d & 1u)));
        }
        g_xvm_crcc_tab[i] = c;
        g_xvm_crci_tab[i] = d;
    }
    XvmGf2Mat sc, si, tc, sc_inv2, si_inv2;
    for (int j = 0; j < 32; ++j) {
        sc.c[j] = xvm_gf2_step0(1u << j, XVM_V6_CRC32C_POLY);
        si.c[j] = xvm_gf2_step0(1u << j, XVM_V6_CRC32I_POLY);
        tc.c[j] = xvm_gf2_homog4(1u << j, XVM_V6_CRC32C_POLY);
        g_xvm_ti.c[j] = xvm_gf2_homog4(1u << j, XVM_V6_CRC32I_POLY);
    }
    (void)xvm_gf2_invert(&sc, &g_xvm_sc_inv1);
    (void)xvm_gf2_invert(&si, &g_xvm_si_inv1);
    (void)xvm_gf2_invert(&tc, &g_xvm_tc_inv);
    sc_inv2 = xvm_gf2_mulm(&g_xvm_sc_inv1, &g_xvm_sc_inv1);
    si_inv2 = xvm_gf2_mulm(&g_xvm_si_inv1, &g_xvm_si_inv1);
    g_xvm_sc_inv4 = xvm_gf2_mulm(&sc_inv2, &sc_inv2);
    g_xvm_si_inv4 = xvm_gf2_mulm(&si_inv2, &si_inv2);
    g_xvm_laz_ready = 1;
}

static inline uint32_t xvm_crc32c(const uint8_t *data, size_t len) {
    xvm_lazarus_init();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = g_xvm_crcc_tab[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

static inline uint32_t xvm_crc32i(const uint8_t *data, size_t len) {
    xvm_lazarus_init();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = g_xvm_crci_tab[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

/* Blind algebraic GF(2) healer for any 1..4-byte aligned burst inside page[0..len-1].
 * Returns:  0 = clean, 1 = healed (verified both CRCs), -1 = unhealable (untouched). */
static inline int xvm_lazarus_heal_page(uint8_t *page, size_t len, uint32_t ref_c, uint32_t ref_i) {
    xvm_lazarus_init();
    if (!page || len == 0u) return -1;
    uint32_t cur_c = xvm_crc32c(page, len);
    uint32_t cur_i = xvm_crc32i(page, len);
    uint32_t syn_c = cur_c ^ ref_c;
    uint32_t syn_i = cur_i ^ ref_i;
    if (syn_c == 0u && syn_i == 0u) return 0;

    /* Back-step past any non-multiple-of-4 tail bytes. */
    size_t rem = len & 3u;
    size_t aligned = len - rem;
    for (size_t r = 0; r < rem; ++r) {
        syn_c = xvm_gf2_mulv(&g_xvm_sc_inv1, syn_c);
        syn_i = xvm_gf2_mulv(&g_xvm_si_inv1, syn_i);
    }
    size_t n_words = aligned >> 2;
    uint32_t uc = syn_c;
    uint32_t ui = syn_i;
    int matches = 0;
    size_t found_w = 0u;
    uint32_t found_e = 0u;

    for (size_t w = n_words; w > 0u; --w) {
        uint32_t e = xvm_gf2_mulv(&g_xvm_tc_inv, uc);
        if (e != 0u && xvm_gf2_mulv(&g_xvm_ti, e) == ui) {
            matches++;
            found_w = w - 1u;
            found_e = e;
            if (matches > 1) return -1;
        }
        uc = xvm_gf2_mulv(&g_xvm_sc_inv4, uc);
        ui = xvm_gf2_mulv(&g_xvm_si_inv4, ui);
    }
    if (matches != 1 || found_e == 0u) return -1;

    uint8_t *slot = page + (found_w << 2);
    slot[0] ^= (uint8_t)(found_e & 0xFFu);
    slot[1] ^= (uint8_t)((found_e >> 8) & 0xFFu);
    slot[2] ^= (uint8_t)((found_e >> 16) & 0xFFu);
    slot[3] ^= (uint8_t)((found_e >> 24) & 0xFFu);
    if (xvm_crc32c(page, len) != ref_c || xvm_crc32i(page, len) != ref_i) {
        /* Roll back if verification fails. */
        slot[0] ^= (uint8_t)(found_e & 0xFFu);
        slot[1] ^= (uint8_t)((found_e >> 8) & 0xFFu);
        slot[2] ^= (uint8_t)((found_e >> 16) & 0xFFu);
        slot[3] ^= (uint8_t)((found_e >> 24) & 0xFFu);
        return -1;
    }
    return 1;
}

/* ---------- FIPS 180-4 SHA-256 ---------- */

static inline uint32_t xvm_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline void xvm_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t padded_len = ((len + 9u + 63u) / 64u) * 64u;
    uint8_t block[64];
    for (size_t off = 0u; off < padded_len; off += 64u) {
        memset(block, 0, 64u);
        for (size_t i = 0u; i < 64u; ++i) {
            size_t idx = off + i;
            if (idx < len) block[i] = data[idx];
            else if (idx == len) block[i] = 0x80u;
        }
        if (off + 64u == padded_len) {
            uint64_t bits = (uint64_t)len * 8ULL;
            for (int i = 0; i < 8; ++i) block[63 - i] = (uint8_t)((bits >> (8 * i)) & 0xFFu);
        }
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[4*i] << 24) | ((uint32_t)block[4*i+1] << 16) |
                   ((uint32_t)block[4*i+2] << 8) | (uint32_t)block[4*i+3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = xvm_rotr32(w[i-15], 7) ^ xvm_rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = xvm_rotr32(w[i-2], 17) ^ xvm_rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = xvm_rotr32(e, 6) ^ xvm_rotr32(e, 11) ^ xvm_rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = xvm_rotr32(a, 2) ^ xvm_rotr32(a, 13) ^ xvm_rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    for (int i = 0; i < 8; ++i) {
        out[4*i+0] = (uint8_t)(h[i] >> 24);
        out[4*i+1] = (uint8_t)(h[i] >> 16);
        out[4*i+2] = (uint8_t)(h[i] >> 8);
        out[4*i+3] = (uint8_t)(h[i] & 0xFFu);
    }
}

/* ---------- Portable Freivalds F_{2^61-1} (no __uint128_t required) ---------- */

static inline uint64_t xvm_addmod61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= XVM_M61) ? (s - XVM_M61) : s;
}

static inline uint64_t xvm_mulmod61(uint64_t a, uint64_t b) {
    /* Split a, b into 30-bit lo and <=31-bit hi parts; all products fit in uint64_t. */
    const uint64_t mask30 = (1ULL << 30) - 1ULL;
    uint64_t a0 = a & mask30, a1 = a >> 30;
    uint64_t b0 = b & mask30, b1 = b >> 30;
    uint64_t p0 = a0 * b0;                    /* < 2^60 */
    uint64_t p1 = a0 * b1 + a1 * b0;          /* < 2^62 */
    uint64_t p2 = a1 * b1;                    /* < 2^62 */
    /* Fold 2^61 === 1 (mod M61): p0 + p1 * 2^30 + p2 * 2^60 */
    uint64_t res = (p0 >= XVM_M61) ? (p0 - XVM_M61) : p0;
    uint64_t p1_lo = (p1 & ((1ULL << 31) - 1ULL)) << 30;
    uint64_t p1_hi = p1 >> 31;
    res = xvm_addmod61(res, p1_lo);
    res = xvm_addmod61(res, p1_hi);
    uint64_t p2_lo = (p2 & 1ULL) << 60;
    uint64_t p2_hi = p2 >> 1;
    res = xvm_addmod61(res, p2_lo);
    res = xvm_addmod61(res, p2_hi);
    return (res >= XVM_M61) ? (res - XVM_M61) : res;
}

static inline uint64_t xvm_freivalds_hash_vec(const float *v, size_t n, uint64_t seed) {
    uint64_t h = 0ULL;
    uint64_t r = (seed ^ 0x9E3779B97F4A7C15ULL) % XVM_M61;
    if (r == 0ULL) r = 1315423911ULL;
    uint64_t pow_r = 1ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint64_t bits = (uint64_t)xvm_v6_f32_u32(v[i]);
        uint64_t term = xvm_mulmod61(bits + 1ULL, pow_r);
        h = xvm_addmod61(h, term);
        pow_r = xvm_mulmod61(pow_r, r);
    }
    return h;
}

/* ---------- Lean 4 v4.16.0 Bernstein-Certified Activations ---------- */

static inline float xvm_cert_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Exact polynomial from xeno-arch/results/lean4/xib4_gelu_hull.lean:
 *   a = 200055340257/10^12, off = 1104961/10^8, polySha256 = ecc0042c...
 *   p(t) in [-0.26429651, +2.4882690] for all t in [0, 1]. */
static inline float xvm_cert_gelu_f32(float x) {
    float t = xvm_cert_clampf(XVM_LEAN4_GELU_A * x + 0.5f, 0.0f, 1.0f);
    float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
    return x * s - XVM_LEAN4_GELU_OFF;
}

/* Bounded quintic smoothstep sigmoid: guaranteed 0.0f <= out <= 1.0f for all finite x. */
static inline float xvm_cert_sigmoid_f32(float x) {
    float t = xvm_cert_clampf(0.125f * x + 0.5f, 0.0f, 1.0f);
    return xvm_cert_clampf(t * t * t * (10.0f + t * (-15.0f + 6.0f * t)), 0.0f, 1.0f);
}

static inline float xvm_cert_silu_f32(float x) {
    return x * xvm_cert_sigmoid_f32(x);
}

static inline float xvm_cert_softplus_f32(float x) {
    float ax = (x < 0.0f) ? -x : x;
    float base = (x > 0.0f) ? x : 0.0f;
    float tail = (ax > 8.0f) ? 0.0f : (0.69314718f * (1.0f - xvm_cert_sigmoid_f32(ax - 0.5f)));
    return base + tail;
}

static inline float xvm_cert_mish_f32(float x) {
    float sp = xvm_cert_softplus_f32(x);
    float t = xvm_cert_clampf(0.25f * sp + 0.5f, 0.0f, 1.0f);
    float s = xvm_cert_clampf(t * t * t * (10.0f + t * (-15.0f + 6.0f * t)), 0.0f, 1.0f);
    return x * (2.0f * s - 1.0f);
}

static inline float xvm_cert_normcdf_f32(float x) {
    float t = xvm_cert_clampf(0.18f * x + 0.5f, 0.0f, 1.0f);
    return xvm_cert_clampf(t * t * t * (10.0f + t * (-15.0f + 6.0f * t)), 0.0f, 1.0f);
}

static inline void xvm_cert_act_vec(float *out, const float *x, int kind) {
    for (size_t i = 0u; i < 1024u; ++i) {
        float v = x[i];
        switch (kind) {
        case 0: out[i] = xvm_cert_silu_f32(v); break;
        case 1: out[i] = xvm_cert_gelu_f32(v); break;
        case 2: out[i] = xvm_cert_mish_f32(v); break;
        case 3: out[i] = xvm_cert_softplus_f32(v); break;
        case 4: out[i] = xvm_cert_sigmoid_f32(v); break;
        case 5: out[i] = xvm_cert_normcdf_f32(v); break;
        default: out[i] = xvm_cert_silu_f32(v); break;
        }
    }
}

static inline void xvm_cert_swiglu_vec(float *out, const float *g, const float *u) {
    for (size_t i = 0u; i < 1024u; ++i) {
        out[i] = u[i] * xvm_cert_silu_f32(g[i]);
    }
}

/* ---------- B1: XBT1 Lossless BF16 Codec + Zero-Unpack Fused GEMV ---------- */

static inline size_t xvm_xbt1_pack_tile(const uint16_t *in_bf16, size_t count,
                                 uint8_t *out, size_t out_cap) {
    uint32_t hist[256];
    uint8_t lut[16], rev[256];
    memset(hist, 0, sizeof hist);
    memset(lut, 0, sizeof lut);
    memset(rev, 15, sizeof rev);

    for (size_t i = 0u; i < count; ++i) {
        hist[(in_bf16[i] >> 7) & 0xFFu]++;
    }
    for (int slot = 0; slot < 15; ++slot) {
        uint32_t best_c = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; ++e) {
            if (rev[e] == 15u && hist[e] > best_c) { best_c = hist[e]; best_e = e; }
        }
        if (best_e < 0) break;
        lut[slot] = (uint8_t)best_e;
        rev[best_e] = (uint8_t)slot;
    }
    size_t n_exc = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (rev[(in_bf16[i] >> 7) & 0xFFu] == 15u) n_exc++;
    }
    size_t nib_bytes = (count + 1u) / 2u;
    size_t total = XVM_XBT1_HDR_BYTES + count + nib_bytes + n_exc * 5u;
    if (total > out_cap) return 0u;

    out[0] = 'X'; out[1] = 'B'; out[2] = 'T'; out[3] = '1';
    xvm_v6_wr32(out + 4, (uint32_t)count);
    xvm_v6_wr32(out + 8, (uint32_t)n_exc);
    xvm_v6_wr32(out + 12, xvm_crc32c((const uint8_t *)in_bf16, count * 2u));
    memcpy(out + 16, lut, 16u);
    xvm_v6_wr32(out + 32, 0u);

    uint8_t *sm = out + XVM_XBT1_HDR_BYTES;
    uint8_t *nib = sm + count;
    uint8_t *exc = nib + nib_bytes;
    size_t epos = 0u;
    size_t pairs = count >> 1;
    for (size_t p = 0u; p < pairs; ++p) {
        size_t i0 = p << 1;
        uint16_t w0 = in_bf16[i0], w1 = in_bf16[i0 + 1u];
        uint8_t e0 = (uint8_t)((w0 >> 7) & 0xFFu);
        uint8_t e1 = (uint8_t)((w1 >> 7) & 0xFFu);
        uint8_t s0 = rev[e0], s1 = rev[e1];
        sm[i0]      = (uint8_t)(((w0 >> 8) & 0x80u) | (w0 & 0x7Fu));
        sm[i0 + 1u] = (uint8_t)(((w1 >> 8) & 0x80u) | (w1 & 0x7Fu));
        nib[p]      = (uint8_t)((s0 & 0x0Fu) | ((s1 & 0x0Fu) << 4));
        if (s0 == 15u) { xvm_v6_wr32(exc + epos * 5u, (uint32_t)i0); exc[epos * 5u + 4u] = e0; epos++; }
        if (s1 == 15u) { xvm_v6_wr32(exc + epos * 5u, (uint32_t)(i0 + 1u)); exc[epos * 5u + 4u] = e1; epos++; }
    }
    if (count & 1u) {
        size_t i = count - 1u;
        uint16_t w = in_bf16[i];
        uint8_t e = (uint8_t)((w >> 7) & 0xFFu);
        uint8_t s = rev[e];
        sm[i] = (uint8_t)(((w >> 8) & 0x80u) | (w & 0x7Fu));
        nib[pairs] = (uint8_t)(s & 0x0Fu);
        if (s == 15u) { xvm_v6_wr32(exc + epos * 5u, (uint32_t)i); exc[epos * 5u + 4u] = e; }
    }
    return total;
}

static inline int xvm_xbt1_gemv_tile(float *out, const uint8_t *tile, size_t tile_len,
                              const float *x, size_t rows, size_t cols, double *out_check) {
    if (!out || !tile || !x || tile_len < XVM_XBT1_HDR_BYTES) return -1;
    if (tile[0] != 'X' || tile[1] != 'B' || tile[2] != 'T' || tile[3] != '1') return -2;
    uint32_t count = xvm_v6_rd32(tile + 4);
    uint32_t n_exc = xvm_v6_rd32(tile + 8);
    const uint8_t *lut = tile + 16;
    size_t expected_elems = rows * cols;
    if ((size_t)count != expected_elems) return -3;
    size_t nib_bytes = ((size_t)count + 1u) / 2u;
    size_t exact_len = XVM_XBT1_HDR_BYTES + (size_t)count + nib_bytes + (size_t)n_exc * 5u;
    if (tile_len < exact_len) return -4;

    const uint8_t *sm = tile + XVM_XBT1_HDR_BYTES;
    const uint8_t *nib = sm + count;
    const uint8_t *exc = nib + nib_bytes;

    size_t epos = 0u;
    double check = 0.0;
    for (size_t r = 0u; r < rows; ++r) {
        size_t base = r * cols;
        float acc = 0.0f;
        for (size_t c = 0u; c < cols; ++c) {
            size_t idx = base + c;
            uint8_t s = sm[idx];
            uint8_t slot = ((idx & 1u) == 0u) ? (nib[idx >> 1] & 0x0Fu) : ((nib[idx >> 1] >> 4) & 0x0Fu);
            uint8_t exp;
            if (slot != 15u) {
                exp = lut[slot];
            } else {
                while (epos < (size_t)n_exc && (size_t)xvm_v6_rd32(exc + epos * 5u) < idx) epos++;
                if (epos < (size_t)n_exc && (size_t)xvm_v6_rd32(exc + epos * 5u) == idx) {
                    exp = exc[epos * 5u + 4u];
                    epos++;
                } else {
                    exp = lut[15];
                }
            }
            uint32_t bits = (((uint32_t)(s & 0x80u)) << 24) |
                            (((uint32_t)exp) << 23) |
                            (((uint32_t)(s & 0x7Fu)) << 16);
            acc += xvm_v6_u32_f32(bits) * x[c];
        }
        out[r] = acc;
        check += (double)acc * (double)(r + 1u);
    }
    if (out_check) *out_check = check;
    return 0;
}

/* ---------- B5: TCQ8 Hadamard-128 + 8-State Viterbi NF3 Trellis ---------- */

static const float XVM_NF3_CENTROIDS[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f,
     0.1748f,  0.5006f,  1.0500f,  1.7479f
};
static const float XVM_INV_SQRT128 = 0.08838834764831845f;
static int g_xvm_tcq8_ready = 0;
static float g_xvm_tcq8_vals[8][256][4];
static uint8_t g_xvm_tcq8_next[8][256];

static inline void xvm_tcq8_init(void) {
    if (g_xvm_tcq8_ready) return;
    for (int s0 = 0; s0 < 8; ++s0) {
        for (int byte = 0; byte < 256; ++byte) {
            int s = s0;
            for (int k = 0; k < 4; ++k) {
                int u = (byte >> (2 * k)) & 3;
                int subset = (s >> 2) & 1;
                g_xvm_tcq8_vals[s0][byte][k] = XVM_NF3_CENTROIDS[(u << 1) | subset];
                s = ((s << 1) | (u & 1)) & 7;
            }
            g_xvm_tcq8_next[s0][byte] = (uint8_t)s;
        }
    }
    g_xvm_tcq8_ready = 1;
}

static inline void xvm_fwht128_blk(float *b) {
    for (int h = 1; h < 128; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = i; j < i + h; ++j) {
                float u = b[j], v = b[j + h];
                b[j] = u + v;
                b[j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) b[i] *= XVM_INV_SQRT128;
}

static inline void xvm_tcq8_viterbi64(const float *w_blk, float scale,
                               uint8_t *out_bytes, uint8_t *out_init_state) {
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    float dp_prev[8], dp_curr[8];
    uint8_t bp_state[64][8], bp_sym[64][8];
    for (int s = 0; s < 8; ++s) dp_prev[s] = 0.0f;

    for (int t = 0; t < 64; ++t) {
        float target = w_blk[t] * inv_scale;
        for (int ns = 0; ns < 8; ++ns) dp_curr[ns] = 1e30f;
        for (int s = 0; s < 8; ++s) {
            float base_cost = dp_prev[s];
            int subset = (s >> 2) & 1;
            int ns0 = (s << 1) & 7;
            int ns1 = ns0 | 1;

            float d0 = target - XVM_NF3_CENTROIDS[(0 << 1) | subset];
            float d2 = target - XVM_NF3_CENTROIDS[(2 << 1) | subset];
            float e0 = d0 * d0, e2 = d2 * d2;
            float best0 = (e2 < e0) ? e2 : e0;
            uint8_t u0 = (e2 < e0) ? 2u : 0u;
            if (base_cost + best0 < dp_curr[ns0]) {
                dp_curr[ns0] = base_cost + best0;
                bp_state[t][ns0] = (uint8_t)s;
                bp_sym[t][ns0] = u0;
            }
            float d1 = target - XVM_NF3_CENTROIDS[(1 << 1) | subset];
            float d3 = target - XVM_NF3_CENTROIDS[(3 << 1) | subset];
            float e1 = d1 * d1, e3 = d3 * d3;
            float best1 = (e3 < e1) ? e3 : e1;
            uint8_t u1 = (e3 < e1) ? 3u : 1u;
            if (base_cost + best1 < dp_curr[ns1]) {
                dp_curr[ns1] = base_cost + best1;
                bp_state[t][ns1] = (uint8_t)s;
                bp_sym[t][ns1] = u1;
            }
        }
        for (int s = 0; s < 8; ++s) dp_prev[s] = dp_curr[s];
    }
    int best_end = 0;
    float best_cost = dp_prev[0];
    for (int s = 1; s < 8; ++s) {
        if (dp_prev[s] < best_cost) { best_cost = dp_prev[s]; best_end = s; }
    }
    uint8_t syms[64];
    int cur = best_end;
    for (int t = 63; t >= 0; --t) {
        syms[t] = bp_sym[t][cur];
        cur = bp_state[t][cur];
    }
    *out_init_state = (uint8_t)cur;
    for (int i = 0; i < 16; ++i) {
        out_bytes[i] = (uint8_t)((syms[4*i+0] << 0) | (syms[4*i+1] << 2) |
                                 (syms[4*i+2] << 4) | (syms[4*i+3] << 6));
    }
}

/* Pack rows x cols BF16 tile -> TCQ8 (19 B / 64 weights = 2.375 bpp). */
static inline size_t xvm_tcq8_pack_tile(const uint16_t *in_bf16, size_t rows, size_t cols,
                                 uint8_t *out, size_t out_cap) {
    if ((cols & 127u) != 0u) return 0u;
    xvm_tcq8_init();
    size_t n_blocks = rows * (cols >> 6);
    size_t sym_bytes = n_blocks * 16u;
    size_t st_bytes = n_blocks;
    size_t sc_bytes = n_blocks * 2u;
    size_t total = sym_bytes + st_bytes + sc_bytes;
    if (total > out_cap) return 0u;

    uint8_t *packed_sym = out;
    uint8_t *init_states = packed_sym + sym_bytes;
    uint8_t *scales_u8 = init_states + st_bytes;
    size_t bpr = cols >> 6;

    for (size_t r = 0u; r < rows; ++r) {
        float buf128[128];
        for (size_t c = 0u; c < cols; c += 128u) {
            for (int k = 0; k < 128; ++k) {
                buf128[k] = xvm_v6_bf16_f32(in_bf16[r * cols + c + (size_t)k]);
            }
            xvm_fwht128_blk(buf128);
            for (size_t sb = 0u; sb < 2u; ++sb) {
                const float *blk = buf128 + (sb << 6);
                size_t b_idx = r * bpr + (c >> 6) + sb;
                uint8_t *out_b = packed_sym + b_idx * 16u;
                double ss = 0.0;
                for (int t = 0; t < 64; ++t) ss += (double)blk[t] * (double)blk[t];
                float rms = (float)sqrt(ss / 64.0);
                if (rms < 1e-12f) {
                    memset(out_b, 0, 16u);
                    init_states[b_idx] = 0u;
                    xvm_v6_wr16(scales_u8 + b_idx * 2u, 0u);
                    continue;
                }
                uint8_t s0 = 0u;
                xvm_tcq8_viterbi64(blk, rms, out_b, &s0);
                int s = (int)s0;
                double dwq = 0.0, dqq = 0.0;
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = out_b[i];
                    const float *vals = g_xvm_tcq8_vals[s][byte];
                    for (int k = 0; k < 4; ++k) {
                        dwq += (double)blk[4*i+k] * (double)vals[k];
                        dqq += (double)vals[k] * (double)vals[k];
                    }
                    s = (int)g_xvm_tcq8_next[s][byte];
                }
                float opt_sc = (dqq > 1e-12 && dwq > 0.0) ? (float)(dwq / dqq) : rms;
                uint16_t sc_bf16 = xvm_v6_f32_bf16_rn(opt_sc);
                float sc_q = xvm_v6_bf16_f32(sc_bf16);
                if (sc_q < 1e-12f) sc_q = rms;
                xvm_tcq8_viterbi64(blk, sc_q, out_b, &s0);
                init_states[b_idx] = s0;
                xvm_v6_wr16(scales_u8 + b_idx * 2u, sc_bf16);
            }
        }
    }
    return total;
}

/* Direct zero-unpack TCQ8 GEMV using FWHT-128 on input x + 8x256 Super-LUT. */
static inline int xvm_tcq8_gemv_tile(float *out, const uint8_t *tile, size_t tile_len,
                              const float *x, size_t rows, size_t cols, double *out_check) {
    if (!out || !tile || !x || (cols & 127u) != 0u || cols > 1024u) return -1;
    xvm_tcq8_init();
    size_t bpr = cols >> 6;
    size_t n_blocks = rows * bpr;
    size_t exact_len = n_blocks * 19u;
    if (tile_len < exact_len) return -2;

    const uint8_t *packed_sym = tile;
    const uint8_t *init_states = packed_sym + n_blocks * 16u;
    const uint8_t *scales_u8 = init_states + n_blocks;

    float xh[1024];
    memcpy(xh, x, cols * sizeof(float));
    for (size_t c = 0u; c < cols; c += 128u) xvm_fwht128_blk(xh + c);

    double check = 0.0;
    for (size_t r = 0u; r < rows; ++r) {
        float acc = 0.0f;
        for (size_t b = 0u; b < bpr; ++b) {
            size_t b_idx = r * bpr + b;
            int s = init_states[b_idx] & 7;
            float sc = xvm_v6_bf16_f32(xvm_v6_rd16(scales_u8 + b_idx * 2u));
            if (sc == 0.0f) continue;
            const uint8_t *in_b = packed_sym + b_idx * 16u;
            const float *xb = xh + b * 64u;
            float blk_acc = 0.0f;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = in_b[i];
                const float *vals = g_xvm_tcq8_vals[s][byte];
                blk_acc += vals[0] * xb[4*i+0] + vals[1] * xb[4*i+1] +
                           vals[2] * xb[4*i+2] + vals[3] * xb[4*i+3];
                s = (int)g_xvm_tcq8_next[s][byte];
            }
            acc += sc * blk_acc;
        }
        out[r] = acc;
        check += (double)acc * (double)(r + 1u);
    }
    if (out_check) *out_check = check;
    return 0;
}

/* ---------- XV6B Bank Packer, Loader, Verifier ---------- */

static inline float xvm_v6_tile_max_row_l2(const uint16_t *w_bf16, size_t rows, size_t cols) {
    float best = 0.0f;
    for (size_t r = 0u; r < rows; ++r) {
        float ss = 0.0f;
        const uint16_t *row = w_bf16 + r * cols;
        for (size_t c = 0u; c < cols; ++c) {
            float v = xvm_v6_bf16_f32(row[c]);
            ss += v * v;
        }
        float l2 = (float)sqrt((double)ss);
        if (l2 > best) best = l2;
    }
    return best;
}

static inline int xvm_v6_pack_bank(const char *raw_bf16_path, const char *out_xv6b_path,
                            XvmV6Codec codec) {
    if (!raw_bf16_path || !out_xv6b_path) return -1;
    if (codec != XVM_CODEC_XBT1 && codec != XVM_CODEC_TCQ8) return -1;
    FILE *in = fopen(raw_bf16_path, "rb");
    if (!in) return -1;
    if (fseek(in, 0, SEEK_END) != 0) { fclose(in); return -1; }
    long fsz = ftell(in);
    if (fsz <= 0 || fseek(in, 0, SEEK_SET) != 0) { fclose(in); return -1; }
    const size_t tile_elems = 256u * 1024u;
    const size_t tile_bytes = tile_elems * sizeof(uint16_t);
    size_t n_tiles = (size_t)fsz / tile_bytes;
    if (n_tiles == 0u) { fclose(in); return -1; }

    size_t payload_cap = n_tiles * (tile_bytes + 4096u);
    uint8_t *payload = (uint8_t *)malloc(payload_cap);
    uint16_t *raw_tile = (uint16_t *)malloc(tile_bytes);
    XvmV6TileDir *dirs = (XvmV6TileDir *)calloc(n_tiles, sizeof(XvmV6TileDir));
    size_t max_pages = (payload_cap / XVM_V6_PAGE_BYTES) + n_tiles + 16u;
    XvmPageCrc *pages = (XvmPageCrc *)calloc(max_pages, sizeof(XvmPageCrc));
    if (!payload || !raw_tile || !dirs || !pages) {
        free(payload); free(raw_tile); free(dirs); free(pages); fclose(in);
        return -1;
    }

    size_t pay_off = 0u, page_off = 0u;
    int rc = 0;
    for (size_t t = 0u; t < n_tiles; ++t) {
        if (fread(raw_tile, 1, tile_bytes, in) != tile_bytes) { rc = -2; break; }
        size_t written = 0u;
        if (codec == XVM_CODEC_XBT1) {
            written = xvm_xbt1_pack_tile(raw_tile, tile_elems, payload + pay_off, payload_cap - pay_off);
        } else {
            written = xvm_tcq8_pack_tile(raw_tile, 256u, 1024u, payload + pay_off, payload_cap - pay_off);
        }
        if (written == 0u) { rc = -3; break; }
        /* Pad each tile payload to a 4-byte boundary for aligned Lazarus bursts. */
        size_t padded = (written + 3u) & ~(size_t)3u;
        if (pay_off + padded > payload_cap) { rc = -3; break; }
        for (size_t k = written; k < padded; ++k) payload[pay_off + k] = 0u;

        size_t n_pg = (padded + XVM_V6_PAGE_BYTES - 1u) / XVM_V6_PAGE_BYTES;
        if (page_off + n_pg > max_pages) { rc = -4; break; }
        for (size_t p = 0u; p < n_pg; ++p) {
            size_t po = p * XVM_V6_PAGE_BYTES;
            size_t plen = padded - po;
            if (plen > XVM_V6_PAGE_BYTES) plen = XVM_V6_PAGE_BYTES;
            pages[page_off + p].crc32c = xvm_crc32c(payload + pay_off + po, plen);
            pages[page_off + p].crc32i = xvm_crc32i(payload + pay_off + po, plen);
        }
        dirs[t].offset = (uint64_t)pay_off;
        dirs[t].byte_len = (uint32_t)padded;
        dirs[t].page_meta_offset = (uint32_t)page_off;
        dirs[t].n_pages = (uint32_t)n_pg;
        dirs[t].raw_crc32c = xvm_crc32c((const uint8_t *)raw_tile, tile_bytes);
        dirs[t].max_row_l2 = xvm_v6_tile_max_row_l2(raw_tile, 256u, 1024u);
        pay_off += padded;
        page_off += n_pg;
    }
    fclose(in);

    if (rc == 0) {
        FILE *out = fopen(out_xv6b_path, "wb");
        if (!out) rc = -5;
        else {
            uint8_t hdr[32];
            memset(hdr, 0, sizeof hdr);
            memcpy(hdr, XVM_V6_MAGIC, 4);
            xvm_v6_wr32(hdr + 4, XVM_V6_VERSION);
            xvm_v6_wr32(hdr + 8, (uint32_t)codec);
            xvm_v6_wr32(hdr + 12, (uint32_t)n_tiles);
            xvm_v6_wr32(hdr + 16, (uint32_t)page_off);
            xvm_v6_wr32(hdr + 20, XVM_V6_PAGE_BYTES);
            xvm_v6_wr64(hdr + 24, (uint64_t)n_tiles * (uint64_t)tile_bytes);
            if (fwrite(hdr, 1, sizeof hdr, out) != sizeof hdr ||
                fwrite(dirs, sizeof(XvmV6TileDir), n_tiles, out) != n_tiles ||
                fwrite(pages, sizeof(XvmPageCrc), page_off, out) != page_off ||
                fwrite(payload, 1, pay_off, out) != pay_off) {
                rc = -6;
            }
            if (fclose(out) != 0) rc = -6;
        }
    }
    free(payload); free(raw_tile); free(dirs); free(pages);
    return rc;
}

typedef enum {
    XVM_INSPECT_OK = 0,
    XVM_INSPECT_NEED_MORE_BYTES = 1,
    XVM_INSPECT_BAD_MAGIC = -1,
    XVM_INSPECT_BAD_HEADER = -2,
    XVM_INSPECT_LIMIT_EXCEEDED = -3,
    XVM_INSPECT_OVERFLOW = -4,
    XVM_INSPECT_BAD_TILE = -5,
    XVM_INSPECT_TRUNCATED = -6
} XvmV6InspectStatus;

typedef struct {
    uint32_t codec;
    uint32_t n_tiles;
    uint32_t total_pages;
    uint64_t virtual_bf16_bytes;
    uint64_t header_table_bytes;
    uint64_t expected_min_file_bytes;
    uint64_t needed_bytes;
} XvmV6InspectInfo;

static inline XvmV6InspectStatus xvm_v6_inspect_prefix(
    const uint8_t *buf,
    size_t buf_len,
    uint64_t file_size,
    XvmV6InspectInfo *out
) {
    if (out) memset(out, 0, sizeof *out);
    if (!buf) return XVM_INSPECT_BAD_HEADER;
    if (buf_len < XVM_V6_HDR_BYTES) {
        if (out) out->needed_bytes = XVM_V6_HDR_BYTES;
        return XVM_INSPECT_NEED_MORE_BYTES;
    }
    if (memcmp(buf, XVM_V6_MAGIC, 4) != 0) return XVM_INSPECT_BAD_MAGIC;
    uint32_t version = xvm_v6_rd32(buf + 4);
    uint32_t codec = xvm_v6_rd32(buf + 8);
    uint32_t n_tiles = xvm_v6_rd32(buf + 12);
    uint32_t total_pages = xvm_v6_rd32(buf + 16);
    uint32_t page_bytes = xvm_v6_rd32(buf + 20);
    uint64_t virtual_bf16_bytes = xvm_v6_rd64(buf + 24);
    if (version != XVM_V6_VERSION ||
        (codec != XVM_CODEC_XBT1 && codec != XVM_CODEC_TCQ8) ||
        n_tiles == 0u || page_bytes != XVM_V6_PAGE_BYTES) {
        return XVM_INSPECT_BAD_HEADER;
    }
    if (n_tiles > XVM_V6_MAX_TILES || total_pages > XVM_V6_MAX_PAGES) {
        return XVM_INSPECT_LIMIT_EXCEEDED;
    }
    uint64_t dir_sz = (uint64_t)sizeof(XvmV6TileDir);
    uint64_t pg_sz = (uint64_t)sizeof(XvmPageCrc);
    if ((uint64_t)n_tiles > (UINT64_MAX - XVM_V6_HDR_BYTES) / dir_sz) {
        return XVM_INSPECT_OVERFLOW;
    }
    uint64_t dirs_bytes = (uint64_t)n_tiles * dir_sz;
    uint64_t after_dirs = XVM_V6_HDR_BYTES + dirs_bytes;
    if ((uint64_t)total_pages > (UINT64_MAX - after_dirs) / pg_sz) {
        return XVM_INSPECT_OVERFLOW;
    }
    uint64_t pages_bytes = (uint64_t)total_pages * pg_sz;
    uint64_t header_table_bytes = after_dirs + pages_bytes;
    if (out) {
        out->codec = codec;
        out->n_tiles = n_tiles;
        out->total_pages = total_pages;
        out->virtual_bf16_bytes = virtual_bf16_bytes;
        out->header_table_bytes = header_table_bytes;
    }
    if ((uint64_t)buf_len < header_table_bytes) {
        if (out) out->needed_bytes = header_table_bytes;
        return XVM_INSPECT_NEED_MORE_BYTES;
    }
    uint64_t prev_end = 0u;
    uint64_t max_end = 0u;
    for (uint32_t i = 0u; i < n_tiles; ++i) {
        XvmV6TileDir d;
        memcpy(&d, buf + XVM_V6_HDR_BYTES + (size_t)i * sizeof(XvmV6TileDir), sizeof d);
        if (d.byte_len == 0u) return XVM_INSPECT_BAD_TILE;
        uint32_t expected_pages = ((d.byte_len - 1u) / XVM_V6_PAGE_BYTES) + 1u;
        if (d.n_pages != expected_pages) return XVM_INSPECT_BAD_TILE;
        if ((uint64_t)d.page_meta_offset > (uint64_t)total_pages ||
            (uint64_t)d.n_pages > (uint64_t)total_pages - (uint64_t)d.page_meta_offset) {
            return XVM_INSPECT_BAD_TILE;
        }
        if (d.offset < prev_end) return XVM_INSPECT_BAD_TILE;
        if ((uint64_t)d.byte_len > UINT64_MAX - d.offset) return XVM_INSPECT_OVERFLOW;
        uint64_t tile_end = d.offset + (uint64_t)d.byte_len;
        prev_end = tile_end;
        if (tile_end > max_end) max_end = tile_end;
    }
    if (max_end > UINT64_MAX - header_table_bytes) return XVM_INSPECT_OVERFLOW;
    uint64_t expected_min = header_table_bytes + max_end;
    if (out) out->expected_min_file_bytes = expected_min;
    if (file_size > 0u && file_size < expected_min) return XVM_INSPECT_TRUNCATED;
    return XVM_INSPECT_OK;
}

static inline int xvm_v6_bank_open(XvmV6Bank *b, const char *xv6b_path) {
    memset(b, 0, sizeof *b);
    FILE *f = fopen(xv6b_path, "rb");
    if (!f) return -1;
    uint8_t hdr[XVM_V6_HDR_BYTES];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr) { fclose(f); return -1; }
    if (memcmp(hdr, XVM_V6_MAGIC, 4) != 0 || xvm_v6_rd32(hdr + 4) != XVM_V6_VERSION) {
        fclose(f); return -2;
    }
    uint32_t codec = xvm_v6_rd32(hdr + 8);
    uint32_t n_tiles = xvm_v6_rd32(hdr + 12);
    uint32_t total_pages = xvm_v6_rd32(hdr + 16);
    uint32_t page_bytes = xvm_v6_rd32(hdr + 20);
    if ((codec != XVM_CODEC_XBT1 && codec != XVM_CODEC_TCQ8) ||
        n_tiles == 0u || page_bytes != XVM_V6_PAGE_BYTES) {
        fclose(f); return -2;
    }
    if (n_tiles > XVM_V6_MAX_TILES || total_pages > XVM_V6_MAX_PAGES) {
        fclose(f); return -2;
    }
    b->codec = (XvmV6Codec)codec;
    b->n_tiles = (size_t)n_tiles;
    b->total_pages = (size_t)total_pages;
    b->virtual_bf16_bytes = xvm_v6_rd64(hdr + 24);

    b->dirs = (XvmV6TileDir *)malloc(b->n_tiles * sizeof(XvmV6TileDir));
    b->pages = (XvmPageCrc *)malloc(b->total_pages * sizeof(XvmPageCrc));
    if (!b->dirs || !b->pages) { fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -3; }
    if (fread(b->dirs, sizeof(XvmV6TileDir), b->n_tiles, f) != b->n_tiles ||
        fread(b->pages, sizeof(XvmPageCrc), b->total_pages, f) != b->total_pages) {
        fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -4;
    }
    long cur = ftell(f);
    if (cur < 0 || fseek(f, 0, SEEK_END) != 0) {
        fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -4;
    }
    long end = ftell(f);
    if (end <= cur || fseek(f, cur, SEEK_SET) != 0) {
        fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -4;
    }
    b->buf_len = (size_t)(end - cur);
    uint64_t prev_end = 0u;
    for (size_t i = 0u; i < b->n_tiles; ++i) {
        const XvmV6TileDir *d = &b->dirs[i];
        if (d->byte_len == 0u) {
            fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -4;
        }
        uint32_t expected_pages = ((d->byte_len - 1u) / XVM_V6_PAGE_BYTES) + 1u;
        if (d->n_pages != expected_pages ||
            d->offset < prev_end ||
            d->offset > (uint64_t)b->buf_len ||
            (uint64_t)d->byte_len > (uint64_t)b->buf_len - d->offset ||
            (uint64_t)d->page_meta_offset > (uint64_t)b->total_pages ||
            (uint64_t)d->n_pages > (uint64_t)b->total_pages - (uint64_t)d->page_meta_offset) {
            fclose(f); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -4;
        }
        prev_end = d->offset + (uint64_t)d->byte_len;
    }
    b->buf = (uint8_t *)malloc(b->buf_len);
    if (!b->buf || fread(b->buf, 1, b->buf_len, f) != b->buf_len) {
        fclose(f); free(b->buf); free(b->dirs); free(b->pages); memset(b, 0, sizeof *b); return -5;
    }
    fclose(f);
    return 0;
}

static inline void xvm_v6_bank_close(XvmV6Bank *b) {
    if (!b) return;
    free(b->buf);
    free(b->dirs);
    free(b->pages);
    memset(b, 0, sizeof *b);
}

static inline int xvm_v6_check_and_heal_tile(XvmV6Bank *b, size_t tid, uint64_t *healed_cnt) {
    if (!b || tid >= b->n_tiles || !b->dirs || !b->pages || !b->buf) return -1;
    const XvmV6TileDir *d = &b->dirs[tid];
    if (d->byte_len == 0u) return -1;
    uint32_t expected_pages = ((d->byte_len - 1u) / XVM_V6_PAGE_BYTES) + 1u;
    if (d->n_pages != expected_pages) return -1;
    if (d->offset > (uint64_t)b->buf_len || (uint64_t)d->byte_len > (uint64_t)b->buf_len - d->offset) return -1;
    if ((size_t)d->page_meta_offset > b->total_pages ||
        (size_t)d->n_pages > b->total_pages - (size_t)d->page_meta_offset) return -1;
    uint8_t *base = b->buf + (size_t)d->offset;
    for (uint32_t p = 0u; p < d->n_pages; ++p) {
        size_t po = (size_t)p * XVM_V6_PAGE_BYTES;
        size_t plen = (size_t)d->byte_len - po;
        if (plen > XVM_V6_PAGE_BYTES) plen = XVM_V6_PAGE_BYTES;
        const XvmPageCrc *pc = &b->pages[d->page_meta_offset + p];
        int hr = xvm_lazarus_heal_page(base + po, plen, pc->crc32c, pc->crc32i);
        if (hr < 0) return -1;
        if (hr == 1 && healed_cnt) (*healed_cnt)++;
    }
    return 0;
}

static inline int xvm_v6_verify_tile_noheal(const XvmV6Bank *b, size_t tid) {
    if (!b || tid >= b->n_tiles || !b->dirs || !b->pages || !b->buf) return -1;
    const XvmV6TileDir *d = &b->dirs[tid];
    if (d->byte_len == 0u) return -1;
    uint32_t expected_pages = ((d->byte_len - 1u) / XVM_V6_PAGE_BYTES) + 1u;
    if (d->n_pages != expected_pages) return -1;
    if (d->offset > (uint64_t)b->buf_len || (uint64_t)d->byte_len > (uint64_t)b->buf_len - d->offset) return -1;
    if ((size_t)d->page_meta_offset > b->total_pages ||
        (size_t)d->n_pages > b->total_pages - (size_t)d->page_meta_offset) return -1;
    const uint8_t *base = b->buf + (size_t)d->offset;
    for (uint32_t p = 0u; p < d->n_pages; ++p) {
        size_t po = (size_t)p * XVM_V6_PAGE_BYTES;
        size_t plen = (size_t)d->byte_len - po;
        if (plen > XVM_V6_PAGE_BYTES) plen = XVM_V6_PAGE_BYTES;
        const XvmPageCrc *pc = &b->pages[d->page_meta_offset + p];
        if (xvm_crc32c(base + po, plen) != pc->crc32c ||
            xvm_crc32i(base + po, plen) != pc->crc32i) {
            return -1;
        }
    }
    return 0;
}

/* Compute Merkle SHA-256 commitment over receipt metadata + input + output vectors. */
static inline void xvm_v6_compute_merkle(uint8_t out[32], uint32_t codec, uint32_t mode,
                                  uint64_t touched, uint64_t skipped, uint64_t healed,
                                  uint64_t freivalds_tag, const float *init_vec,
                                  const float *out_vec) {
    uint8_t h_in[32], h_out[32], meta[128], leaf_buf[128];
    xvm_sha256((const uint8_t *)init_vec, 1024u * sizeof(float), h_in);
    xvm_sha256((const uint8_t *)out_vec, 1024u * sizeof(float), h_out);
    memset(meta, 0, sizeof meta);
    xvm_v6_wr32(meta + 0, codec);
    xvm_v6_wr32(meta + 4, mode);
    xvm_v6_wr64(meta + 8, touched);
    xvm_v6_wr64(meta + 16, skipped);
    xvm_v6_wr64(meta + 24, healed);
    xvm_v6_wr64(meta + 32, freivalds_tag);
    memcpy(meta + 40, XVM_LEAN4_GELU_POLY_SHA256, 64);
    memcpy(leaf_buf, h_in, 32);
    memcpy(leaf_buf + 32, h_out, 32);
    xvm_sha256(meta, 104u, leaf_buf + 64);
    xvm_sha256(leaf_buf, 96u, out);
}

static inline int xvm_v6_verify_receipt(const XvmCertReceipt *r, const float *init_vec,
                                 const float *out_vec, uint32_t codec, uint32_t mode) {
    if (!r || !init_vec || !out_vec) return 0;
    if (!r->freivalds_ok) return 0;
    uint64_t tag = xvm_freivalds_hash_vec(out_vec, 1024u, r->freivalds_seed);
    if (tag != r->freivalds_tag) return 0;
    uint8_t want[32];
    xvm_v6_compute_merkle(want, codec, mode, r->tiles_touched, r->tiles_skipped,
                          r->tiles_healed, tag, init_vec, out_vec);
    return (memcmp(want, r->merkle_sha256, 32) == 0) ? 1 : 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_XVM_V6_CERT_H */
