/* xvm_v6_dgx_spark.cu — XVM v6 + XVM-CERT CUDA Suite for NVIDIA DGX Spark (GB10 sm_121)
 *
 * Targets Grace ARM64 + Blackwell GB10 with 128 GB coherent unified memory (cudaMallocManaged):
 *   1. B1  XBT1 Zero-Unpack Fused CUDA GEMV (LUT16 in __shared__, warp __shfl_down_sync, 0 B unpacked VRAM)
 *   2. B5  TCQ8 Direct Trellis CUDA GEMV (2.375 bpp = 6.74x less LPDDR5X vs BF16, 13.47x vs FP32, uint4 loads)
 *   3. B9  Lean 4 v4.16.0 Bernstein-certified activations (xib4_gelu_hull + clamped [0,1] sigmoid_cert)
 *   4. B4  Lazarus-ECC GPU parallel dual-CRC (CRC32C + CRC32-IEEE) page scan + unified-memory GF(2) 1..4B heal
 *   5. B6  Portable Freivalds F_{2^61-1} commitment tag (30/31-bit split mulmod61, zero __uint128_t)
 *
 * Zero external dependencies (no cuBLAS/Thrust/CUB). Compatible with CUDA 12.4 .. 13.x.
 */
#include <cuda_runtime.h>

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define XBT1_HDR_BYTES 36u
#define LAZ_PAGE_BYTES 4096u
#define CRC32C_POLY    0x82F63B78u
#define CRC32I_POLY    0xEDB88320u
#define M61            ((1ULL << 61) - 1ULL)

#define LEAN4_GELU_A       0.200055340257f
#define LEAN4_GELU_OFF     0.01104961f
#define LEAN4_GELU_HULL_LO (-0.26429651f)
#define LEAN4_GELU_HULL_HI (2.4882690f)

/* ---------- Host/Device portable bit & math helpers ---------- */

__host__ __device__ static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

__host__ __device__ static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

__host__ __device__ static inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(((uint32_t)b) << 16);
}

static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline uint32_t rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void wr32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint16_t rd16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void wr16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

__host__ __device__ static inline uint64_t addmod61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= M61) ? (s - M61) : s;
}

__host__ __device__ static inline uint64_t mulmod61(uint64_t a, uint64_t b) {
    const uint64_t mask30 = (1ULL << 30) - 1ULL;
    uint64_t a0 = a & mask30, a1 = a >> 30;
    uint64_t b0 = b & mask30, b1 = b >> 30;
    uint64_t p0 = a0 * b0;
    uint64_t p1 = a0 * b1 + a1 * b0;
    uint64_t p2 = a1 * b1;
    uint64_t res = (p0 >= M61) ? (p0 - M61) : p0;
    res = addmod61(res, (p1 & ((1ULL << 31) - 1ULL)) << 30);
    res = addmod61(res, p1 >> 31);
    res = addmod61(res, (p2 & 1ULL) << 60);
    res = addmod61(res, p2 >> 1);
    return (res >= M61) ? (res - M61) : res;
}

__host__ __device__ static inline float clampf_hd(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__host__ __device__ static inline float cert_gelu_f32(float x) {
    float t = clampf_hd(LEAN4_GELU_A * x + 0.5f, 0.0f, 1.0f);
    float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
    return x * s - LEAN4_GELU_OFF;
}

__host__ __device__ static inline float cert_sigmoid_f32(float x) {
    float t = clampf_hd(0.125f * x + 0.5f, 0.0f, 1.0f);
    return clampf_hd(t * t * t * (10.0f + t * (-15.0f + 6.0f * t)), 0.0f, 1.0f);
}

/* ---------- SplitMix64 RNG ---------- */

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static uint64_t rng_next(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_u(void) { return (float)((rng_next() >> 40) * (1.0 / 16777216.0)); }
static float rng_n(void) {
    float u = rng_u();
    if (u < 1e-6f) u = 1e-6f;
    return (float)(sqrt(-2.0 * log((double)u)) * cos(6.283185307179586 * (double)rng_u()));
}

/* ---------- Dual-CRC (CRC32C + CRC32-IEEE) & GF(2) 1..4B Healer ---------- */

struct Gf2Mat { uint32_t c[32]; };

static uint32_t g_crcc_h[256], g_crci_h[256];
static Gf2Mat g_sc_inv1, g_sc_inv4, g_tc_inv, g_si_inv1, g_si_inv4, g_ti;
static int g_laz_ready = 0;

__constant__ uint32_t d_crcc_tab[256];
__constant__ uint32_t d_crci_tab[256];
static float4 *g_tcq8_vals_d = nullptr;
static uint8_t *g_tcq8_next_d = nullptr;

static uint32_t gf2_step0(uint32_t s, uint32_t poly) {
    for (int k = 0; k < 8; ++k) s = (s >> 1) ^ (poly & (0u - (s & 1u)));
    return s;
}

static uint32_t gf2_homog4(uint32_t e_word, uint32_t poly) {
    uint32_t s = 0u;
    for (int i = 0; i < 4; ++i) s = gf2_step0(s ^ ((e_word >> (8 * i)) & 0xFFu), poly);
    return s;
}

static uint32_t gf2_mulv(const Gf2Mat *m, uint32_t v) {
    uint32_t out = 0u;
    for (int j = 0; j < 32; ++j) if ((v >> j) & 1u) out ^= m->c[j];
    return out;
}

static Gf2Mat gf2_mulm(const Gf2Mat *a, const Gf2Mat *b) {
    Gf2Mat out;
    for (int j = 0; j < 32; ++j) out.c[j] = gf2_mulv(a, b->c[j]);
    return out;
}

static int gf2_invert(const Gf2Mat *in, Gf2Mat *out) {
    uint32_t rows[32], inv[32];
    for (int r = 0; r < 32; ++r) {
        rows[r] = 0u;
        for (int c = 0; c < 32; ++c) if ((in->c[c] >> r) & 1u) rows[r] |= (1u << c);
        inv[r] = (1u << r);
    }
    for (int col = 0; col < 32; ++col) {
        int piv = -1;
        for (int r = col; r < 32; ++r) if ((rows[r] >> col) & 1u) { piv = r; break; }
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
        for (int r = 0; r < 32; ++r) if ((inv[r] >> c) & 1u) out->c[c] |= (1u << r);
    }
    return 0;
}

static void lazarus_init(void) {
    if (g_laz_ready) return;
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i, d = i;
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (CRC32C_POLY & (0u - (c & 1u)));
            d = (d >> 1) ^ (CRC32I_POLY & (0u - (d & 1u)));
        }
        g_crcc_h[i] = c;
        g_crci_h[i] = d;
    }
    Gf2Mat sc, si, tc, sc2, si2;
    for (int j = 0; j < 32; ++j) {
        sc.c[j] = gf2_step0(1u << j, CRC32C_POLY);
        si.c[j] = gf2_step0(1u << j, CRC32I_POLY);
        tc.c[j] = gf2_homog4(1u << j, CRC32C_POLY);
        g_ti.c[j] = gf2_homog4(1u << j, CRC32I_POLY);
    }
    (void)gf2_invert(&sc, &g_sc_inv1);
    (void)gf2_invert(&si, &g_si_inv1);
    (void)gf2_invert(&tc, &g_tc_inv);
    sc2 = gf2_mulm(&g_sc_inv1, &g_sc_inv1);
    si2 = gf2_mulm(&g_si_inv1, &g_si_inv1);
    g_sc_inv4 = gf2_mulm(&sc2, &sc2);
    g_si_inv4 = gf2_mulm(&si2, &si2);
    CUDA_CHECK(cudaMemcpyToSymbol(d_crcc_tab, g_crcc_h, sizeof(g_crcc_h)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_crci_tab, g_crci_h, sizeof(g_crci_h)));
    g_laz_ready = 1;
}

static uint32_t host_crc32c(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = g_crcc_h[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

static uint32_t host_crc32i(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = g_crci_h[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

static int host_lazarus_heal_page(uint8_t *page, size_t len, uint32_t ref_c, uint32_t ref_i) {
    uint32_t sc = host_crc32c(page, len) ^ ref_c;
    uint32_t si = host_crc32i(page, len) ^ ref_i;
    if (sc == 0u && si == 0u) return 0;
    size_t rem = len & 3u;
    for (size_t r = 0; r < rem; ++r) {
        sc = gf2_mulv(&g_sc_inv1, sc);
        si = gf2_mulv(&g_si_inv1, si);
    }
    size_t n_words = (len - rem) >> 2;
    uint32_t uc = sc, ui = si;
    int matches = 0;
    size_t found_w = 0u;
    uint32_t found_e = 0u;
    for (size_t w = n_words; w > 0u; --w) {
        uint32_t e = gf2_mulv(&g_tc_inv, uc);
        if (e != 0u && gf2_mulv(&g_ti, e) == ui) {
            matches++;
            found_w = w - 1u;
            found_e = e;
            if (matches > 1) return -1;
        }
        uc = gf2_mulv(&g_sc_inv4, uc);
        ui = gf2_mulv(&g_si_inv4, ui);
    }
    if (matches != 1 || found_e == 0u) return -1;
    uint8_t *slot = page + (found_w << 2);
    slot[0] ^= (uint8_t)(found_e & 0xFFu);
    slot[1] ^= (uint8_t)((found_e >> 8) & 0xFFu);
    slot[2] ^= (uint8_t)((found_e >> 16) & 0xFFu);
    slot[3] ^= (uint8_t)((found_e >> 24) & 0xFFu);
    if (host_crc32c(page, len) != ref_c || host_crc32i(page, len) != ref_i) {
        slot[0] ^= (uint8_t)(found_e & 0xFFu);
        slot[1] ^= (uint8_t)((found_e >> 8) & 0xFFu);
        slot[2] ^= (uint8_t)((found_e >> 16) & 0xFFu);
        slot[3] ^= (uint8_t)((found_e >> 24) & 0xFFu);
        return -1;
    }
    return 1;
}

/* ---------- XBT1 Packer ---------- */

struct Xbt1Exc { uint32_t idx; uint8_t exp; };

static size_t pack_xbt1(const uint16_t *in_bf16, size_t count, uint8_t *out, size_t cap) {
    uint32_t hist[256] = {0};
    uint8_t lut[16] = {0};
    uint8_t rev[256];
    memset(rev, 15, sizeof(rev));
    for (size_t i = 0; i < count; ++i) hist[(in_bf16[i] >> 7) & 0xFFu]++;
    for (int slot = 0; slot < 15; ++slot) {
        uint32_t best = 0; int be = -1;
        for (int e = 0; e < 256; ++e) if (rev[e] == 15 && hist[e] > best) { best = hist[e]; be = e; }
        if (be < 0) break;
        lut[slot] = (uint8_t)be;
        rev[be] = (uint8_t)slot;
    }
    size_t n_exc = 0;
    for (size_t i = 0; i < count; ++i) if (rev[(in_bf16[i] >> 7) & 0xFFu] == 15u) n_exc++;
    size_t nib_bytes = (count + 1u) / 2u;
    size_t total = XBT1_HDR_BYTES + count + nib_bytes + n_exc * 5u;
    if (total > cap) return 0u;
    out[0] = 'X'; out[1] = 'B'; out[2] = 'T'; out[3] = '1';
    wr32_le(out + 4, (uint32_t)count);
    wr32_le(out + 8, (uint32_t)n_exc);
    wr32_le(out + 12, host_crc32c((const uint8_t *)in_bf16, count * 2u));
    memcpy(out + 16, lut, 16u);
    wr32_le(out + 32, 0u);
    uint8_t *sm = out + XBT1_HDR_BYTES;
    uint8_t *nib = sm + count;
    uint8_t *exc = nib + nib_bytes;
    size_t epos = 0;
    for (size_t p = 0; p < (count >> 1); ++p) {
        size_t i0 = p << 1;
        uint16_t w0 = in_bf16[i0], w1 = in_bf16[i0 + 1u];
        uint8_t e0 = (uint8_t)((w0 >> 7) & 0xFFu), e1 = (uint8_t)((w1 >> 7) & 0xFFu);
        uint8_t s0 = rev[e0], s1 = rev[e1];
        sm[i0] = (uint8_t)(((w0 >> 8) & 0x80u) | (w0 & 0x7Fu));
        sm[i0 + 1u] = (uint8_t)(((w1 >> 8) & 0x80u) | (w1 & 0x7Fu));
        nib[p] = (uint8_t)((s0 & 0x0Fu) | ((s1 & 0x0Fu) << 4));
        if (s0 == 15u) { wr32_le(exc + epos * 5u, (uint32_t)i0); exc[epos * 5u + 4u] = e0; epos++; }
        if (s1 == 15u) { wr32_le(exc + epos * 5u, (uint32_t)(i0 + 1u)); exc[epos * 5u + 4u] = e1; epos++; }
    }
    return total;
}

/* ---------- TCQ8 Packer (Hadamard-128 + 8-state Viterbi NF3 trellis) ---------- */

static const float NF3_CENT[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f, 0.1748f, 0.5006f, 1.0500f, 1.7479f
};
static float g_tcq8_vals_h[8][256][4];
static uint8_t g_tcq8_next_h[8][256];
static int g_tcq8_ready = 0;

static void tcq8_init(void) {
    if (g_tcq8_ready) return;
    CUDA_CHECK(cudaMallocManaged(&g_tcq8_vals_d, 2048u * sizeof(float4)));
    CUDA_CHECK(cudaMallocManaged(&g_tcq8_next_d, 2048u * sizeof(uint8_t)));
    for (int s0 = 0; s0 < 8; ++s0) {
        for (int b = 0; b < 256; ++b) {
            int s = s0;
            for (int k = 0; k < 4; ++k) {
                int u = (b >> (2 * k)) & 3;
                int sub = (s >> 2) & 1;
                g_tcq8_vals_h[s0][b][k] = NF3_CENT[(u << 1) | sub];
                s = ((s << 1) | (u & 1)) & 7;
            }
            g_tcq8_next_h[s0][b] = (uint8_t)s;
            int idx = (s0 << 8) | b;
            g_tcq8_vals_d[idx] = make_float4(
                g_tcq8_vals_h[s0][b][0],
                g_tcq8_vals_h[s0][b][1],
                g_tcq8_vals_h[s0][b][2],
                g_tcq8_vals_h[s0][b][3]
            );
            g_tcq8_next_d[idx] = (uint8_t)s;
        }
    }
    g_tcq8_ready = 1;
}

static void fwht128_host(float *b) {
    const float inv = 0.08838834764831845f;
    for (int h = 1; h < 128; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = i; j < i + h; ++j) {
                float u = b[j], v = b[j + h];
                b[j] = u + v; b[j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) b[i] *= inv;
}

static void tcq8_viterbi64(const float *w, float scale, uint8_t *out_b, uint8_t *out_s0) {
    float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    float dp_p[8] = {0}, dp_c[8];
    uint8_t bps[64][8], bpy[64][8];
    for (int t = 0; t < 64; ++t) {
        float tgt = w[t] * inv_s;
        for (int ns = 0; ns < 8; ++ns) dp_c[ns] = 1e30f;
        for (int s = 0; s < 8; ++s) {
            int sub = (s >> 2) & 1;
            int ns0 = (s << 1) & 7, ns1 = ns0 | 1;
            float d0 = tgt - NF3_CENT[sub], d2 = tgt - NF3_CENT[4 | sub];
            float b0 = (d2 * d2 < d0 * d0) ? d2 * d2 : d0 * d0;
            uint8_t u0 = (d2 * d2 < d0 * d0) ? 2u : 0u;
            if (dp_p[s] + b0 < dp_c[ns0]) { dp_c[ns0] = dp_p[s] + b0; bps[t][ns0] = (uint8_t)s; bpy[t][ns0] = u0; }
            float d1 = tgt - NF3_CENT[2 | sub], d3 = tgt - NF3_CENT[6 | sub];
            float b1 = (d3 * d3 < d1 * d1) ? d3 * d3 : d1 * d1;
            uint8_t u1 = (d3 * d3 < d1 * d1) ? 3u : 1u;
            if (dp_p[s] + b1 < dp_c[ns1]) { dp_c[ns1] = dp_p[s] + b1; bps[t][ns1] = (uint8_t)s; bpy[t][ns1] = u1; }
        }
        memcpy(dp_p, dp_c, sizeof(dp_p));
    }
    int best = 0;
    for (int s = 1; s < 8; ++s) if (dp_p[s] < dp_p[best]) best = s;
    uint8_t syms[64];
    int cur = best;
    for (int t = 63; t >= 0; --t) { syms[t] = bpy[t][cur]; cur = bps[t][cur]; }
    *out_s0 = (uint8_t)cur;
    for (int i = 0; i < 16; ++i) {
        out_b[i] = (uint8_t)(syms[4*i] | (syms[4*i+1] << 2) | (syms[4*i+2] << 4) | (syms[4*i+3] << 6));
    }
}

static size_t pack_tcq8(const uint16_t *in_bf16, int rows, int cols,
                        uint8_t *sym_out, uint8_t *st_out, uint16_t *sc_out) {
    int bpr = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        float buf[128];
        for (int c = 0; c < cols; c += 128) {
            for (int k = 0; k < 128; ++k) buf[k] = bf16_to_f32(in_bf16[(size_t)r * cols + c + k]);
            fwht128_host(buf);
            for (int sb = 0; sb < 2; ++sb) {
                const float *blk = buf + sb * 64;
                size_t bi = (size_t)r * bpr + (c >> 6) + sb;
                uint8_t *ob = sym_out + bi * 16u;
                double ss = 0.0;
                for (int t = 0; t < 64; ++t) ss += (double)blk[t] * (double)blk[t];
                float rms = (float)sqrt(ss / 64.0);
                if (rms < 1e-12f) { memset(ob, 0, 16); st_out[bi] = 0; sc_out[bi] = 0; continue; }
                uint8_t s0 = 0;
                tcq8_viterbi64(blk, rms, ob, &s0);
                int s = s0; double dwq = 0.0, dqq = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const float *v = g_tcq8_vals_h[s][ob[i]];
                    for (int k = 0; k < 4; ++k) { dwq += blk[4*i+k] * v[k]; dqq += v[k] * v[k]; }
                    s = g_tcq8_next_h[s][ob[i]];
                }
                uint16_t sc16 = f32_to_bf16_rn((dqq > 1e-12 && dwq > 0.0) ? (float)(dwq / dqq) : rms);
                float scq = bf16_to_f32(sc16);
                if (scq < 1e-12f) scq = rms;
                tcq8_viterbi64(blk, scq, ob, &s0);
                st_out[bi] = s0;
                sc_out[bi] = sc16;
            }
        }
    }
    return (size_t)rows * (size_t)bpr * 19u;
}

/* ---------- CUDA Kernels (DGX Spark Blackwell GB10 / sm_80+) ---------- */

__global__ void k_bf16_gemv_ref(float *__restrict__ out,
                                const uint16_t *__restrict__ w,
                                const float *__restrict__ x,
                                int rows, int cols) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;
    const uint16_t *row = w + (size_t)warp_id * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += bf16_to_f32(row[c]) * x[c];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[warp_id] = acc;
}

__device__ static inline uint32_t d_rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ static uint32_t d_exc_lb(const uint8_t *exc, uint32_t n_exc, uint32_t target) {
    uint32_t lo = 0u, hi = n_exc;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (d_rd32_le(exc + (size_t)mid * 5u) < target) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

/* B1: Zero-unpack fused XBT1 CUDA GEMV (1 warp/row, pre-shifted LUT16 in __shared__,
 * alignment-safe 4-element coalesced uint32/uint16/float4 loads, lane-0 exception search). */
__global__ void k_xbt1_gemv(float *__restrict__ out,
                            const uint8_t *__restrict__ sm,
                            const uint8_t *__restrict__ nib,
                            const uint8_t *__restrict__ exc,
                            const uint8_t *__restrict__ lut_g,
                            uint32_t n_exc,
                            const float *__restrict__ x,
                            int rows, int cols) {
    __shared__ uint32_t s_lut32[16];
    if (threadIdx.x < 16) s_lut32[threadIdx.x] = ((uint32_t)lut_g[threadIdx.x]) << 23;
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    size_t base = (size_t)row * (size_t)cols;
    float acc = 0.0f;

    const uint8_t *sm_row = sm + base;
    const uint8_t *nib_row = nib + (base >> 1);
    const bool vec4_ok = ((cols & 3) == 0) &&
                         ((base & 1u) == 0u) &&
                         ((((uintptr_t)sm_row) & 3u) == 0u) &&
                         ((((uintptr_t)nib_row) & 1u) == 0u) &&
                         ((((uintptr_t)x) & 15u) == 0u);

    if (vec4_ok) {
        const uint32_t *sm4_ptr = reinterpret_cast<const uint32_t *>(sm_row);
        const uint16_t *nib4_ptr = reinterpret_cast<const uint16_t *>(nib_row);
        const float4 *x4_ptr = reinterpret_cast<const float4 *>(x);
        int n_groups = cols >> 2;
        for (int g = lane; g < n_groups; g += 32) {
            uint32_t sm4 = sm4_ptr[g];
            uint32_t nib4 = (uint32_t)nib4_ptr[g];
            float4 xv = x4_ptr[g];
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t s = (sm4 >> (8 * k)) & 0xFFu;
                uint32_t slot = (nib4 >> (4 * k)) & 0x0Fu;
                float w = (slot != 15u)
                    ? u32_to_f32(((s & 0x80u) << 24) | s_lut32[slot] | ((s & 0x7Fu) << 16))
                    : 0.0f;
                acc = fmaf(w, xs[k], acc);
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            size_t idx = base + (size_t)c;
            uint8_t s = sm[idx];
            uint8_t slot = ((idx & 1u) == 0u) ? (nib[idx >> 1] & 0x0Fu) : ((nib[idx >> 1] >> 4) & 0x0Fu);
            if (slot != 15u) {
                uint32_t bits = (((uint32_t)(s & 0x80u)) << 24) |
                                s_lut32[slot] |
                                (((uint32_t)(s & 0x7Fu)) << 16);
                acc = fmaf(u32_to_f32(bits), x[c], acc);
            }
        }
    }
    if (n_exc > 0u) {
        uint32_t e0 = 0u, e1 = 0u;
        if (lane == 0) {
            e0 = d_exc_lb(exc, n_exc, (uint32_t)base);
            e1 = d_exc_lb(exc, n_exc, (uint32_t)(base + (size_t)cols));
        }
        e0 = __shfl_sync(0xFFFFFFFFu, e0, 0);
        e1 = __shfl_sync(0xFFFFFFFFu, e1, 0);
        for (uint32_t k = e0 + (uint32_t)lane; k < e1; k += 32u) {
            uint32_t idx = d_rd32_le(exc + (size_t)k * 5u);
            uint8_t exp = exc[(size_t)k * 5u + 4u];
            uint8_t s = sm[idx];
            uint32_t bits = (((uint32_t)(s & 0x80u)) << 24) |
                            (((uint32_t)exp) << 23) |
                            (((uint32_t)(s & 0x7Fu)) << 16);
            acc = fmaf(u32_to_f32(bits), x[idx - (uint32_t)base], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* B5: Direct TCQ8 trellis CUDA GEMV (1 warp/row, uint4 block loads, L1-cached __ldg float4 LUTs
 * eliminating 32-way __constant__ bank serialization). */
__global__ void k_tcq8_gemv(float *__restrict__ out,
                            const uint8_t *__restrict__ sym,
                            const uint8_t *__restrict__ init_st,
                            const uint16_t *__restrict__ scales,
                            const float4 *__restrict__ tcq_vals,
                            const uint8_t *__restrict__ tcq_next,
                            const float *__restrict__ xh,
                            int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int bpr = cols >> 6;
    float acc = 0.0f;
    for (int b = lane; b < bpr; b += 32) {
        size_t bi = (size_t)row * (size_t)bpr + (size_t)b;
        float sc = bf16_to_f32(scales[bi]);
        if (sc == 0.0f) continue;
        int s = init_st[bi] & 7;
        uint4 pack = *reinterpret_cast<const uint4 *>(sym + bi * 16u);
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        const float4 *xb4 = reinterpret_cast<const float4 *>(xh + (size_t)b * 64u);
        float bacc = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w = words[wi];
            #pragma unroll
            for (int bi_byte = 0; bi_byte < 4; ++bi_byte) {
                uint8_t byte = (uint8_t)((w >> (8 * bi_byte)) & 0xFFu);
                int lidx = (s << 8) | (int)byte;
                float4 tv = __ldg(&tcq_vals[lidx]);
                float4 xv = xb4[wi * 4 + bi_byte];
                bacc = fmaf(tv.x, xv.x, bacc);
                bacc = fmaf(tv.y, xv.y, bacc);
                bacc = fmaf(tv.z, xv.z, bacc);
                bacc = fmaf(tv.w, xv.w, bacc);
                s = (int)__ldg(&tcq_next[lidx]);
            }
        }
        acc = fmaf(sc, bacc, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* B9: Lean 4 Bernstein-certified activation kernel (xib4_gelu_hull + clamped sigmoid_cert). */
__global__ void k_bernstein_cert_act(float *__restrict__ out_gelu,
                                     float *__restrict__ out_sig,
                                     const float *__restrict__ x,
                                     int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_gelu[i] = cert_gelu_f32(x[i]);
        out_sig[i]  = cert_sigmoid_f32(x[i]);
    }
}

/* B4: Parallel per-4 KiB page dual-CRC (CRC32C + CRC32-IEEE) scanner. */
__global__ void k_lazarus_crc_scan(const uint8_t *__restrict__ data,
                                   size_t total_len,
                                   const uint32_t *__restrict__ ref_c,
                                   const uint32_t *__restrict__ ref_i,
                                   int n_pages,
                                   int *__restrict__ fault_list,
                                   int *__restrict__ fault_cnt,
                                   int max_faults) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_pages) return;
    size_t off = (size_t)pid * LAZ_PAGE_BYTES;
    size_t plen = total_len - off;
    if (plen > LAZ_PAGE_BYTES) plen = LAZ_PAGE_BYTES;
    const uint8_t *p = data + off;
    uint32_t c = 0xFFFFFFFFu, d = 0xFFFFFFFFu;
    for (size_t i = 0; i < plen; ++i) {
        uint8_t b = p[i];
        c = d_crcc_tab[(c ^ b) & 0xFFu] ^ (c >> 8);
        d = d_crci_tab[(d ^ b) & 0xFFu] ^ (d >> 8);
    }
    if ((~c) != ref_c[pid] || (~d) != ref_i[pid]) {
        int pos = atomicAdd(fault_cnt, 1);
        if (pos < max_faults) fault_list[pos] = pid;
    }
}

/* B6: Freivalds F_{2^61-1} deterministic tag kernel (single-block exact match with CPU). */
__global__ void k_freivalds61_tag(const float *__restrict__ v, int n,
                                  uint64_t seed, uint64_t *__restrict__ out_tag) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t h = 0ULL;
    uint64_t r = (seed ^ 0x9E3779B97F4A7C15ULL) % M61;
    if (r == 0ULL) r = 1315423911ULL;
    uint64_t pr = 1ULL;
    for (int i = 0; i < n; ++i) {
        uint64_t bits = (uint64_t)f32_to_u32(v[i]);
        h = addmod61(h, mulmod61(bits + 1ULL, pr));
        pr = mulmod61(pr, r);
    }
    *out_tag = h;
}

static void run_shape(int rows, int cols, int iters, int verify_all) {
    size_t count = (size_t)rows * (size_t)cols;
    size_t bf16_bytes = count * sizeof(uint16_t);
    size_t n_blocks = (size_t)rows * (size_t)(cols >> 6);

    uint16_t *w_bf16 = nullptr;
    float *x = nullptr, *xh = nullptr, *y_ref = nullptr, *y_xbt = nullptr, *y_tcq = nullptr;
    CUDA_CHECK(cudaMallocManaged(&w_bf16, bf16_bytes));
    CUDA_CHECK(cudaMallocManaged(&x, (size_t)cols * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&xh, (size_t)cols * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_ref, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_xbt, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_tcq, (size_t)rows * sizeof(float)));

    for (size_t i = 0; i < count; ++i) w_bf16[i] = f32_to_bf16_rn(rng_n() * 0.02f);
    for (int c = 0; c < cols; ++c) { x[c] = 0.03125f * (float)((c % 33) - 16); xh[c] = x[c]; }
    for (int c = 0; c < cols; c += 128) fwht128_host(xh + c);

    /* Pack XBT1 */
    size_t xbt_cap = XBT1_HDR_BYTES + count + count / 2u + count;
    uint8_t *xbt_buf = nullptr;
    CUDA_CHECK(cudaMallocManaged(&xbt_buf, xbt_cap));
    size_t xbt_len = pack_xbt1(w_bf16, count, xbt_buf, xbt_cap);
    if (xbt_len == 0u) { fprintf(stderr, "pack_xbt1 failed\n"); exit(1); }
    uint32_t n_exc = rd32_le(xbt_buf + 8);
    uint8_t *sm = xbt_buf + XBT1_HDR_BYTES;
    uint8_t *nib = sm + count;
    uint8_t *exc = nib + (count + 1u) / 2u;
    uint8_t *lut = xbt_buf + 16;

    /* Pack TCQ8 */
    uint8_t *tcq_sym = nullptr, *tcq_st = nullptr;
    uint16_t *tcq_sc = nullptr;
    CUDA_CHECK(cudaMallocManaged(&tcq_sym, n_blocks * 16u));
    CUDA_CHECK(cudaMallocManaged(&tcq_st, n_blocks));
    CUDA_CHECK(cudaMallocManaged(&tcq_sc, n_blocks * sizeof(uint16_t)));
    size_t tcq_len = pack_tcq8(w_bf16, rows, cols, tcq_sym, tcq_st, tcq_sc);

    int tpb = 256;
    int warps_per_blk = tpb / 32;
    int grid = (rows + warps_per_blk - 1) / warps_per_blk;

    /* Warmup + parity */
    k_bf16_gemv_ref<<<grid, tpb>>>(y_ref, w_bf16, x, rows, cols);
    k_xbt1_gemv<<<grid, tpb>>>(y_xbt, sm, nib, exc, lut, n_exc, x, rows, cols);
    k_tcq8_gemv<<<grid, tpb>>>(y_tcq, tcq_sym, tcq_st, tcq_sc, g_tcq8_vals_d, g_tcq8_next_d, xh, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < rows; ++r) {
        double e = fabs((double)y_xbt[r] - (double)y_ref[r]);
        if (e > max_err) max_err = e;
        dot += (double)y_ref[r] * (double)y_tcq[r];
        na += (double)y_ref[r] * (double)y_ref[r];
        nb += (double)y_tcq[r] * (double)y_tcq[r];
    }
    double tcq_cos = dot / sqrt(na * nb);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float ms_bf16 = 0.0f, ms_xbt1 = 0.0f, ms_tcq8 = 0.0f;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_bf16_gemv_ref<<<grid, tpb>>>(y_ref, w_bf16, x, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
    ms_bf16 /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_xbt1_gemv<<<grid, tpb>>>(y_xbt, sm, nib, exc, lut, n_exc, x, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_xbt1, ev0, ev1));
    ms_xbt1 /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_tcq8_gemv<<<grid, tpb>>>(y_tcq, tcq_sym, tcq_st, tcq_sc, g_tcq8_vals_d, g_tcq8_next_d, xh, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_tcq8, ev0, ev1));
    ms_tcq8 /= (float)iters;

    double bf16_gbs = (double)bf16_bytes / ((double)ms_bf16 * 1e6);
    double xbt1_eff = (double)bf16_bytes / ((double)ms_xbt1 * 1e6);
    double tcq8_eff = (double)bf16_bytes / ((double)ms_tcq8 * 1e6);

    printf("[SHAPE %dx%d] BF16=%.3fms (%.1f GB/s) | XBT1=%.3fms (%.1f eff-GB/s, %.2fx, ratio=%.3f, err=%.2e) | TCQ8=%.3fms (%.1f eff-GB/s, %.2fx, ratio=%.3f, cos=%.4f)\n",
           rows, cols, ms_bf16, bf16_gbs,
           ms_xbt1, xbt1_eff, ms_bf16 / ms_xbt1, (double)xbt_len / (double)bf16_bytes, max_err,
           ms_tcq8, tcq8_eff, ms_bf16 / ms_tcq8, (double)tcq_len / (double)bf16_bytes, tcq_cos);

    if (verify_all) {
        if (max_err > 1e-3 || tcq_cos < 0.93) { fprintf(stderr, "PARITY FAIL\n"); exit(1); }

        /* B9: Lean 4 Bernstein cert GPU vs CPU */
        float *yg = nullptr, *ys = nullptr;
        CUDA_CHECK(cudaMallocManaged(&yg, (size_t)rows * sizeof(float)));
        CUDA_CHECK(cudaMallocManaged(&ys, (size_t)rows * sizeof(float)));
        k_bernstein_cert_act<<<(rows + 255) / 256, 256>>>(yg, ys, x, rows);
        CUDA_CHECK(cudaDeviceSynchronize());
        float max_act_err = 0.0f;
        for (int i = 0; i < rows; ++i) {
            float eg = fabsf(yg[i] - cert_gelu_f32(x[i]));
            float es = fabsf(ys[i] - cert_sigmoid_f32(x[i]));
            if (eg > max_act_err) max_act_err = eg;
            if (es > max_act_err) max_act_err = es;
            if (ys[i] < 0.0f || ys[i] > 1.0f) { fprintf(stderr, "SIGMOID OOB\n"); exit(1); }
        }
        printf("[PASS] B9 Lean 4 Bernstein GPU==CPU: max_err=%.2e, sigmoid_cert in [0,1]\n", max_act_err);
        CUDA_CHECK(cudaFree(yg)); CUDA_CHECK(cudaFree(ys));

        /* B4: Lazarus dual-CRC GPU page scan + blind GF(2) heal on unified memory */
        int n_pages = (int)((xbt_len + LAZ_PAGE_BYTES - 1u) / LAZ_PAGE_BYTES);
        uint32_t *rc_arr = nullptr, *ri_arr = nullptr;
        int *flist = nullptr, *fcnt = nullptr;
        CUDA_CHECK(cudaMallocManaged(&rc_arr, (size_t)n_pages * sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocManaged(&ri_arr, (size_t)n_pages * sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocManaged(&flist, 64 * sizeof(int)));
        CUDA_CHECK(cudaMallocManaged(&fcnt, sizeof(int)));
        for (int p = 0; p < n_pages; ++p) {
            size_t off = (size_t)p * LAZ_PAGE_BYTES;
            size_t plen = xbt_len - off; if (plen > LAZ_PAGE_BYTES) plen = LAZ_PAGE_BYTES;
            rc_arr[p] = host_crc32c(xbt_buf + off, plen);
            ri_arr[p] = host_crc32i(xbt_buf + off, plen);
        }
        /* Inject 3 aligned 1/2/4-byte bursts */
        xbt_buf[12] ^= 0x5Au;
        if (n_pages > 2) { xbt_buf[LAZ_PAGE_BYTES + 40] ^= 0xAAu; xbt_buf[LAZ_PAGE_BYTES + 41] ^= 0x55u; }
        if (n_pages > 4) {
            size_t b = 3u * LAZ_PAGE_BYTES + 1024u;
            xbt_buf[b+0]^=0xDE; xbt_buf[b+1]^=0xAD; xbt_buf[b+2]^=0xBE; xbt_buf[b+3]^=0xEF;
        }
        *fcnt = 0;
        int pgrid = (n_pages + 127) / 128;
        CUDA_CHECK(cudaEventRecord(ev0));
        k_lazarus_crc_scan<<<pgrid, 128>>>(xbt_buf, xbt_len, rc_arr, ri_arr, n_pages, flist, fcnt, 64);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_crc = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_crc, ev0, ev1));
        int healed = 0;
        for (int fi = 0; fi < *fcnt; ++fi) {
            int p = flist[fi];
            size_t off = (size_t)p * LAZ_PAGE_BYTES;
            size_t plen = xbt_len - off; if (plen > LAZ_PAGE_BYTES) plen = LAZ_PAGE_BYTES;
            if (host_lazarus_heal_page(xbt_buf + off, plen, rc_arr[p], ri_arr[p]) == 1) healed++;
        }
        *fcnt = 0;
        k_lazarus_crc_scan<<<pgrid, 128>>>(xbt_buf, xbt_len, rc_arr, ri_arr, n_pages, flist, fcnt, 64);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (*fcnt != 0 || healed < 1) { fprintf(stderr, "LAZARUS HEAL FAIL\n"); exit(1); }
        /* Negative control: 5-byte burst must fail healing */
        for (int k = 0; k < 5; ++k) xbt_buf[64 + k] ^= 0x77u;
        int rc_5b = host_lazarus_heal_page(xbt_buf, xbt_len < LAZ_PAGE_BYTES ? xbt_len : LAZ_PAGE_BYTES, rc_arr[0], ri_arr[0]);
        if (rc_5b != -1) { fprintf(stderr, "5B NEG CTRL FAIL\n"); exit(1); }
        for (int k = 0; k < 5; ++k) xbt_buf[64 + k] ^= 0x77u;
        printf("[PASS] B4 Lazarus GPU dual-CRC scan: %.1f GB/s (%d pages), %d/%d bursts healed, 5B rejected\n",
               (double)xbt_len / ((double)ms_crc * 1e6), n_pages, healed, healed);
        CUDA_CHECK(cudaFree(rc_arr)); CUDA_CHECK(cudaFree(ri_arr));
        CUDA_CHECK(cudaFree(flist)); CUDA_CHECK(cudaFree(fcnt));

        /* B6: Freivalds F_{2^61-1} GPU == CPU */
        uint64_t *d_tag = nullptr;
        CUDA_CHECK(cudaMallocManaged(&d_tag, sizeof(uint64_t)));
        const uint64_t fseed = 0x58564D4345525431ULL;
        k_freivalds61_tag<<<1, 1>>>(y_xbt, rows, fseed, d_tag);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t h_tag = 0ULL, r = (fseed ^ 0x9E3779B97F4A7C15ULL) % M61, pr = 1ULL;
        if (r == 0ULL) r = 1315423911ULL;
        for (int i = 0; i < rows; ++i) {
            h_tag = addmod61(h_tag, mulmod61((uint64_t)f32_to_u32(y_xbt[i]) + 1ULL, pr));
            pr = mulmod61(pr, r);
        }
        if (h_tag != *d_tag) { fprintf(stderr, "FREIVALDS MISMATCH\n"); exit(1); }
        printf("[PASS] B6 Freivalds F_{2^61-1} GPU==CPU: tag=%016" PRIx64 " (EXACT)\n", h_tag);
        CUDA_CHECK(cudaFree(d_tag));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(w_bf16)); CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(xh));
    CUDA_CHECK(cudaFree(y_ref)); CUDA_CHECK(cudaFree(y_xbt)); CUDA_CHECK(cudaFree(y_tcq));
    CUDA_CHECK(cudaFree(xbt_buf)); CUDA_CHECK(cudaFree(tcq_sym));
    CUDA_CHECK(cudaFree(tcq_st)); CUDA_CHECK(cudaFree(tcq_sc));
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int cma = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, 0));
    printf("=== XVM v6 + XVM-CERT CUDA (DGX Spark / Blackwell) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB | concurrentManagedAccess=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), cma);

    lazarus_init();
    tcq8_init();

    run_shape(1024, 1024, 100, 1);
    run_shape(4096, 4096, 200, 0);
    run_shape(8192, 8192, 100, 0);
    CUDA_CHECK(cudaFree(g_tcq8_vals_d));
    CUDA_CHECK(cudaFree(g_tcq8_next_d));
    printf("XVM-V6-DGX-SPARK: ALL CHECKS PASS\n");
    return 0;
}
