/* Minimal MIT XL + SPEAR runtime subset for self-contained xlc C99 output (no external repo dependency). */
#ifndef XL_RUNTIME_H
#define XL_RUNTIME_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef XL_EXPORT
#if defined(_WIN32)
#define XL_EXPORT
#else
#define XL_EXPORT __attribute__((visibility("default")))
#endif
#endif

static inline uint32_t xl_bits_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static inline float xl_from_bits_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline float xl_clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Vectorizable fast exp/log/erf (0 libm calls inside hot SIMD loops). */
static inline float xl_exp_fast(float x) {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    float n = floorf(x * 1.4426950408889634f + 0.5f);
    float r = x - n * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f +
              r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));
    union { uint32_t u; float f; } v;
    int k = (int)n;
    k = k < -126 ? -126 : (k > 127 ? 127 : k);
    v.u = (uint32_t)(k + 127) << 23;
    return p * v.f;
}

static inline float xl_log_fast(float x) {
    x = x < 1e-30f ? 1e-30f : x;
    uint32_t ux = xl_bits_f32(x);
    int32_t e = (int32_t)(ux >> 23) - 127;
    float m = xl_from_bits_f32((ux & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356237f) { m *= 0.5f; e += 1; }
    float f = (m - 1.0f) / (m + 1.0f);
    float f2 = f * f;
    float poly = 2.0f * f * (1.0f + f2 * (0.33333334f + f2 * (0.20000000f +
                 f2 * (0.14285715f + f2 * 0.11111111f))));
    return poly + (float)e * 0.6931471805599453f;
}

static inline float xl_erf_fast(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t -
                0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - p * xl_exp_fast(-ax * ax));
}

static inline float xl_tanh_fast(float x) {
    x = x < -15.0f ? -15.0f : (x > 15.0f ? 15.0f : x);
    float e = xl_exp_fast(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}
static inline float xl_sigmoid_fast(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }
static inline float xl_sigmoid_f(float x) { return xl_sigmoid_fast(x); }
static inline float xl_silu_fast(float x) { return x * xl_sigmoid_fast(x); }
static inline float xl_gelu_fast(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + xl_tanh_fast(u));
}
static inline float xl_softplus(float x) {
    float ax = fabsf(x);
    return fmaxf(x, 0.0f) + xl_log_fast(1.0f + xl_exp_fast(-ax));
}
static inline float xl_mish(float x) { return x * xl_tanh_fast(xl_softplus(x)); }
static inline float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }
static inline float xl_normcdf(float x) { return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f)); }

/* SPEAR algebraic fast-slots (zero transcendentals, spear-kernels@1.11.2 / superspear). */
static inline float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }
static inline float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }
static inline float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + fabsf(x)) + 0.5f; }
static inline float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp_f(x, -0.808092f, 1.0f) - 0.0675871f; }
static inline float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }
static inline float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }
static inline float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + fabsf(x)) + 0.5f; }
static inline float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }

#endif /* XL_RUNTIME_H */
