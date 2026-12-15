/* Minimal MIT XL runtime subset for self-contained xlc C99 output (no external repo dependency). */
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

#endif /* XL_RUNTIME_H */
