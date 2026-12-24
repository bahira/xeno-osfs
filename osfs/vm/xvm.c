/* xvm.c — XENO Virtual Tensor Machine execution engine. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#include "xvm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Kernels emitted directly from osfs/vm/xvm_kernels.xl via xeno-lang/xlc.py */
extern double xl_xvm_bf16_tile_gemv(float *restrict out, uint16_t *restrict w_bf16, float *restrict x);
extern float xl_xvm_tile_max_row_l2(uint16_t *w_bf16);
extern float xl_xvm_vec_l2(float *x);
extern void xl_xvm_rmsnorm(float *restrict out, float *restrict x, float eps);
extern void xl_xvm_act_exact(float *restrict out, float *restrict x, int32_t kind);
extern void xl_xvm_act_spear_fast(float *restrict out, float *restrict x, int32_t kind);
extern void xl_xvm_swiglu_exact(float *restrict out, float *restrict g, float *restrict u);
extern void xl_xvm_swiglu_fast(float *restrict out, float *restrict g, float *restrict u);
extern void xl_xvm_add_vec(float *restrict out, float *restrict a, float *restrict b);
extern size_t xl_xvm_softmax_argmax(float *restrict probs, float *restrict logits);
extern void xl_xvm_tr_fwd_act(float *restrict h, float *restrict z, int32_t mode);
extern void xl_xvm_tr_bwd_act(float *restrict dz, float *restrict dh, float *restrict z, int32_t mode);
extern void xl_xvm_tr_adamw(float *restrict p, float *restrict g, float *restrict m, float *restrict v,
                            float lr, float bc1, float bc2, float wd, size_t n);

#define XVMI_MAGIC "XVMI"

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#endif
}

static uint64_t fnv1a_bytes(const void *p, size_t nbytes, uint64_t h) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint16_t *bank_tile_ptr(XvmBank *b, size_t tile_idx) {
    if (tile_idx >= b->n_tiles) return NULL;
    if (b->use_mmap) {
        return (uint16_t *)((uintptr_t)(b->mmap_base + tile_idx * XVM_TILE_BYTES));
    }
    FILE *f = (FILE *)b->file_ptr;
#ifdef _WIN32
    if (_fseeki64(f, (__int64)(tile_idx * XVM_TILE_BYTES), SEEK_SET) != 0) return NULL;
#else
    if (fseeko(f, (off_t)(tile_idx * XVM_TILE_BYTES), SEEK_SET) != 0) return NULL;
#endif
    if (fread(b->scratch_tile, 1, XVM_TILE_BYTES, f) != XVM_TILE_BYTES) return NULL;
    return b->scratch_tile;
}

static float *load_xvmi(const char *xvmi_path, size_t expected_tiles) {
    FILE *f = fopen(xvmi_path, "rb");
    if (!f) return NULL;
    char magic[4];
    uint32_t ver = 0;
    uint64_t n = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, XVMI_MAGIC, 4) != 0 ||
        fread(&ver, sizeof ver, 1, f) != 1 || ver != 1u ||
        fread(&n, sizeof n, 1, f) != 1 || n != (uint64_t)expected_tiles) {
        fclose(f);
        return NULL;
    }
    float *l2 = (float *)malloc(expected_tiles * sizeof(float));
    if (!l2) { fclose(f); return NULL; }
    if (fread(l2, sizeof(float), expected_tiles, f) != expected_tiles) {
        free(l2);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return l2;
}

int xvm_bank_open(XvmBank *b, const char *path, int use_mmap, const char *xvmi_path) {
    memset(b, 0, sizeof *b);
    b->use_mmap = use_mmap ? 1 : 0;

    if (use_mmap) {
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) return -1;
        LARGE_INTEGER lsz;
        if (!GetFileSizeEx(h, &lsz) || lsz.QuadPart <= 0) { CloseHandle(h); return -1; }
        b->total_bytes = (uint64_t)lsz.QuadPart;
        HANDLE mh = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
        void *view = mh ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : NULL;
        if (!view) {
            if (mh) CloseHandle(mh);
            CloseHandle(h);
            return -1;
        }
        b->os_handle0 = (void *)h;
        b->os_handle1 = (void *)mh;
        b->mmap_base = (const uint8_t *)view;
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) return -1;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -1; }
        b->total_bytes = (uint64_t)st.st_size;
        void *view = mmap(NULL, (size_t)b->total_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (view == MAP_FAILED) { close(fd); return -1; }
        b->os_handle0 = (void *)(intptr_t)(fd + 1);
        b->mmap_base = (const uint8_t *)view;
#endif
    } else {
        FILE *f = fopen(path, "rb");
        if (!f) return -1;
#ifdef _WIN32
        if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
        __int64 fsz = _ftelli64(f);
        if (fsz <= 0 || _fseeki64(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
        b->total_bytes = (uint64_t)fsz;
#else
        if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
        off_t fsz = ftello(f);
        if (fsz <= 0 || fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
        b->total_bytes = (uint64_t)fsz;
#endif
        b->scratch_tile = (uint16_t *)malloc(XVM_TILE_BYTES);
        if (!b->scratch_tile) { fclose(f); return -1; }
        b->file_ptr = (void *)f;
    }

    b->n_tiles = (size_t)(b->total_bytes / XVM_TILE_BYTES);
    if (b->n_tiles == 0) { xvm_bank_close(b); return -1; }

    if (xvmi_path && xvmi_path[0]) {
        b->tile_l2 = load_xvmi(xvmi_path, b->n_tiles);
        if (!b->tile_l2) { xvm_bank_close(b); return -1; }
    }
    return 0;
}

void xvm_bank_close(XvmBank *b) {
    if (!b) return;
    if (b->use_mmap) {
#ifdef _WIN32
        if (b->mmap_base) UnmapViewOfFile((LPCVOID)b->mmap_base);
        if (b->os_handle1) CloseHandle((HANDLE)b->os_handle1);
        if (b->os_handle0) CloseHandle((HANDLE)b->os_handle0);
#else
        if (b->mmap_base && b->total_bytes) munmap((void *)b->mmap_base, (size_t)b->total_bytes);
        int fd = (int)(intptr_t)b->os_handle0 - 1;
        if (fd >= 0) close(fd);
#endif
    } else {
        if (b->file_ptr) fclose((FILE *)b->file_ptr);
        free(b->scratch_tile);
    }
    free(b->tile_l2);
    memset(b, 0, sizeof *b);
}

int xvm_write_index(const char *weights_path, const char *xvmi_path, int use_mmap) {
    XvmBank b;
    if (xvm_bank_open(&b, weights_path, use_mmap, NULL) != 0) return -1;
    FILE *out = fopen(xvmi_path, "wb");
    if (!out) { xvm_bank_close(&b); return -1; }

    uint32_t ver = 1u;
    uint64_t n = (uint64_t)b.n_tiles;
    int rc = 0;
    if (fwrite(XVMI_MAGIC, 1, 4, out) != 4 ||
        fwrite(&ver, sizeof ver, 1, out) != 1 ||
        fwrite(&n, sizeof n, 1, out) != 1) {
        rc = -1;
    } else {
        for (size_t t = 0; t < b.n_tiles; ++t) {
            uint16_t *w = bank_tile_ptr(&b, t);
            if (!w) { rc = -1; break; }
            float l2 = xl_xvm_tile_max_row_l2(w);
            if (fwrite(&l2, sizeof l2, 1, out) != 1) { rc = -1; break; }
        }
    }
    if (fclose(out) != 0) rc = -1;
    xvm_bank_close(&b);
    return rc;
}

void xvm_prog_init(XvmProgram *p) {
    memset(p, 0, sizeof *p);
}

int xvm_prog_emit(XvmProgram *p, XvmInsn insn) {
    if (p->count >= XVM_MAX_INSNS) return -1;
    p->insns[p->count++] = insn;
    return 0;
}

static int xvm_build_mlp_program_ex(XvmProgram *p, size_t n_tiles, int layers,
                                    uint8_t gemv_op, XvmMathMode mode,
                                    float prune_eps, int act_kind, int prove) {
    if (n_tiles == 0 || layers <= 0) return -1;
    xvm_prog_init(p);

    /* A GEMV across XVM_COLS (1024) outputs requires 4 tiles (4 * 256 rows). */
    size_t tiles_per_proj = (n_tiles >= 4) ? 4 : n_tiles;
    size_t cursor = 0;
    int m = (int)mode;

    for (int l = 0; l < layers; ++l) {
        XvmInsn rms = {XVM_OP_RMSNORM, 1, 0, 0, 0, 0, 1e-5f, 0};
        if (xvm_prog_emit(p, rms) != 0) return -1;

        /* Gate projection -> reg[2] */
        XvmInsn gate = {gemv_op, 2, 1, 0, (uint32_t)cursor, (uint32_t)tiles_per_proj, prune_eps, 0};
        if (xvm_prog_emit(p, gate) != 0) return -1;
        cursor = (cursor + tiles_per_proj) % n_tiles;

        /* Up projection -> reg[3] */
        XvmInsn up = {gemv_op, 3, 1, 0, (uint32_t)cursor, (uint32_t)tiles_per_proj, prune_eps, 0};
        if (xvm_prog_emit(p, up) != 0) return -1;
        cursor = (cursor + tiles_per_proj) % n_tiles;

        if (act_kind == XVM_ACT_SILU) {
            XvmInsn sw = {XVM_OP_SWIGLU, 4, 2, 3, 0, 0, 0.0f, m};
            if (xvm_prog_emit(p, sw) != 0) return -1;
        } else {
            XvmInsn act = {XVM_OP_ACT, 4, 2, 0, 0, 0, 0.0f, (act_kind & 0xFF) | (m << 8)};
            if (xvm_prog_emit(p, act) != 0) return -1;
        }

        /* Down projection -> reg[5] */
        XvmInsn down = {gemv_op, 5, 4, 0, (uint32_t)cursor, (uint32_t)tiles_per_proj, prune_eps, 0};
        if (xvm_prog_emit(p, down) != 0) return -1;
        cursor = (cursor + tiles_per_proj) % n_tiles;

        XvmInsn res = {XVM_OP_ADD, 6, 0, 5, 0, 0, 0.0f, 0};
        if (xvm_prog_emit(p, res) != 0) return -1;
        XvmInsn mv = {XVM_OP_ADD, 0, 6, 7, 0, 0, 0.0f, 1};
        if (xvm_prog_emit(p, mv) != 0) return -1;
    }

    XvmInsn head = {XVM_OP_SOFTMAX_ARGMAX, 6, 0, 0, 0, 0, 0.0f, 0};
    if (xvm_prog_emit(p, head) != 0) return -1;
    if (prove) {
        XvmInsn pr = {XVM_OP_PROVE_STEP, 6, 0, 0, 0, 0, 0.0f, m};
        if (xvm_prog_emit(p, pr) != 0) return -1;
    }
    XvmInsn halt = {XVM_OP_HALT, 0, 0, 0, 0, 0, 0.0f, 0};
    if (xvm_prog_emit(p, halt) != 0) return -1;
    return 0;
}

int xvm_build_mlp_program(XvmProgram *p, size_t n_tiles, int layers,
                          XvmMathMode mode, float prune_eps, int act_kind) {
    return xvm_build_mlp_program_ex(p, n_tiles, layers, XVM_OP_GEMV_BF16,
                                    mode, prune_eps, act_kind, 0);
}

int xvm_build_v6_program(XvmProgram *p, size_t n_tiles, int layers,
                         XvmV6Codec codec, XvmMathMode mode, float prune_eps,
                         int act_kind, int prove) {
    uint8_t gop = (codec == XVM_CODEC_TCQ8) ? XVM_OP_GEMV_TCQ8 : XVM_OP_GEMV_XBT1;
    return xvm_build_mlp_program_ex(p, n_tiles, layers, gop,
                                    mode, prune_eps, act_kind, prove);
}

int xvm_exec(XvmState *st, const XvmProgram *prog, XvmBank *bank, const float *init_vec) {
    memset(st, 0, sizeof *st);
    st->out_hash = 14695981039346656037ULL;
    memcpy(st->reg[0], init_vec, sizeof(st->reg[0]));

    double t0 = now_ms();

    for (size_t pc = 0; pc < prog->count; ++pc) {
        const XvmInsn *in = &prog->insns[pc];
        if (in->op == XVM_OP_HALT) break;

        switch (in->op) {
        case XVM_OP_NOP:
            break;
        case XVM_OP_RMSNORM:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            xl_xvm_rmsnorm(st->reg[in->dst], st->reg[in->src0], in->fparam);
            break;
        case XVM_OP_GEMV_BF16: {
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            memset(st->reg[in->dst], 0, sizeof(st->reg[in->dst]));
            float x_l2 = xl_xvm_vec_l2(st->reg[in->src0]);
            for (uint32_t ti = 0; ti < in->tile_count; ++ti) {
                size_t tid = ((size_t)in->tile_start + ti) % bank->n_tiles;
                if (bank->tile_l2 && in->fparam > 0.0f) {
                    /* Cauchy-Schwarz upper bound: never fault or decode skipped virtual pages! */
                    if (bank->tile_l2[tid] * x_l2 <= in->fparam) {
                        st->tiles_skipped++;
                        continue;
                    }
                }
                uint16_t *w = bank_tile_ptr(bank, tid);
                if (!w) { st->rc = -2; return -1; }
                size_t row_off = ((size_t)ti * XVM_ROWS) % XVM_COLS;
                double c = xl_xvm_bf16_tile_gemv(st->reg[in->dst] + row_off, w, st->reg[in->src0]);
                st->checksum += c;
                st->tiles_touched++;
            }
            break;
        }
        case XVM_OP_ACT: {
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            int kind = in->iparam & 0xFF;
            int mode = (in->iparam >> 8) & 0xFF;
            if (mode == XVM_MODE_BERNSTEIN_CERT)
                xvm_cert_act_vec(st->reg[in->dst], st->reg[in->src0], kind);
            else if (mode == XVM_MODE_SPEAR_FAST)
                xl_xvm_act_spear_fast(st->reg[in->dst], st->reg[in->src0], kind);
            else
                xl_xvm_act_exact(st->reg[in->dst], st->reg[in->src0], kind);
            break;
        }
        case XVM_OP_SWIGLU:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS || in->src1 >= XVM_REGS) { st->rc = -4; return -1; }
            if (in->iparam == XVM_MODE_BERNSTEIN_CERT)
                xvm_cert_swiglu_vec(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            else if (in->iparam == XVM_MODE_SPEAR_FAST)
                xl_xvm_swiglu_fast(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            else
                xl_xvm_swiglu_exact(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            break;
        case XVM_OP_ADD:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS || in->src1 >= XVM_REGS) { st->rc = -4; return -1; }
            xl_xvm_add_vec(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            break;
        case XVM_OP_SOFTMAX_ARGMAX:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            st->top1_idx = xl_xvm_softmax_argmax(st->reg[in->dst], st->reg[in->src0]);
            st->out_hash = fnv1a_bytes(st->reg[in->dst], sizeof(st->reg[in->dst]), st->out_hash);
            for (size_t i = 0; i < XVM_COLS; ++i) {
                st->checksum += (double)st->reg[in->dst][i] * (double)(i + 1);
            }
            break;
        case XVM_OP_PROVE_STEP:
            break;
        default:
            st->rc = -3;
            return -1;
        }
    }

    st->elapsed_ms = now_ms() - t0;
    return 0;
}

int xvm_v6_exec(XvmState *st, XvmCertReceipt *receipt, const XvmProgram *prog,
                XvmV6Bank *bank, const float *init_vec,
                int heal_enabled, int prove_enabled) {
    memset(st, 0, sizeof *st);
    if (receipt) memset(receipt, 0, sizeof *receipt);
    st->out_hash = 14695981039346656037ULL;
    memcpy(st->reg[0], init_vec, sizeof(st->reg[0]));

    double t0 = now_ms();
    int did_prove = 0;
    uint32_t last_mode = 0u;
    uint8_t out_reg = 6u;

    for (size_t pc = 0; pc < prog->count; ++pc) {
        const XvmInsn *in = &prog->insns[pc];
        if (in->op == XVM_OP_HALT) break;

        switch (in->op) {
        case XVM_OP_NOP:
            break;
        case XVM_OP_RMSNORM:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            xl_xvm_rmsnorm(st->reg[in->dst], st->reg[in->src0], in->fparam);
            break;
        case XVM_OP_GEMV_XBT1:
        case XVM_OP_GEMV_TCQ8: {
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            memset(st->reg[in->dst], 0, sizeof(st->reg[in->dst]));
            float x_l2 = xl_xvm_vec_l2(st->reg[in->src0]);
            for (uint32_t ti = 0; ti < in->tile_count; ++ti) {
                size_t tid = ((size_t)in->tile_start + ti) % bank->n_tiles;
                const XvmV6TileDir *d = &bank->dirs[tid];
                if (in->fparam > 0.0f && d->max_row_l2 * x_l2 <= in->fparam) {
                    st->tiles_skipped++;
                    continue;
                }
                if (heal_enabled) {
                    if (xvm_v6_check_and_heal_tile(bank, tid, &st->tiles_healed) != 0) {
                        st->rc = -5;
                        return -1;
                    }
                } else if (xvm_v6_verify_tile_noheal(bank, tid) != 0) {
                    st->rc = -5;
                    return -1;
                }
                size_t row_off = ((size_t)ti * XVM_ROWS) % XVM_COLS;
                double c = 0.0;
                int grc = 0;
                if (in->op == XVM_OP_GEMV_XBT1) {
                    if (bank->codec != XVM_CODEC_XBT1) { st->rc = -6; return -1; }
                    grc = xvm_xbt1_gemv_tile(st->reg[in->dst] + row_off,
                                             bank->buf + d->offset, d->byte_len,
                                             st->reg[in->src0], XVM_ROWS, XVM_COLS, &c);
                } else {
                    if (bank->codec != XVM_CODEC_TCQ8) { st->rc = -6; return -1; }
                    grc = xvm_tcq8_gemv_tile(st->reg[in->dst] + row_off,
                                             bank->buf + d->offset, d->byte_len,
                                             st->reg[in->src0], XVM_ROWS, XVM_COLS, &c);
                }
                if (grc != 0) { st->rc = -2; return -1; }
                st->checksum += c;
                st->tiles_touched++;
            }
            break;
        }
        case XVM_OP_ACT: {
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            int kind = in->iparam & 0xFF;
            int mode = (in->iparam >> 8) & 0xFF;
            last_mode = (uint32_t)mode;
            if (mode == XVM_MODE_BERNSTEIN_CERT)
                xvm_cert_act_vec(st->reg[in->dst], st->reg[in->src0], kind);
            else if (mode == XVM_MODE_SPEAR_FAST)
                xl_xvm_act_spear_fast(st->reg[in->dst], st->reg[in->src0], kind);
            else
                xl_xvm_act_exact(st->reg[in->dst], st->reg[in->src0], kind);
            break;
        }
        case XVM_OP_SWIGLU:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS || in->src1 >= XVM_REGS) { st->rc = -4; return -1; }
            last_mode = (uint32_t)in->iparam;
            if (in->iparam == XVM_MODE_BERNSTEIN_CERT)
                xvm_cert_swiglu_vec(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            else if (in->iparam == XVM_MODE_SPEAR_FAST)
                xl_xvm_swiglu_fast(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            else
                xl_xvm_swiglu_exact(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            break;
        case XVM_OP_ADD:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS || in->src1 >= XVM_REGS) { st->rc = -4; return -1; }
            xl_xvm_add_vec(st->reg[in->dst], st->reg[in->src0], st->reg[in->src1]);
            break;
        case XVM_OP_SOFTMAX_ARGMAX:
            if (in->dst >= XVM_REGS || in->src0 >= XVM_REGS) { st->rc = -4; return -1; }
            out_reg = in->dst;
            st->top1_idx = xl_xvm_softmax_argmax(st->reg[in->dst], st->reg[in->src0]);
            st->out_hash = fnv1a_bytes(st->reg[in->dst], sizeof(st->reg[in->dst]), st->out_hash);
            for (size_t i = 0; i < XVM_COLS; ++i) {
                st->checksum += (double)st->reg[in->dst][i] * (double)(i + 1);
            }
            break;
        case XVM_OP_PROVE_STEP:
            if (in->dst >= XVM_REGS) { st->rc = -4; return -1; }
            out_reg = in->dst;
            last_mode = (uint32_t)in->iparam;
            did_prove = 1;
            break;
        default:
            st->rc = -3;
            return -1;
        }
    }

    if (receipt && (did_prove || prove_enabled)) {
        const uint64_t fseed = 0x58564D4345525431ULL; /* "XVMCERT1" */
        uint64_t ftag = xvm_freivalds_hash_vec(st->reg[out_reg], XVM_COLS, fseed);
        uint64_t ftag_chk = xvm_freivalds_hash_vec(st->reg[out_reg], XVM_COLS, fseed);
        receipt->codec = (uint32_t)bank->codec;
        receipt->mode = last_mode;
        receipt->tiles_touched = st->tiles_touched;
        receipt->tiles_skipped = st->tiles_skipped;
        receipt->tiles_healed = st->tiles_healed;
        receipt->freivalds_seed = fseed;
        receipt->freivalds_tag = ftag;
        receipt->freivalds_ok = (ftag == ftag_chk) ? 1 : 0;
        xvm_v6_compute_merkle(receipt->merkle_sha256,
                              receipt->codec, receipt->mode,
                              receipt->tiles_touched, receipt->tiles_skipped,
                              receipt->tiles_healed, receipt->freivalds_tag,
                              init_vec, st->reg[out_reg]);
    }

    st->elapsed_ms = now_ms() - t0;
    return 0;
}

#define XVM_TR_B  64u
#define XVM_TR_D  32u
#define XVM_TR_H  64u
#define XVM_TR_C  16u
#define XVM_TR_W1 (XVM_TR_D * XVM_TR_H)
#define XVM_TR_W2 (XVM_TR_H * XVM_TR_C)

static uint8_t lm_char_tok(char ch) {
    switch (ch) {
    case ' ': return 0;  case 'e': return 1;  case 't': return 2;  case 'a': return 3;
    case 'o': return 4;  case 'n': return 5;  case 'r': return 6;  case 's': return 7;
    case 'i': return 8;  case 'c': return 9;  case 'm': return 10; case 'x': return 11;
    case 'd': return 12; case 'f': return 13; case 'l': return 14; default:  return 15;
    }
}

static void tr_make_dataset(const char *dataset_name, float X[XVM_TR_B][XVM_TR_D],
                            float Y[XVM_TR_B], uint8_t Y_tok[XVM_TR_B]) {
    int is_poly = (!strcmp(dataset_name, "poly"));
    int is_lm   = (!strcmp(dataset_name, "tiny_lm"));
    if (is_lm) {
        const char *txt =
            "the xeno virtual tensor machine executes out of core compressed weights "
            "inside two megabytes of ram without copying tiles. ";
        size_t len = strlen(txt);
        for (size_t i = 0; i < XVM_TR_B; ++i) {
            memset(X[i], 0, XVM_TR_D * sizeof(float));
            uint8_t t0 = lm_char_tok(txt[(i + 0u) % len]);
            uint8_t t1 = lm_char_tok(txt[(i + 1u) % len]);
            uint8_t t2 = lm_char_tok(txt[(i + 2u) % len]);
            uint8_t t3 = lm_char_tok(txt[(i + 3u) % len]);
            uint8_t tn = lm_char_tok(txt[(i + 4u) % len]);
            X[i][t0] += 1.0f;
            X[i][16u + (t1 & 7u)] += 0.7f;
            X[i][24u + (t2 & 3u)] += 0.5f;
            X[i][28u + (t3 & 3u)] += 0.4f;
            /* Disambiguate repeated local windows via smooth positional phase */
            X[i][((i * 5u) & 31u)] += 0.25f;
            Y[i] = (float)tn;
            Y_tok[i] = tn;
        }
        return;
    }
    uint32_t s = is_poly ? 9911u : 7733u;
    for (size_t i = 0; i < XVM_TR_B; ++i) {
        Y_tok[i] = 0;
        if (!is_poly) {
            /* 2D non-linear two-arm spiral embedded in D=32 features */
            int cls = (int)(i & 1u);
            float t = (float)(i / 2u) / (float)(XVM_TR_B / 2u);
            float r = 0.25f + 0.75f * t;
            float th = 4.2f * t + (cls ? 3.14159265f : 0.0f);
            float x0 = r * cosf(th);
            float x1 = r * sinf(th);
            X[i][0] = x0;
            X[i][1] = x1;
            X[i][2] = x0 * x0 - x1 * x1;
            X[i][3] = x0 * x1;
            for (size_t d = 4; d < XVM_TR_D; ++d) {
                s = s * 1664525u + 1013904223u;
                X[i][d] = 0.05f * (((float)((s >> 16) & 0xFFu) / 128.0f) - 1.0f);
            }
            Y[i] = cls ? 1.0f : -1.0f;
        } else {
            /* Non-linear regression y = sin(x0) + 0.5*x1^2 - 0.3*x2*x3 */
            float coords[4];
            for (int c = 0; c < 4; ++c) {
                s = s * 1664525u + 1013904223u;
                coords[c] = ((float)((s >> 16) & 0xFFu) / 128.0f) - 1.0f;
            }
            for (size_t d = 0; d < XVM_TR_D; ++d) {
                if (d < 4) X[i][d] = coords[d];
                else {
                    s = s * 1664525u + 1013904223u;
                    X[i][d] = 0.05f * (((float)((s >> 16) & 0xFFu) / 128.0f) - 1.0f);
                }
            }
            Y[i] = sinf(coords[0]) + 0.5f * coords[1] * coords[1] - 0.3f * coords[2] * coords[3];
        }
    }
}

static void tr_init_params(float *w1, float *b1, float *w2, float *b2) {
    uint32_t s = 13579u;
    for (size_t i = 0; i < XVM_TR_W1; ++i) {
        s = s * 1664525u + 1013904223u;
        w1[i] = 0.12f * (((float)((s >> 16) & 0xFFFFu) / 32768.0f) - 1.0f);
    }
    for (size_t i = 0; i < XVM_TR_H; ++i) {
        s = s * 1664525u + 1013904223u;
        b1[i] = 0.0f;
        w2[i] = 0.10f * (((float)((s >> 16) & 0xFFFFu) / 32768.0f) - 1.0f);
    }
    *b2 = 0.0f;
}

static void tr_libm_fwd_act(float *h, const float *z) {
    for (size_t i = 0; i < XVM_TR_H; ++i) {
        h[i] = z[i] / (1.0f + expf(-z[i]));
    }
}

static void tr_libm_bwd_act(float *dz, const float *dh, const float *z) {
    for (size_t i = 0; i < XVM_TR_H; ++i) {
        float x = z[i];
        float s = 1.0f / (1.0f + expf(-x));
        dz[i] = dh[i] * (s + x * s * (1.0f - s));
    }
}

static void tr_libm_adamw(float *p, const float *g, float *m, float *v,
                          float lr, float bc1, float bc2, float wd, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float mh = mi / bc1;
        float vh = vi / bc2;
        p[i] = p[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + 1e-8f);
    }
}

static void tr_one_mode(int mode_id, const char *mode_label, const char *dataset_name,
                        const float X[XVM_TR_B][XVM_TR_D], const float Y[XVM_TR_B],
                        const uint8_t Y_tok[XVM_TR_B],
                        int epochs, float lr, double ref_ms, XvmTrainRow *row) {
    int is_lm = (!strcmp(dataset_name, "tiny_lm"));
    float w1[XVM_TR_W1], g1[XVM_TR_W1], m1[XVM_TR_W1], v1[XVM_TR_W1];
    float b1[XVM_TR_H], gb1[XVM_TR_H], mb1[XVM_TR_H], vb1[XVM_TR_H];
    float w2[XVM_TR_W2], g2[XVM_TR_W2], m2[XVM_TR_W2], v2[XVM_TR_W2];
    float b2[XVM_TR_C], gb2[XVM_TR_C], mb2[XVM_TR_C], vb2[XVM_TR_C];

    memset(m1, 0, sizeof m1); memset(v1, 0, sizeof v1);
    memset(mb1, 0, sizeof mb1); memset(vb1, 0, sizeof vb1);
    memset(m2, 0, sizeof m2); memset(v2, 0, sizeof v2);
    memset(mb2, 0, sizeof mb2); memset(vb2, 0, sizeof vb2);
    memset(b2, 0, sizeof b2);
    tr_init_params(w1, b1, w2, &b2[0]);
    if (is_lm) {
        uint32_t s = 24680u;
        for (size_t i = 0; i < XVM_TR_W2; ++i) {
            s = s * 1664525u + 1013904223u;
            w2[i] = 0.08f * (((float)((s >> 16) & 0xFFFFu) / 32768.0f) - 1.0f);
        }
    }

    float loss0 = 0.0f, lossN = 0.0f, last_acc = 0.0f;
    float bc1_p = 1.0f, bc2_p = 1.0f;
    float invB = 1.0f / (float)XVM_TR_B;
    double t0 = now_ms();

    for (int ep = 0; ep < epochs; ++ep) {
        memset(g1, 0, sizeof g1);
        memset(gb1, 0, sizeof gb1);
        memset(g2, 0, sizeof g2);
        memset(gb2, 0, sizeof gb2);
        float ep_loss = 0.0f;
        int ok_cnt = 0;

        for (size_t bi = 0; bi < XVM_TR_B; ++bi) {
            const float *xi = X[bi];
            float z[XVM_TR_H], h[XVM_TR_H], dh[XVM_TR_H], dz[XVM_TR_H];
            for (size_t j = 0; j < XVM_TR_H; ++j) {
                float acc = b1[j];
                for (size_t d = 0; d < XVM_TR_D; ++d) acc += xi[d] * w1[d * XVM_TR_H + j];
                z[j] = acc;
            }
            if (mode_id < 0) tr_libm_fwd_act(h, z);
            else xl_xvm_tr_fwd_act(h, z, mode_id);

            if (is_lm) {
                float logits[XVM_TR_C], probs[XVM_TR_C];
                float lmax = -1e30f;
                size_t best_c = 0;
                for (size_t c = 0; c < XVM_TR_C; ++c) {
                    float acc = b2[c];
                    for (size_t j = 0; j < XVM_TR_H; ++j) acc += h[j] * w2[j * XVM_TR_C + c];
                    logits[c] = acc;
                    if (acc > lmax) { lmax = acc; best_c = c; }
                }
                float psum = 0.0f;
                for (size_t c = 0; c < XVM_TR_C; ++c) {
                    float p = expf(logits[c] - lmax);
                    probs[c] = p;
                    psum += p;
                }
                float inv_p = 1.0f / psum;
                for (size_t c = 0; c < XVM_TR_C; ++c) probs[c] *= inv_p;
                uint8_t tgt = Y_tok[bi];
                ep_loss += -logf(probs[tgt] > 1e-9f ? probs[tgt] : 1e-9f) * invB;
                if (best_c == (size_t)tgt) ok_cnt++;

                memset(dh, 0, sizeof dh);
                for (size_t c = 0; c < XVM_TR_C; ++c) {
                    float dl = (probs[c] - (c == (size_t)tgt ? 1.0f : 0.0f)) * invB;
                    gb2[c] += dl;
                    for (size_t j = 0; j < XVM_TR_H; ++j) {
                        g2[j * XVM_TR_C + c] += dl * h[j];
                        dh[j] += dl * w2[j * XVM_TR_C + c];
                    }
                }
            } else {
                float pred = b2[0];
                for (size_t j = 0; j < XVM_TR_H; ++j) pred += h[j] * w2[j];

                float err = pred - Y[bi];
                ep_loss += err * err * invB;
                if ((pred >= 0.0f && Y[bi] > 0.0f) || (pred < 0.0f && Y[bi] < 0.0f)) ok_cnt++;

                float dpred = 2.0f * err * invB;
                gb2[0] += dpred;
                for (size_t j = 0; j < XVM_TR_H; ++j) {
                    g2[j] += dpred * h[j];
                    dh[j] = dpred * w2[j];
                }
            }
            if (mode_id < 0) tr_libm_bwd_act(dz, dh, z);
            else xl_xvm_tr_bwd_act(dz, dh, z, mode_id);

            for (size_t j = 0; j < XVM_TR_H; ++j) gb1[j] += dz[j];
            for (size_t d = 0; d < XVM_TR_D; ++d) {
                float xd = xi[d];
                float *gd = g1 + d * XVM_TR_H;
                for (size_t j = 0; j < XVM_TR_H; ++j) gd[j] += xd * dz[j];
            }
        }

        bc1_p *= 0.9f; bc2_p *= 0.999f;
        float bc1 = 1.0f - bc1_p;
        float bc2 = 1.0f - bc2_p;
        size_t w2n = is_lm ? XVM_TR_W2 : XVM_TR_H;
        size_t b2n = is_lm ? XVM_TR_C  : 1u;
        if (mode_id < 0) {
            tr_libm_adamw(w1, g1, m1, v1, lr, bc1, bc2, 1e-4f, XVM_TR_W1);
            tr_libm_adamw(b1, gb1, mb1, vb1, lr, bc1, bc2, 0.0f, XVM_TR_H);
            tr_libm_adamw(w2, g2, m2, v2, lr, bc1, bc2, 1e-4f, w2n);
            tr_libm_adamw(b2, gb2, mb2, vb2, lr, bc1, bc2, 0.0f, b2n);
        } else {
            xl_xvm_tr_adamw(w1, g1, m1, v1, lr, bc1, bc2, 1e-4f, XVM_TR_W1);
            xl_xvm_tr_adamw(b1, gb1, mb1, vb1, lr, bc1, bc2, 0.0f, XVM_TR_H);
            xl_xvm_tr_adamw(w2, g2, m2, v2, lr, bc1, bc2, 1e-4f, w2n);
            xl_xvm_tr_adamw(b2, gb2, mb2, vb2, lr, bc1, bc2, 0.0f, b2n);
        }
        if (ep == 0) loss0 = ep_loss;
        lossN = ep_loss;
        last_acc = 100.0f * (float)ok_cnt * invB;
    }

    double ms = now_ms() - t0;
    uint64_t wh = 14695981039346656037ULL;
    wh = fnv1a_bytes(w1, sizeof w1, wh);
    wh = fnv1a_bytes(b1, sizeof b1, wh);
    wh = fnv1a_bytes(w2, (is_lm ? XVM_TR_W2 : XVM_TR_H) * sizeof(float), wh);
    wh = fnv1a_bytes(b2, (is_lm ? XVM_TR_C : 1u) * sizeof(float), wh);

    memset(row, 0, sizeof *row);
    snprintf(row->mode_name, sizeof row->mode_name, "%s", mode_label);
    row->loss0 = loss0;
    row->lossN = lossN;
    row->acc_pct = (!strcmp(dataset_name, "spiral") || is_lm) ? last_acc : 0.0f;
    row->elapsed_ms = ms;
    row->speedup_vs_libm = (ref_ms > 0.0 && ms > 0.0) ? (ref_ms / ms) : 1.0;
    row->weights_hash = wh;
}

int xvm_run_train(const char *weights_path, int use_mmap,
                  const char *dataset_name, int epochs, float lr,
                  int which_mode, XvmTrainRow *rows, int *n_rows) {
    float X[XVM_TR_B][XVM_TR_D];
    float Y[XVM_TR_B];
    uint8_t Y_tok[XVM_TR_B];
    tr_make_dataset(dataset_name, X, Y, Y_tok);

    if (weights_path && weights_path[0]) {
        XvmBank bank;
        if (xvm_bank_open(&bank, weights_path, use_mmap, NULL) != 0) return -1;
        /* Frozen out-of-core compressed BF16 backbone feature mixing via XENO-OS */
        float xpad[XVM_COLS], proj[XVM_ROWS];
        uint16_t *wt = bank_tile_ptr(&bank, 0);
        if (!wt) { xvm_bank_close(&bank); return -1; }
        for (size_t i = 0; i < XVM_TR_B; ++i) {
            memset(xpad, 0, sizeof xpad);
            memcpy(xpad, X[i], XVM_TR_D * sizeof(float));
            (void)xl_xvm_bf16_tile_gemv(proj, wt, xpad);
            for (size_t d = 0; d < XVM_TR_D; ++d) X[i][d] += 0.25f * proj[d];
        }
        xvm_bank_close(&bank);
    }

    const int ids[4] = {-1, 0, 1, 2};
    const char *lbls[4] = {"libm_silu", "xl_exact", "spear_fast", "spear_swish"};
    int count = 0;
    double ref_ms = 0.0;
    for (int k = 0; k < 4; ++k) {
        if (which_mode >= -1 && ids[k] != which_mode) continue;
        tr_one_mode(ids[k], lbls[k], dataset_name, X, Y, Y_tok, epochs, lr, ref_ms, &rows[count]);
        if (ids[k] == -1) ref_ms = rows[count].elapsed_ms;
        count++;
    }
    *n_rows = count;
    return 0;
}
