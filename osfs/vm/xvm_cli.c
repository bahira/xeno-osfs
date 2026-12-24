/* xvm_cli.c — CLI for the XENO Virtual Tensor Machine (XVM).
 *
 * Commands:
 *   xvm index <weights_bf16.bin> <weights.xvmi> [--mmap]
 *   xvm run <weights_bf16.bin> [--mmap] [--layers L] [--mode exact|fast] [--act silu|gelu|mish|softplus|sigmoid|normcdf] [--prune EPS] [--index weights.xvmi]
 *   xvm bench-act [--iters N]
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "xvm.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void xl_xvm_act_exact(float *restrict out, float *restrict x, int32_t kind);
extern void xl_xvm_act_spear_fast(float *restrict out, float *restrict x, int32_t kind);

static int parse_act(const char *s) {
    if (!strcmp(s, "silu")) return XVM_ACT_SILU;
    if (!strcmp(s, "gelu")) return XVM_ACT_GELU;
    if (!strcmp(s, "mish")) return XVM_ACT_MISH;
    if (!strcmp(s, "softplus")) return XVM_ACT_SOFTPLUS;
    if (!strcmp(s, "sigmoid")) return XVM_ACT_SIGMOID;
    if (!strcmp(s, "normcdf")) return XVM_ACT_NORMCDF;
    return -1;
}

static void init_input_vec(float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        x[i] = 0.03125f * (float)((int)(i % 33) - 16);
    }
}

static int cmd_index(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s index <weights.bin> <out.xvmi> [--mmap]\n", argv[0]);
        return 2;
    }
    int use_mmap = 0;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--mmap")) use_mmap = 1;
    }
    if (xvm_write_index(argv[2], argv[3], use_mmap) != 0) {
        fprintf(stderr, "xvm index failed on %s -> %s\n", argv[2], argv[3]);
        return 1;
    }
    printf("XVM_INDEX wrote=%s mmap=%d\n", argv[3], use_mmap);
    return 0;
}

static int cmd_run(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s run <weights.bin> [--mmap] [--layers L] [--mode exact|fast] [--act silu|gelu|mish|...] [--prune EPS] [--index file.xvmi]\n", argv[0]);
        return 2;
    }
    const char *weights = argv[2];
    const char *xvmi = NULL;
    int use_mmap = 0;
    int layers = 8;
    XvmMathMode mode = XVM_MODE_EXACT;
    int act_kind = XVM_ACT_SILU;
    float prune_eps = 0.0f;

    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--mmap")) use_mmap = 1;
        else if (!strcmp(argv[i], "--stdio")) use_mmap = 0;
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "fast")) mode = XVM_MODE_SPEAR_FAST;
            else if (!strcmp(m, "exact")) mode = XVM_MODE_EXACT;
            else if (!strcmp(m, "cert")) mode = XVM_MODE_BERNSTEIN_CERT;
            else { fprintf(stderr, "unknown mode: %s\n", m); return 2; }
        } else if (!strcmp(argv[i], "--act") && i + 1 < argc) {
            act_kind = parse_act(argv[++i]);
            if (act_kind < 0) { fprintf(stderr, "unknown act\n"); return 2; }
        } else if (!strcmp(argv[i], "--prune") && i + 1 < argc) {
            prune_eps = (float)atof(argv[++i]);
        } else if (!strcmp(argv[i], "--index") && i + 1 < argc) {
            xvmi = argv[++i];
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    XvmBank bank;
    if (xvm_bank_open(&bank, weights, use_mmap, xvmi) != 0) {
        fprintf(stderr, "xvm failed to open %s\n", weights);
        return 1;
    }

    XvmProgram *prog = (XvmProgram *)malloc(sizeof *prog);
    XvmState *st = (XvmState *)malloc(sizeof *st);
    if (!prog || !st) { free(prog); free(st); xvm_bank_close(&bank); return 1; }

    if (xvm_build_mlp_program(prog, bank.n_tiles, layers, mode, prune_eps, act_kind) != 0) {
        fprintf(stderr, "xvm program build failed\n");
        free(prog); free(st); xvm_bank_close(&bank);
        return 1;
    }

    float x[XVM_COLS];
    init_input_vec(x, XVM_COLS);
    if (xvm_exec(st, prog, &bank, x) != 0) {
        fprintf(stderr, "xvm exec failed (rc=%d)\n", st->rc);
        free(prog); free(st); xvm_bank_close(&bank);
        return 1;
    }

    const char *mname = (mode == XVM_MODE_BERNSTEIN_CERT) ? "bernstein_cert"
                      : (mode == XVM_MODE_SPEAR_FAST ? "spear_fast" : "xl_exact");
    printf("XVM io=%s mode=%s virtual_bytes=%" PRIu64 " tiles=%zu layers=%d touched=%" PRIu64 " skipped=%" PRIu64 " top1=%zu checksum=%.6f out_hash=%016" PRIx64 " ms=%.3f\n",
           use_mmap ? "mmap" : "stdio",
           mname,
           (uint64_t)bank.total_bytes,
           bank.n_tiles,
           layers,
           (uint64_t)st->tiles_touched,
           (uint64_t)st->tiles_skipped,
           st->top1_idx,
           st->checksum,
           (uint64_t)st->out_hash,
           st->elapsed_ms);

    free(prog);
    free(st);
    xvm_bank_close(&bank);
    return 0;
}

static int cmd_pack_v6(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s pack-v6 <raw_bf16.bin> <out.xv6b> [--codec xbt1|tcq8]\n", argv[0]);
        return 2;
    }
    XvmV6Codec codec = XVM_CODEC_XBT1;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--codec") && i + 1 < argc) {
            const char *c = argv[++i];
            if (!strcmp(c, "xbt1")) codec = XVM_CODEC_XBT1;
            else if (!strcmp(c, "tcq8")) codec = XVM_CODEC_TCQ8;
            else { fprintf(stderr, "unknown codec: %s\n", c); return 2; }
        }
    }
    if (xvm_v6_pack_bank(argv[2], argv[3], codec) != 0) {
        fprintf(stderr, "xvm pack-v6 failed on %s -> %s\n", argv[2], argv[3]);
        return 1;
    }
    printf("XVM_V6_PACK wrote=%s codec=%s\n", argv[3], codec == XVM_CODEC_TCQ8 ? "tcq8" : "xbt1");
    return 0;
}

static int cmd_run_v6(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s run-v6 <bank.xv6b> [--layers L] [--mode exact|cert|fast] [--act silu|gelu|...] [--prune EPS] [--heal] [--prove]\n", argv[0]);
        return 2;
    }
    const char *path = argv[2];
    int layers = 8;
    XvmMathMode mode = XVM_MODE_BERNSTEIN_CERT;
    int act_kind = XVM_ACT_GELU;
    float prune_eps = 0.0f;
    int heal = 0, prove = 0;

    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "fast")) mode = XVM_MODE_SPEAR_FAST;
            else if (!strcmp(m, "exact")) mode = XVM_MODE_EXACT;
            else if (!strcmp(m, "cert")) mode = XVM_MODE_BERNSTEIN_CERT;
            else { fprintf(stderr, "unknown mode: %s\n", m); return 2; }
        } else if (!strcmp(argv[i], "--act") && i + 1 < argc) {
            act_kind = parse_act(argv[++i]);
            if (act_kind < 0) { fprintf(stderr, "unknown act\n"); return 2; }
        } else if (!strcmp(argv[i], "--prune") && i + 1 < argc) {
            prune_eps = (float)atof(argv[++i]);
        } else if (!strcmp(argv[i], "--heal")) {
            heal = 1;
        } else if (!strcmp(argv[i], "--prove")) {
            prove = 1;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    XvmV6Bank bank;
    if (xvm_v6_bank_open(&bank, path) != 0) {
        fprintf(stderr, "xvm run-v6 failed to open %s\n", path);
        return 1;
    }
    XvmProgram *prog = (XvmProgram *)malloc(sizeof *prog);
    XvmState *st = (XvmState *)malloc(sizeof *st);
    if (!prog || !st) { free(prog); free(st); xvm_v6_bank_close(&bank); return 1; }
    if (xvm_build_v6_program(prog, bank.n_tiles, layers, bank.codec, mode, prune_eps, act_kind, prove) != 0) {
        free(prog); free(st); xvm_v6_bank_close(&bank);
        return 1;
    }
    float x[XVM_COLS];
    init_input_vec(x, XVM_COLS);
    XvmCertReceipt rcpt;
    memset(&rcpt, 0, sizeof rcpt);
    if (xvm_v6_exec(st, &rcpt, prog, &bank, x, heal, prove) != 0) {
        fprintf(stderr, "xvm run-v6 exec failed (rc=%d)\n", st->rc);
        free(prog); free(st); xvm_v6_bank_close(&bank);
        return 1;
    }
    double ratio = bank.virtual_bf16_bytes > 0u
        ? (double)bank.buf_len / (double)bank.virtual_bf16_bytes : 0.0;
    const char *cname = (bank.codec == XVM_CODEC_TCQ8) ? "tcq8" : "xbt1";
    const char *mname = (mode == XVM_MODE_BERNSTEIN_CERT) ? "bernstein_cert"
                      : (mode == XVM_MODE_SPEAR_FAST ? "spear_fast" : "xl_exact");
    char rhex[17];
    for (int i = 0; i < 8; ++i) snprintf(rhex + 2 * i, 3, "%02x", rcpt.merkle_sha256[i]);
    rhex[16] = 0;
    printf("XVM_V6 codec=%s mode=%s virtual_bytes=%" PRIu64 " bank_bytes=%llu ratio=%.4f tiles=%llu touched=%" PRIu64 " skipped=%" PRIu64 " healed=%" PRIu64 " top1=%llu checksum=%.6f out_hash=%016" PRIx64 " receipt=%s freivalds=%d ms=%.3f\n",
           cname, mname, (uint64_t)bank.virtual_bf16_bytes,
           (unsigned long long)bank.buf_len, ratio,
           (unsigned long long)bank.n_tiles,
           (uint64_t)st->tiles_touched, (uint64_t)st->tiles_skipped,
           (uint64_t)st->tiles_healed,
           (unsigned long long)st->top1_idx, st->checksum,
           (uint64_t)st->out_hash, rhex, rcpt.freivalds_ok, st->elapsed_ms);

    free(prog);
    free(st);
    xvm_v6_bank_close(&bank);
    return 0;
}

#ifdef _WIN32
#include <windows.h>
static double cli_now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}
#else
#include <time.h>
static double cli_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}
#endif

static int cmd_bench_act(int argc, char **argv) {
    int iters = 20000;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    }
    float x[XVM_COLS], y[XVM_COLS];
    init_input_vec(x, XVM_COLS);
    const char *names[6] = {"silu", "gelu", "mish", "softplus", "sigmoid", "normcdf"};
    for (int k = 0; k < 6; ++k) {
        volatile float sink = 0.0f;
        for (int w = 0; w < 200; ++w) xl_xvm_act_exact(y, x, k);
        double t0 = cli_now_ms();
        for (int i = 0; i < iters; ++i) {
            xl_xvm_act_exact(y, x, k);
            sink += y[i & (XVM_COLS - 1)];
        }
        double t_ex = cli_now_ms() - t0;
        for (int w = 0; w < 200; ++w) xl_xvm_act_spear_fast(y, x, k);
        double t1 = cli_now_ms();
        for (int i = 0; i < iters; ++i) {
            xl_xvm_act_spear_fast(y, x, k);
            sink += y[i & (XVM_COLS - 1)];
        }
        double t_sp = cli_now_ms() - t1;
        printf("ACT %-8s iters=%d xl_exact=%.3fms spear_fast=%.3fms speedup=%.2fx sink=%.1f\n",
               names[k], iters, t_ex, t_sp, t_sp > 0.0 ? t_ex / t_sp : 0.0, (double)sink);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <index|run|pack-v6|run-v6|bench-act|train> ...\n", argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "index")) return cmd_index(argc, argv);
    if (!strcmp(argv[1], "run")) return cmd_run(argc, argv);
    if (!strcmp(argv[1], "pack-v6")) return cmd_pack_v6(argc, argv);
    if (!strcmp(argv[1], "run-v6")) return cmd_run_v6(argc, argv);
    if (!strcmp(argv[1], "bench-act")) return cmd_bench_act(argc, argv);
    if (!strcmp(argv[1], "train")) {
        const char *weights = NULL;
        const char *ds = "spiral";
        int use_mmap = 0;
        int epochs = 600;
        float lr = 0.01f;
        int mode = -99;
        for (int i = 2; i < argc; ++i) {
            if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
            else if (!strcmp(argv[i], "--mmap")) use_mmap = 1;
            else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) ds = argv[++i];
            else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
            else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
                const char *m = argv[++i];
                if (!strcmp(m, "libm")) mode = -1;
                else if (!strcmp(m, "exact")) mode = 0;
                else if (!strcmp(m, "fast")) mode = 1;
                else if (!strcmp(m, "swish")) mode = 2;
                else mode = -99;
            }
        }
        XvmTrainRow rows[4];
        int nr = 0;
        if (xvm_run_train(weights, use_mmap, ds, epochs, lr, mode, rows, &nr) != 0) {
            fprintf(stderr, "xvm train failed\n");
            return 1;
        }
        for (int r = 0; r < nr; ++r) {
            printf("TRAIN dataset=%s mode=%-11s epochs=%d loss0=%.4f lossN=%.4f acc=%.1f%% ms=%.3f speedup=%.2fx w_hash=%016" PRIx64 "\n",
                   ds, rows[r].mode_name, epochs,
                   (double)rows[r].loss0, (double)rows[r].lossN, (double)rows[r].acc_pct,
                   rows[r].elapsed_ms, rows[r].speedup_vs_libm, (uint64_t)rows[r].weights_hash);
        }
        return 0;
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
