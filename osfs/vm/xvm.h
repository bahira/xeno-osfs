/* xvm.h — XENO Virtual Tensor Machine (XVM):
 * Bytecode tensor VM running XL-compiled AVX2/SPEAR kernels directly zero-copy
 * over compressed virtual weight files paged by XENO-OS (LD_PRELOAD / Win32 IAT).
 */
#ifndef XENO_XVM_H
#define XENO_XVM_H

#include <stddef.h>
#include <stdint.h>

#include "xvm_v6_cert.h"

#ifdef __cplusplus
extern "C" {
#endif

#define XVM_ROWS       256u
#define XVM_COLS       1024u
#define XVM_TILE_ELEMS (XVM_ROWS * XVM_COLS)
#define XVM_TILE_BYTES ((size_t)XVM_TILE_ELEMS * sizeof(uint16_t))
#define XVM_REGS       8u
#define XVM_MAX_INSNS  4096u

typedef enum {
    XVM_MODE_EXACT = 0,          /* XL vectorized fast-math (exp_fast/erf_fast/log_fast) */
    XVM_MODE_SPEAR_FAST = 1,     /* SPEAR algebraic fast-slots (zero transcendentals) */
    XVM_MODE_BERNSTEIN_CERT = 2  /* Lean 4 v4.16.0 Bernstein-certified activations (XVM-CERT) */
} XvmMathMode;

typedef enum {
    XVM_ACT_SILU = 0,
    XVM_ACT_GELU = 1,
    XVM_ACT_MISH = 2,
    XVM_ACT_SOFTPLUS = 3,
    XVM_ACT_SIGMOID = 4,
    XVM_ACT_NORMCDF = 5
} XvmActKind;

typedef enum {
    XVM_OP_NOP = 0,
    XVM_OP_RMSNORM,
    XVM_OP_GEMV_BF16,
    XVM_OP_ACT,
    XVM_OP_SWIGLU,
    XVM_OP_ADD,
    XVM_OP_SOFTMAX_ARGMAX,
    XVM_OP_HALT,
    XVM_OP_GEMV_XBT1,
    XVM_OP_GEMV_TCQ8,
    XVM_OP_PROVE_STEP
} XvmOpCode;

typedef struct {
    uint8_t op;
    uint8_t dst;
    uint8_t src0;
    uint8_t src1;
    uint32_t tile_start;
    uint32_t tile_count;
    float fparam;
    int32_t iparam;
} XvmInsn;

typedef struct {
    XvmInsn insns[XVM_MAX_INSNS];
    size_t count;
} XvmProgram;

typedef struct {
    int use_mmap;
    uint64_t total_bytes;
    size_t n_tiles;
    const uint8_t *mmap_base;
    void *os_handle0;
    void *os_handle1;
    void *file_ptr;
    uint16_t *scratch_tile;
    float *tile_l2;   /* optional per-tile max row L2 bounds (NULL if absent) */
} XvmBank;

typedef struct {
    float reg[XVM_REGS][XVM_COLS];
    size_t top1_idx;
    double checksum;
    uint64_t out_hash;
    uint64_t tiles_touched;
    uint64_t tiles_skipped;
    uint64_t tiles_healed;
    double elapsed_ms;
    int rc;
} XvmState;

int xvm_bank_open(XvmBank *b, const char *path, int use_mmap, const char *xvmi_path);
void xvm_bank_close(XvmBank *b);
int xvm_write_index(const char *weights_path, const char *xvmi_path, int use_mmap);

void xvm_prog_init(XvmProgram *p);
int xvm_prog_emit(XvmProgram *p, XvmInsn insn);
int xvm_build_mlp_program(XvmProgram *p, size_t n_tiles, int layers,
                          XvmMathMode mode, float prune_eps, int act_kind);
int xvm_build_v6_program(XvmProgram *p, size_t n_tiles, int layers,
                         XvmV6Codec codec, XvmMathMode mode, float prune_eps,
                         int act_kind, int prove);

typedef struct {
    char mode_name[24];
    float loss0;
    float lossN;
    float acc_pct;
    double elapsed_ms;
    double speedup_vs_libm;
    uint64_t weights_hash;
} XvmTrainRow;

int xvm_exec(XvmState *st, const XvmProgram *prog, XvmBank *bank,
             const float *init_vec);
int xvm_v6_exec(XvmState *st, XvmCertReceipt *receipt, const XvmProgram *prog,
                XvmV6Bank *bank, const float *init_vec,
                int heal_enabled, int prove_enabled);

int xvm_run_train(const char *weights_path, int use_mmap,
                  const char *dataset_name, int epochs, float lr,
                  int which_mode, XvmTrainRow *rows, int *n_rows);

#ifdef __cplusplus
}
#endif

#endif /* XENO_XVM_H */
