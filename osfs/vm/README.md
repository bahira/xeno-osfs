# `XVM` — XENO Virtual Tensor Machine

`osfs/vm` unites **XENO-OS** (`libxenofs.so` / `xenofs.dll`), **XL (`xeno-lang`)** SIMD-compiled kernels ([`xvm_kernels.xl`](xvm_kernels.xl) → [`xvm_kernels.c`](xvm_kernels.c)), and **SPEAR (`spear-kernels`)** vectorized fast-math / algebraic fast-slots into a bytecode tensor VM capable of running virtual weight banks larger than its physical RAM residency budget.

## Capabilities

- **Zero-Copy Out-of-Core Execution:** Streams and `mmap`s deleted `.xeno` (`XNF2`) BF16 weight files (`PROT_NONE` + `SIGSEGV` + `FALLOC_FL_PUNCH_HOLE` FIFO window on Linux; `xenofs.exe` Win32 IAT on Windows) without copying tiles in userspace.
- **Cauchy-Schwarz Bound Tile-Skip (`--index` + `--prune`):** Reads a tiny `4 B / 512 KiB tile` max-row-$L_2$ sidecar (`XVMI`) and skips cold tiles before touching virtual pages (`0` page faults, `0` decompressions, `0` drift on pruned zero blocks).
- **Dual SPEAR Compute Modes:** Switch per-run between `xl_exact` (branchless AVX2/NEON-vectorizable `xl_exp_fast` / `xl_erf_fast` / `xl_log_fast` / `xl_mish` / `xl_swiglu`) and `spear_fast` (transcendental-free algebraic closed forms from `spear-kernels`).
- **Corruption Traps:** Any malformed `.xeno` exception index fails noisily (`SIGBUS` / `EIO`), never silent zeros.
- **Ultra-Fast Tiny-Dataset Training (`xvm train`):** Evaluates frozen out-of-core `.xeno` BF16 backbones via `XENO-OS` lazy `mmap` and trains a 2-layer XL+SPEAR adapter head (`spiral`, `poly`, and 16-class character-level `tiny_lm` with softmax cross-entropy, reaching `100.0%` accuracy and `loss 2.7734 -> 0.0003` over deleted `36 MiB` `.xeno` weights inside a `2 MiB` window) across `libm_silu`, `xl_exact`, `spear_fast`, and `spear_swish`.

## Build & Reproduce

```bash
# Linux (tested in Ubuntu CI & WSL)
gcc -std=c99 -O3 -mavx2 -mfma -ffast-math -Wall -Wextra -Werror \
    -I osfs/xl_bridge -I osfs/vm \
    osfs/vm/xvm_kernels.c osfs/vm/xvm.c osfs/vm/xvm_cli.c -o /tmp/xvm -lm
bash tests/osfs_vm_test.sh
```
