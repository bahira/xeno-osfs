# `XVM` — XENO Virtual Tensor Machine (`XVM v4`)

`osfs/vm` unites **XENO-OS** (`libxenofs.so` / `xenofs.dll`), **XL (`xeno-lang`)** SIMD-compiled kernels ([`xvm_kernels.xl`](xvm_kernels.xl) → [`xvm_kernels.c`](xvm_kernels.c)), and **SPEAR (`spear-kernels`)** algebraic activation approximations into a bytecode tensor VM capable of running virtual weight banks larger than its physical RAM residency budget. Present only in `bahira/xeno-osfs`; see [`docs/XVM_TAXONOMY.md`](../../docs/XVM_TAXONOMY.md) for how this relates to the other 3 uses of "XVM" across `bahira` repos.

## Capabilities & Honest Notes

- **Zero-Copy Out-of-Core Execution:** Streams and `mmap`s deleted `.xeno` (`XNF2`) BF16 weight files (`PROT_NONE` + `SIGSEGV` + `FALLOC_FL_PUNCH_HOLE` window on Linux; Win32 IAT with `%TEMP%` materialization on Windows). Note: on a `36 MiB` bank inside a `2 MiB` window (`192` tile touches = `96 MiB`), lazy `mmap` measures `~13×` wall-time slower than hot raw `mmap` (`211–437 ms` vs `17–33 ms`).
- **Cauchy-Schwarz Bound Tile-Skip (`--index` + `--prune`):** Reads a tiny `4 B / 512 KiB tile` max-row-L2 sidecar (`XVMI`) and skips cold tiles before touching virtual pages (`0` page faults, `0` decompressions, `0` drift on pruned zero blocks).
- **Dual Compute Modes:** Switch per-run between `xl_exact` (`xl_exp_fast` / `xl_erf_fast` / `xl_log_fast` / `xl_mish` / `xl_swiglu`) and `spear_fast` (zero-transcendental approximations from `osfs/xl_bridge/xl_runtime.h`: `silu`/`gelu`/`mish`/`softplus` are **shifted ReLUs**, and `sigmoid` is an unbounded rational function in `[-0.119, +1.119]`, so `spear_fast != xl_exact`).
- **Corruption Traps & Bounds Checks:** Malformed `.xeno` exception indices fail noisily (`SIGBUS` / `EIO`), never silent zeros; `xvm_exec()` validates `dst`/`src0`/`src1 < XVM_REGS`.
- **Tiny-Dataset Adapter Demo (`xvm train`):** Reads **only tile 0 (`512 KiB`) once** from the `.xeno` bank before training (`xvm.c:618`), then trains a 2-layer `D=32, H=64` adapter head on 64 synthetic samples (`spiral`, `poly`, and 16-class character `tiny_lm` with positional phase feature `X[i][(i*5)&31] += 0.25f`). Note: `poly` is regression and always prints `acc=0.0%`.

## Build & Reproduce

```bash
# Linux (tested in Ubuntu CI & local Xeon 2.0 GHz)
gcc -std=c99 -O3 -mavx2 -mfma -ffast-math -Wall -Wextra -Werror \
    -I osfs/xl_bridge -I osfs/vm \
    osfs/vm/xvm_kernels.c osfs/vm/xvm.c osfs/vm/xvm_cli.c -o /tmp/xvm -lm
bash tests/osfs_vm_test.sh
```

## `XVM v6` + `XVM-CERT` (`osfs/vm/xvm_v6_cert.h`)

Zero-unpack compressed weight banks (`XV6B`), Lean 4 Bernstein-certified activations (`--mode cert`), blind dual-CRC `Lazarus-ECC` GF(2) self-healing, and SHA-256 Merkle + Freivalds `F_{2^61-1}` execution receipts (`tests/test_xvm_v6_cert.c`, `-O3` + ASan/UBSan + `aarch64` + Windows UCRT64):
- **`XBT1` zero-unpack GEMV (`B1`):** `ratio=0.7505` vs BF16, **`max_abs_err=0.00e+00`**, `0 B` unpacked RAM, bit-exact parity with `XVM v4` (`out_hash=bb1f9be9a9dcb1bb`).
- **`TCQ8` direct trellis GEMV (`B5`):** **`2.375 bpp` (`13.47×` vs FP32 / `ratio=0.1484` vs BF16)**, `gemv_cos=0.9560`, `0 B` unpacked RAM.
- **`SuperPage` bound-skip (`S3`):** `touched=12 skipped=12` (`50%` cold tiles untouched, `0` drift).
- **Lean 4 Bernstein cert (`B9`, `xib4_gelu_hull.lean`):** `gelu in [-0.187383, 2.488259] ⊂ [-0.264297, 2.488269]`, `sigmoid_cert in [0.000, 1.000]` (vs `spear_fast` escaping to `[-0.111, 1.111]`).
- **`Lazarus-ECC` dual-CRC (`CRC32C` + `CRC32-IEEE`):** **`12/12`** unit 1–4 B aligned bursts healed bit-exact, **`3/3`** live compressed-bank bursts healed (`0` drift, identical `out_hash`), `heal=0` & 5-byte bursts rejected (`rc=-5`).
- **Receipt (`B6`):** FIPS 180-4 SHA-256 Merkle root + portable Freivalds `F_{2^61-1}` (`freivalds=1`), 1-bit output tamper rejected.

```bash
/tmp/xvm pack-v6 weights_bf16.bin weights_xbt1.xv6b --codec xbt1
/tmp/xvm run-v6 weights_xbt1.xv6b --layers 16 --mode cert --act gelu --prune 1e-6 --heal --prove
```
