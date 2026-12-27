<div align="center">

# `xeno-osfs` (`XENO-OS`)

**Transparent Compressed Virtual Filesystem for AI Weights & Large Binary Containers (`Linux` & `Windows`)**

[![XENO-OS CI](https://github.com/bahira/xeno-osfs/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-osfs/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Platform-Linux%20LD__PRELOAD%20%7C%20Windows%20IAT-58a6ff)](#architecture)
[![VFS Suites](https://img.shields.io/badge/Verified-17%2F17%20v2%20%2B%2028%2F28%20Lazy%20%2B%20XL%20%2B%20XVM-3fb950)](#verified-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[XENO Core (`bahira/xeno`)](https://github.com/bahira/xeno)** · **[GitHub Pages (`xeno-osfs`)](https://bahira.github.io/xeno-osfs/)** · **[XENO Hub](https://bahira.github.io/xeno/)** · **[XL Compiler (`bahira/xeno-lang`)](https://github.com/bahira/xeno-lang)** · **[XVM VM (`osfs/vm/`)](osfs/vm/README.md)** · **[XVM Taxonomy (`docs/XVM_TAXONOMY.md`)](docs/XVM_TAXONOMY.md)** · **[CI Outputs (`docs/CI.md`)](docs/CI.md)** · **[Honest Limits](#honest-limits)**

<br/>

<img src="docs/dashboard.svg" alt="bahira/xeno-osfs Verified Telemetry Dashboard" width="900"/>

</div>

**Your model files stay compressed on disk, and dynamically linked applications (glibc/Win32) read, `stat`, and `mmap` them bit-for-bit.**

On **Linux**, `osfs/libxenofs.so` (`LD_PRELOAD`) intercepts `open`/`openat`/`stat`/`lstat`/`fstatat`/`statx`/`access`/`faccessat`/`read`/`readv`/`pread`/`preadv`/`write`/`pwrite`/`ftruncate`/`fcntl`/`fcntl64`/`fopen` (`fopencookie` + `fileno()`)/`splice`/`sendfile`/`copy_file_range` and `mmap` (`PROT_NONE` + `SIGSEGV`, without `root`), linked with `-ldl -lm`. On **Windows**, `osfs/xenofs.dll` + `xenofs.exe` hook Win32 IAT entries (`CreateFileW/A`, `GetFileAttributesW/A/Ex`, `CreateFileMappingW/A`, `ReadFile`, `CloseHandle`). Both layers share [`core/xeno_core.h`](core/xeno_core.h) (`memcmp == 0`), with **`bahira/xeno`** as the canonical upstream for `core/xeno_core.h` and `osfs/libxenofs.c`.

---

## Quickstart

### Linux (`LD_PRELOAD` + Bounded Lazy Mode)

```bash
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared -fPIC osfs/libxenofs.c -o osfs/libxenofs.so -ldl -lm
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp osfs/xenofs_pack.c -o osfs/xenofs_pack -lm

./osfs/xenofs_pack model.bf16 model.bf16.xeno && rm model.bf16
LD_PRELOAD=./osfs/libxenofs.so sha256sum model.bf16      # works seamlessly after rm
```

Optional runtime tuning knobs (synced from `bahira/xeno`, all default `0`/off): `XENO_OS_RA_UNITS=N` (sequential readahead), `XENO_OS_HOTSET={1,2,3}` (`1`=LFU, `2`=aging-LFU, `3`=`SPEAR-SAR` pow-free + unit-0 header pin), `XENO_OS_BACKING_DIR=/path` (opt-in `O_TMPFILE` backing instead of `memfd_create` to avoid `Shmem`/UMA pressure on DGX Spark), `XENO_OS_THP=1` (`MADV_HUGEPAGE`), `XENO_OS_NT=1` (non-temporal stores into `MAP_SHARED`).

### Windows (`MinGW UCRT64` + `xenofs.exe` Launcher)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File osfs\win\test_xenofs.ps1
```

Manual build:

```bash
gcc -O2 -mavx2 -mbmi2 -mfma -shared -Icore -o osfs/win/xenofs.dll osfs/win/xenofs_win.c -lpsapi
gcc -O2 -o osfs/win/xenofs.exe osfs/win/xenofs_launcher.c
osfs/win/xenofs.exe python -c "import os, mmap; f=open('model.bf16','rb'); print(os.stat('model.bf16').st_size)"
```

### Running `XL` (`xeno-lang`) Kernels Inside `XENO-OS`

[`osfs/xl_bridge/xl_bf16_kernel.xl`](osfs/xl_bridge/xl_bf16_kernel.xl) compiles via `bahira/xeno-lang/xlc.py` into standard C99 ([`xl_bf16_kernel.c`](osfs/xl_bridge/xl_bf16_kernel.c)), and [`xl_xenos_host.c`](osfs/xl_bridge/xl_xenos_host.c) executes `xl_bf16_tile_gemv` directly over virtual deleted `.xeno` (`XNF2`) BF16 containers:

```bash
bash tests/osfs_xl_test.sh   # compares raw vs eager vs lazy stdio vs PROT_NONE/SIGSEGV lazy mmap
```

---

## Architecture

```mermaid
flowchart LR
  App["Dynamic App<br/>(glibc / Win32 / llama.cpp)"] --> Hook["libxenofs.so (LD_PRELOAD)<br/>or xenofs.dll (IAT)"]
  Hook --> Core["xeno_core.h + asm v7<br/>(4.7 GB/s AVX2)"]
  Hook --> PTE["XENO-PTE (M1)<br/>XPTE 9.6x-15.7x zero-copy"]
  Hook --> Heal["XENO-LAZARUS (M2)<br/>CRC32C MITM (XENO_OS_HEAL=1)"]
  Hook --> Disk[("Compressed .xeno<br/>XNF2 / XN2G / XN27")]
```

| Component | Role |
| :--- | :--- |
| [`osfs/libxenofs.c`](osfs/libxenofs.c) | Linux `LD_PRELOAD` VFS (`XNFS`, `XNF2`, `XN2G`, `XN27`): bounded FIFO/LFU/aging-LFU memfd eviction (`FALLOC_FL_PUNCH_HOLE`), `PROT_NONE`/`SIGSEGV` fault decode, `O_RDONLY`/`O_CLOEXEC`/`MFD_CLOEXEC`, `pthread_atfork` isolation, `v7_blk_safe()` + `sigsetjmp` corruption guards (`EIO`/`SIGBUS`) |
| [`osfs/linux/xeno_uffd.c`](osfs/linux/xeno_uffd.c) | Standalone Linux `userfaultfd` lazy VFS for `XLP1` containers (shared format with Windows [`osfs/win/xeno_lazy.c`](osfs/win/xeno_lazy.c); not wired into `libxenofs.so`; see [RESULTS.md](osfs/linux/RESULTS.md)) |
| [`osfs/win/xenofs_win.c`](osfs/win/xenofs_win.c) + [`xenofs_launcher.c`](osfs/win/xenofs_launcher.c) | Windows DLL + launcher hooking `CreateFileW/A` (`ERROR_FILE_NOT_FOUND`-only fallback), `GetFileAttributesW/A/Ex`, `CreateFileMappingW/A`, `ReadFile` (`v7_blk_safe_win`), and `CloseHandle` (refcounted, CFG-enabled) |
| [`osfs/xenofs_pack.c`](osfs/xenofs_pack.c) | Auto-aligning (`shift 0/1`) `XNF2` v7 BF16 + `XN2G` 2 MiB chunk packer |
| [`osfs/asm/`](osfs/asm/) | Pure x86-64 `AVX2` v7 block decoders (`GAS` + `NASM`), bit-exact vs C (measured Xeon 2.0 GHz: **`4.7 GB/s`** median after `vbroadcasti128` fix vs `2.9 GB/s` before; CI `ubuntu-latest`: `5.9 GB/s` pre-fix vs `6.3 GB/s` C intrinsics) |
| [`osfs/xl_bridge/`](osfs/xl_bridge/README.md) | `XL` (`xeno-lang`) BF16 kernel executed zero-copy over compressed `.xeno` files (`Linux` & `Windows`) |
| [`osfs/vm/`](osfs/vm/README.md) | **`XVM`** bytecode tensor VM (`XVM v4`, unique to `xeno-osfs`) & `xvm train` — see [`docs/XVM_TAXONOMY.md`](docs/XVM_TAXONOMY.md) (`XVM v1–v5` incl. `xeno-lang` `XVM v5`) |

---

## Verified Results

### Clean-Room Hardening (`M1` `XENO-PTE` & `M2` `XENO-LAZARUS`, PR #1 `6eb5b9d`)

| Feature | Implementation | Measured Result | Verification |
| :--- | :--- | :--- | :--- |
| **`M1` `XENO-PTE`** | [`osfs/xeno_pte_adapter.h`](osfs/xeno_pte_adapter.h) | **`313.6–402.3 µs`** vs `3 174–6 308 µs` `memcpy` (**`9.6×–15.7×`**) | `Private_Dirty=0 kB`, 4K/16K page-size aware, 5 CRC32C rejections |
| **`M2` `XENO-LAZARUS`** | [`core/crc32c.h`](core/crc32c.h), [`core/xeno_crc32c_heal.h`](core/xeno_crc32c_heal.h) | **`7.05–8.11 ms`** (16 MiB), MITM 256⁴ **`2.98–3.40 ms`** | E2E `XENO_OS_HEAL=1` restores exact SHA-256 (`28/28` PASS) |
| **Upstream Parity** | 12 core/osfs/test files synced with `bahira/xeno` | **`12/12` MD5 parity PASS** (`ecosystem_parity.py`) | `linux-arm64` (`ubuntu-24.04-arm`) CI live via [#6](https://github.com/bahira/xeno-osfs/pull/6) (`31263c9`) |

| Suite / Benchmark | Measured Output | Environment |
| :--- | :--- | :--- |
| **`tests/osfs_test.sh` (v2 + lazy forced)** | **`17 / 17 ✅` (`0` fails)**: GGUF BF16, raw BF16, `XN2G`, `XN27`, `statx`, `mmap`, `openat(dirfd)`, odd-aligned `XNF2`, 4 concurrent readers | Local Xeon 2.0 GHz + Ubuntu CI |
| **`tests/osfs_lazy_test.sh` (v3)** | **`30 / 30 ✅` (`0` fails)**: `128 MiB` `XN2G` (`22.98 MB`) + `64 MiB` `XNF2` (`97.58 MB`, **145.4% expansion** on synthetic `xenofs_genpack` exponents) capped at **`8 MiB`** peak memfd, `PROT_NONE`+`SIGSEGV` `shift=1`, `fopencookie`, `splice`/`sendfile`/`copy_file_range`, `XENO_OS_BACKING_DIR` (`O_TMPFILE`), `XENO_OS_HOTSET=3` (`SPEAR-SAR` + unit-0 pin), corruption → **`EIO`** / **`SIGBUS`** | Local Xeon 2.0 GHz + Ubuntu CI |
| **`BIG=1` > RAM VFS** | **`4.4 GiB`** virtual `XNF2` scanned via `mmap` bit-exactly on **`3.5 GiB`** RAM host (`8 MiB` memfd cap); **`338 MB/s`** dense / **`1.7 GB/s`** sparse single-thread | WSL Sandbox |
| **`64 MiB XNF2` (`sigma=0.02`, `75.13%`, win `8 MiB`)** | Raw: `4765 MB/s` `read1m`, `6628 MB/s` `mmap_seq`, `1.33 µs/op` `mmap_rand4k` · Lazy baseline: `758 MB/s` `read1m`, `550 MB/s` `mmap_seq`, `66.3 µs/op` `mmap_rand4k` (`VmHWM 16–41 MiB`) · `RA_UNITS=4`: **`980 MB/s`** `read1m` · `THP=1`: **`50.6 µs/op`** `mmap_rand4k` · `NT=1`: slower (`436 MB/s`) | Local Xeon 2.0 GHz |
| **`tests/osfs_xl_test.sh` (`XL` in `XENO-OS`)** | `8 MiB` Gaussian BF16 (`16` tiles, `6.30 MB` `XNF2` = `75.13%`): `checksum=207.618113`, `out_hash=d60edc306db440b5` — **exact match** across raw, eager, lazy stdio, and lazy `mmap` | Local + WSL + Windows `MinGW` |
| **`osfs/win/test_xenofs.ps1` (Windows)** | **`PASS`**: `os.path.exists`, `os.stat().st_size`, `mmap.mmap`, `certutil -hashfile`, `XL-in-XENO-OS`, and `XVM` (`spiral` `100%`, `tiny_lm` `100%`) bit-exact | [CI #49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) (`windows-latest`) |
| **`tests/osfs_vm_test.sh` (`XVM` Linux)** | **`36 MiB`** virtual BF16 (`28.36 MB` `XNF2` = `75.13%`) inside **`2 MiB`** window (**`18×`**) bit-exact; bound-skip **`96/192` tiles** (`0` drift); lazy `mmap` overhead `13×` vs raw `mmap` (`211–437 ms` vs `17–33 ms`); `xvm train` reads **tile 0 (`512 KiB`) once** before training a 64-sample adapter | Local Xeon 2.0 GHz + Ubuntu CI |
| **`tests/test_xvm_v6_cert.c` (`XVM v6 + XVM-CERT`)** | **`XBT1`** `ratio=0.7505` (`0.00e+00` err, `0 B` unpacked RAM) · **`TCQ8`** **`2.375 bpp` (`13.47×` vs FP32)**, `gemv_cos=0.9560` · **`Q4-SPEAR`** **`4.25 bpp`** (`ratio≈0.2656`, `cos > 0.99`) · **`Q2-H8-HADAMARD`** **`2.25 bpp`** (`ratio≈0.1406`, `cos > 0.95`, Block-64 FWHT + 256-entry H8 LUT, 0 heap allocs) · **`SuperPage`** `12/24` skipped · Lean 4 `gelu in [-0.187383, 2.488259]`, `sigmoid_cert in [0, 1]` (vs `spear_fast` `[-0.111, 1.111]`) · **`Lazarus` dual-CRC** `12/12` unit + live healed (`0` drift, 5 B rejected) · SHA-256 + Freivalds `F_{2^61-1}` receipt (`tamper` rejected) | `-O3` + ASan/UBSan + `aarch64` + Win UCRT64 |
| **`llama.cpp` under `XVM` (real model)** | `llama-perplexity` through the lazy VFS: PPL **`5273.5090` == plain** and `XENO-B243` **`5246.3676` == non-XVM** (exact); `smaps` peak **`1 376 288 kB` = `1 346 752 kB` anonymous + `29 536 kB` file-backed**; pure-mmap load **`34 MiB` vs `808 MiB`** eager (`sha256` identical) | [CI #50578067834](https://github.com/bahira/xeno/actions/runs/50578067834) (`ubuntu-latest`) |

### Linux Compatibility Matrix (Measured under `LD_PRELOAD=osfs/libxenofs.so`)

| Client / API | Result | Notes |
| :--- | :--- | :--- |
| C dynamic (`glibc`), Rust (dynamic `glibc`), Python `open`/`mmap` | **PASS** | Bit-exact |
| `sha256sum`, `stat`, `ls -l`, `cat`, `dd`, `head`, `test -e/-f/-r/-w/-x`, `os.access`, `os.lstat` | **PASS** | `access`/`faccessat`/`lstat` hooked; read-only enforced |
| `readv` / `preadv` / `fcntl64(F_DUPFD_CLOEXEC)` / `fork()` | **PASS** | Fixed on `fix/security-resync-and-hooks` (`pthread_atfork`) |
| `realpath -e` | **FAIL** (`ENOENT`) | Not interposed |
| C `-static`, **Go** (`os.Stat`/`os.ReadFile`) | **FAIL** (`ENOENT`) | Direct syscalls bypass `LD_PRELOAD` |

Full verbatim GitHub Actions outputs (Linux & Windows runners) are snapshotted in [`docs/CI.md`](docs/CI.md).

---

## Honest Limits

- **Not a kernel filesystem:** Applications compiled with `-static`, **Go** binaries, or programs issuing raw syscalls directly (e.g., bare-metal `llm.asm`) bypass `LD_PRELOAD` and Win32 IAT hooks.
- **Windows vs Linux residency model:** Only Linux (`libxenofs.so`) implements bounded FIFO/LFU/`SPEAR-SAR` `FALLOC_FL_PUNCH_HOLE` + `PROT_NONE`/`SIGSEGV` eviction and opt-in `O_TMPFILE` (`XENO_OS_BACKING_DIR`); Windows (`xenofs_win.c`) supports only `XN27` and `XNF2` (not `XN2G`/`XNFS v1`), allocates a full `orig`-byte temporary file in `%TEMP%` on disk, and decodes the mapped range on `CreateFileMapping` (`ProjFS` is unimplemented because it requires admin rights).
- **Compression ratio depends on data distribution:** Realistic BF16 weights (`sigma=0.02`) compress to **`75.13%`**, whereas high-exception synthetic streams (e.g., `tests/xenofs_genpack.c` `xnf2-gauss`) expand to **`145.4%`** (up to `~2.25×` worst case at 3 B/exception).
- **Random-access & fault overhead:** Sequential `read1m` reaches `758–980 MB/s` (`RA_UNITS=4`), while `mmap` fault-driven random 4 KiB reads cost **`50.6–66.3 µs/op`** (`~38–50×` slower than hot page cache `1.33 µs/op`) and `XVM` lazy `mmap` adds `~13×` wall-time overhead over raw `mmap`.
- **`spear_fast` activations:** `osfs/xl_bridge/xl_runtime.h` implements `spear_fast` `silu`/`gelu`/`mish`/`softplus` as **shifted ReLUs** (e.g., `1.016356 * max(0, x) - 0.1584898`) and `sigmoid` as an unbounded rational approximation (`[-0.119, +1.119]`), so `spear_fast != xl_exact`.
- **`fileno()` on lazy stdio:** `fileno()` is interposed and returns the underlying `O_RDONLY` `memfd`, so consumers that call `posix_fadvise(fileno(f))` then `mmap(fileno(f))` work (`llama.cpp` does this). stdio reads still go through `fopencookie`.
- **Writable `mmap` (`PROT_WRITE`):** Forces eager materialization on Linux (`MAP_PRIVATE` only; `MAP_SHARED | PROT_WRITE` fails `EACCES` on `O_RDONLY` fd).
- **Terminology:** `XVM` has **6 distinct implementations** across `bahira` repos (`XVM v1`–`v6 + XVM-CERT`) — see [`docs/XVM_TAXONOMY.md`](docs/XVM_TAXONOMY.md).

---

## XENO Ecosystem

| Repository | Role | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Ecosystem Observatory Hub & Top 10 `M1`–`M10` Portal | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16` codec, `XPv4-ADAPTIVE`, `XENO-PTE`, `XENO-LAZARUS`, CUDA `sm_75+`, Lean 4 | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.6.0 AI-native language → C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT), `XENO-PTE`, `XENO-LAZARUS`, `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-64` & `SPUR-TERNLOG` W^X JIT, `SPUR-KAN`, `XPv4` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-BIPRED-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Certified minimax kernels (Bernstein + exact rational) & `KILO-PDF` `/FunctionType 4` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel decoding `XENO` containers (`xeno_core.h`) + `XENO-BARE-BRAIN` (`B11`+`B12`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |

---

## DGX Spark CUDA (`GB10 sm_121`, `cuda/xvm_v6_dgx_spark.cu`)

Zero-dependency CUDA C++17 suite using **explicit bounded `cudaMalloc` + `cudaMemcpy` (`zero_copy = 0`; zero `cudaMallocManaged` / zero `cudaHostRegisterMapped`)**: `XBT1` zero-unpack fused GEMV, `TCQ8` `2.375 bpp` direct trellis GEMV, **`Q4-SPEAR` v2 (`4.25 bpp`, 0-SMEM `__shfl_sync` cubic LUT)**, **`Q2-H8-HADAMARD` (`2.25 bpp`, Block-64 warp FWHT + `2.0 KiB` SMEM H8 LUT)**, Lean 4 Bernstein activations, GPU dual-CRC `Lazarus-ECC` scan + GF(2) 1..4 B burst heal, and portable Freivalds `F_{2^61-1}` tag. *(Verified on DGX Spark GB10 `sm_121` on 2026-12-26 after fixing warp-divergent `__shfl_sync(0xFFFFFFFFu)` in `k_q4_spear_gemv`.)*

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and forward-compatible PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

---

## License

Released under the **[MIT License](LICENSE)** · Part of **[`bahira/xeno`](https://github.com/bahira/xeno)** · Support via **[Ko-fi (`ko-fi.com/bahira`)](https://ko-fi.com/bahira)**.

### Verified on DGX Spark GB10 (`aarch64`, `sm_121`, CUDA 13.0.88, 2026-12-26, `zero_copy = 0`)

`PATH=/usr/local/cuda-13.0/bin:$PATH bash cuda/dgx_spark_bench.sh` (`sha256: 6bb1993bf30fb7098cae657b881a9192dc2ae6db1ee21785b0b0643c93e3e28d`, `shmem_delta_kib=136`):
- `XVM-V6-HARDENING`: **PASS** (`prefix_checks=1649`, `adversarial=13`, `torn=8`, `heals=4`, `hot_path_heap_allocs=0`).
- `1024²`: BF16 `0.006 ms` (`336.4 GB/s`) | `XBT1` `210.5 eff-GB/s` (`0.63×`, `err=5.96e-08`) | `TCQ8` `204.4 eff-GB/s` (`0.61×`, `cos=0.9501`) | **`Q4-SPEAR` `255.1 eff-GB/s`** (`0.76×`, `ratio=0.266`, `cos=0.9954`) | **`Q2-H8` `171.7 eff-GB/s`** (`0.51×`, `ratio=0.141`, `cos=0.9507`).
- `4096²`: BF16 `0.133 ms` (`252.8 GB/s`) | **`XBT1` `555.1 eff-GB/s`** (**`2.20×`**, `err=1.19e-07`) | `TCQ8` `427.7 eff-GB/s` (`1.69×`, `cos=0.9482`) | **`Q4-SPEAR` `524.2 eff-GB/s`** (**`2.07×`**, `cos=0.9957`) | **`Q2-H8` `510.1 eff-GB/s`** (**`2.02×`**, `cos=0.9513`).
- `8192²`: BF16 `0.601 ms` (`223.5 GB/s`) | `XBT1` `268.6 eff-GB/s` (`1.20×`, `err=2.38e-07`) | **`TCQ8` `453.1 eff-GB/s`** (**`2.03×`**, `cos=0.9466`) | **`Q4-SPEAR` `546.8 eff-GB/s`** (**`2.45×`**, `cos=0.9956`) | **`Q2-H8` `580.2 eff-GB/s`** (**`2.60×`**, `cos=0.9490`).
- `B9` Lean 4 Bernstein `GPU==CPU`: `max_err=0.00e+00`, `sigmoid_cert in [0,1]`; `B4` Lazarus dual-CRC scan: `1.3 GB/s` (`385 pages`, `3/3` bursts healed, `5 B` rejected); `B6` Freivalds `F_{2^61-1}`: `tag=0951be1901cf03ab (EXACT)`.
- `XVM-V6-DGX-SPARK: ALL CHECKS PASS`.

`bash tests/osfs_lazy_test.sh` on `aarch64` (`libxenofs.so`, `lazy_shmem_delta_kib=0`): **30 ✅ / 0 ❌**
(LD_PRELOAD lazy mmap bit-exact, XNF2 shift 0/1, XN2G, corrupt chunk EIO/SIGBUS, `XENO-PTE` `4.6×`, `XENO-LAZARUS` `1.03 ms` MITM, `O_TMPFILE` `XENO_OS_BACKING_DIR`, `SPEAR-SAR` `XENO_OS_HOTSET=3`).

*(Prior 2026-12-24 run: `4096²` `XBT1 199.8` / `TCQ8 425.8 eff-GB/s`, `8192²` `XBT1 209.4` / `TCQ8 432.9 eff-GB/s`, lazy `28/0`.)*
