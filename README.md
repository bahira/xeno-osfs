<div align="center">

# `xeno-osfs` (`XENO-OS`)

**Transparent Compressed Virtual Filesystem for AI Weights & Large Binary Containers (`Linux` & `Windows`)**

[![XENO-OS CI](https://github.com/bahira/xeno-osfs/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-osfs/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Platform-Linux%20LD__PRELOAD%20%7C%20Windows%20IAT-58a6ff)](#architecture)
[![VFS Suites](https://img.shields.io/badge/Verified-17%2F17%20v2%20%2B%2025%2F25%20Lazy%20%2B%20XL%20%2B%20XVM-3fb950)](#verified-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[XENO Core (`bahira/xeno`)](https://github.com/bahira/xeno)** · **[Interactive Hub](https://bahira.github.io/xeno/)** · **[XL Compiler (`bahira/xeno-lang`)](https://github.com/bahira/xeno-lang)** · **[XVM VM (`osfs/vm/`)](osfs/vm/README.md)** · **[CI Outputs (`docs/CI.md`)](docs/CI.md)** · **[Honest Limits](#honest-limits)**

<br/>

<img src="docs/dashboard.svg" alt="bahira/xeno-osfs Verified Telemetry Dashboard" width="900"/>

</div>

**Your model files stay compressed on disk, and unchanged applications read, `stat`, and `mmap` them bit-for-bit.**

On **Linux**, `osfs/libxenofs.so` (`LD_PRELOAD`) intercepts `open`/`openat`/`statx`/`read`/`pread`/`fopen` (`fopencookie`)/`splice`/`sendfile`/`copy_file_range` and `mmap` (`PROT_NONE` + `SIGSEGV`, without `root`). On **Windows**, `osfs/xenofs.dll` + `xenofs.exe` hook Win32 IAT entries (`CreateFileW/A`, `GetFileAttributesW/A/Ex`, `CreateFileMappingW/A`, `ReadFile`, `CloseHandle`). Both layers share [`core/xeno_core.h`](core/xeno_core.h) (`memcmp == 0`).

---

## Quickstart

### Linux (`LD_PRELOAD` + Bounded Lazy Mode)

```bash
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared -fPIC osfs/libxenofs.c -o osfs/libxenofs.so -ldl
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp osfs/xenofs_pack.c -o osfs/xenofs_pack -lm

./osfs/xenofs_pack model.bf16 model.bf16.xeno && rm model.bf16
LD_PRELOAD=./osfs/libxenofs.so sha256sum model.bf16      # works seamlessly after rm
```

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

| Component | Role |
| :--- | :--- |
| [`osfs/libxenofs.c`](osfs/libxenofs.c) | Linux `LD_PRELOAD` VFS (`XNFS`, `XNF2`, `XN2G`, `XN27`): bounded FIFO memfd eviction (`FALLOC_FL_PUNCH_HOLE`), `PROT_NONE`/`SIGSEGV` fault decode, `v7_blk_safe()` + `sigsetjmp` corruption guards (`EIO`/`SIGBUS`) on both lazy and eager OpenMP paths |
| [`osfs/linux/xeno_uffd.c`](osfs/linux/xeno_uffd.c) | Linux `userfaultfd` lazy VFS for `XLP1` containers (shared byte-for-byte with Windows [`osfs/win/xeno_lazy.c`](osfs/win/xeno_lazy.c); see [RESULTS.md](osfs/linux/RESULTS.md)) |
| [`osfs/win/xenofs_win.c`](osfs/win/xenofs_win.c) + [`xenofs_launcher.c`](osfs/win/xenofs_launcher.c) | Windows DLL + launcher hooking `CreateFileW/A` (`FILE_READ_ATTRIBUTES` supported), `GetFileAttributesW/A/Ex`, `CreateFileMappingW/A` (`mmap.mmap`), `ReadFile`, and `CloseHandle` (CFG-enabled) |
| [`osfs/xenofs_pack.c`](osfs/xenofs_pack.c) | Auto-aligning (`shift 0/1`) `XNF2` v7 BF16 + `XN2G` 2 MiB chunk packer |
| [`osfs/asm/`](osfs/asm/) | Pure x86-64 `AVX2` v7 block decoders (`GAS` + `NASM`), bit-exact vs C (`~10.8 GB/s`) |
| [`osfs/xl_bridge/`](osfs/xl_bridge/README.md) | `XL` (`xeno-lang`) BF16 kernel executed zero-copy over compressed `.xeno` files (`Linux` & `Windows`) |
| [`osfs/vm/`](osfs/vm/README.md) | **`XVM`** bytecode tensor VM & `xvm train` uniting `XENO-OS` lazy paging, `XL` SIMD kernels, bound tile-skip, and `SPEAR` fast-slots |

---

## Verified Results

| Suite / Benchmark | Measured Output | Environment |
| :--- | :--- | :--- |
| **`tests/osfs_test.sh` (v2 + lazy forced)** | **`17 / 17 ✅` (`0` fails)**: GGUF BF16, raw BF16, `XN2G`, `XN27`, `statx`, `mmap`, `openat(dirfd)`, odd-aligned `XNF2`, 4 concurrent readers | Ubuntu CI + WSL `XenoUbuntu` |
| **`tests/osfs_lazy_test.sh` (v3)** | **`25 / 25 ✅` (`0` fails)**: `128 MiB` `XN2G` + `64 MiB` `XNF2` capped at **`8 MiB`** peak memfd, `PROT_NONE`+`SIGSEGV` `shift=1`, `fopencookie`, `splice`/`sendfile`/`copy_file_range`, corrupted `XN2G` & OpenMP eager `XNF2` → **`EIO`** / **`SIGBUS`** (`0` crashes) | Ubuntu CI + WSL `XenoUbuntu` |
| **`BIG=1` > RAM VFS** | **`4.4 GiB`** virtual `XNF2` scanned via `mmap` bit-exactly on **`3.5 GiB`** RAM host (`8 MiB` memfd cap); **`338 MB/s`** dense / **`1.7 GB/s`** sparse single-thread | WSL Sandbox |
| **`tests/osfs_xl_test.sh` (`XL` in `XENO-OS`)** | `8 MiB` Gaussian BF16 (`16` tiles, `6.30 MB` `XNF2` = `75.13%`): `checksum=207.618113`, `out_hash=d60edc306db440b5` — **exact match** across raw, eager, lazy stdio, and lazy `mmap` | WSL `XenoUbuntu` + Windows `MinGW` |
| **`osfs/win/test_xenofs.ps1` (Windows)** | **`PASS`**: `os.path.exists`, `os.stat().st_size`, `mmap.mmap`, `certutil -hashfile`, `XL-in-XENO-OS`, and `XVM` (`spiral` **`2.95×`** `100%`, `tiny_lm` **`1.41×`** `100%`) bit-exact | [CI #49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) (`windows-latest`) |
| **`tests/osfs_vm_test.sh` (`XVM` Linux)** | **`36 MiB`** virtual BF16 inside **`2 MiB`** window (**`18×`**) bit-exact (`out_hash=bfa993c06a5d2036`); bound-skip **`96/192` tiles** (`0` drift); `ACT` **`3.28×–43.53×`**; `xvm train` **`100.0%` Spiral (`1.25×`) + `100.0%` `tiny_lm` (`1.04×`, loss `2.7734→0.0003`)** | [CI #49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) (`ubuntu-latest`) |
| **`llama.cpp` under `XVM` (real model)** | `llama-perplexity` through the lazy VFS: PPL **`5273.5090` == plain** and `XENO-B243` **`5246.3676` == non-XVM** (exact); `smaps` peak **`1 376 288 kB` = `1 346 752 kB` anonymous + `29 536 kB` file-backed** - the model mapping stays inside the window; pure-mmap load **`34 MiB` vs `808 MiB`** eager (`sha256` identical) | [CI #50578067834](https://github.com/bahira/xeno/actions/runs/50578067834) (`ubuntu-latest`) |

Full verbatim GitHub Actions outputs (Linux & Windows runners) are snapshotted in [`docs/CI.md`](docs/CI.md).

---

## Honest Limits

- **Not a kernel filesystem:** Applications compiled with `-static` or issuing raw syscalls directly (e.g., bare-metal `llm.asm`) bypass `LD_PRELOAD` and Win32 IAT hooks ([`docs/XENO_OS_llm_asm.md`](https://github.com/bahira/xeno/blob/main/docs/XENO_OS_llm_asm.md)).
- **Windows vs Linux residency model:** Only Linux (`libxenofs.so`) implements bounded FIFO `FALLOC_FL_PUNCH_HOLE` + `PROT_NONE`/`SIGSEGV` eviction; Windows lazily decodes `XNF2` blocks on `ReadFile` and materializes on `CreateFileMapping` (`ProjFS` is unimplemented because it requires admin rights).
- **Random-access overhead:** Sequential scans decode each block once (`338 MB/s`–`1.7 GB/s`); uncached random small reads re-decode `32 KiB` (`XNF2`) or `2 MiB` (`XN2G`) units per miss.
- **`fileno()` on lazy stdio:** `fileno()` is interposed and returns the underlying `memfd` (the fd is a real file-backed descriptor), so consumers that call `posix_fadvise(fileno(f))` then `mmap(fileno(f))` work - `llama.cpp` does exactly this. stdio reads still go through the `fopencookie` path rather than the fd itself.
- **Writable `mmap` (`PROT_WRITE`):** Forces eager materialization on Linux.

---

## License

Released under the **[MIT License](LICENSE)** · Part of **[`bahira/xeno`](https://github.com/bahira/xeno)** · Support via **[Ko-fi (`ko-fi.com/bahira`)](https://ko-fi.com/bahira)**.
