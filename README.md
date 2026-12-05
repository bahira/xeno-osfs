# XENO-OS

**Your files, compressed, and every app still reads them unchanged.**

A transparent compressed filesystem layer: an `LD_PRELOAD` shim on Linux, a
`CreateFileW` IAT hook plus launcher on Windows. The application opens
`model.bin` as usual; on disk there is only `model.bin.xn27`, and the OS-facing
layer decodes it as the app reads.

[![Code](https://img.shields.io/badge/source-this%20repository-blue)]()
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)]()
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## What is in the box

- **`libxenofs.c`** (Linux): intercepts `statx`, `openat(dirfd)`, `read`, `mmap`
  and `stdio`, so a deleted original still opens. Containers: **XNF2** (BF16 v7,
  auto-aligned) and **XN2G** (any file, chunked XN27 entropy routing).
- **`win/xenofs_win.c` + `xenofs_launcher.c`** (Windows): an IAT hook on
  `CreateFileW` plus an injected launcher, same idea without `LD_PRELOAD`.
- **`win/xeno_lazy.c`**: the lazy page store. The container is mapped, and only
  the 32 KiB page an app actually touches is decoded, into a mapped temp file.
  Private commit stays flat, so a model can be larger than RAM.
- **`asm/`**: the v7 block decoder in pure x86-64 assembly, bit-exact against the
  C path.

## Measured, not promised

- 17/17 bit-exact VFS test suite (`tests/osfs_test.sh`), SHA256 round-trips,
  and 24/24 on the lazy suite (`tests/osfs_lazy_test.sh`) here (WSL, gcc 13.3).
- Linux lazy VFS: a **4.4 GiB model decoded bit-exact on a 3.5 GiB machine**,
  bounded residency, no root (`PROT_NONE` + `SIGSEGV`).
- Windows lazy page store: only the pages requested by the reader are decoded.
- The llm.asm loader integration reads XNF2 at **1.33x** the raw disk/page-cache
  size. That is the honest cost of decoding on demand, not a free lunch.

## Honest limits

- The full lazy VFS path (`userfaultfd` / `mremap` / `procfs`) is Linux-only.
  Windows has the IAT hook and the lazy page store, not the whole VFS.
- The Windows ProjFS backend is **not implemented**: it needs administrator
  rights and `projectedfslib.h`.
- Overhead depends on access pattern; sequential reads pay decode once, random
  small reads pay per page. The project measures ratios and exactness, not a
  general-purpose filesystem benchmark.
- It is a compatibility shim, not a kernel filesystem: a statically linked app
  or a direct syscall bypasses it.

## Build (from the monorepo, where the shared core headers live)

```bash
# Linux
gcc -O3 -march=native -mavx2 -fopenmp -shared -fPIC osfs/libxenofs.c -o libxenofs.so -ldl
LD_PRELOAD=./libxenofs.so sha256sum giant_model.bf16   # original deleted, still works

# Windows (MinGW)
gcc -O2 -mavx2 -mbmi2 -mfma -shared -Icore -o xenofs.dll osfs/win/xenofs_win.c -lpsapi
gcc -O2 -o xenofs.exe osfs/win/xenofs_launcher.c
xenofs.exe python.exe -c "print(open('model.bin','rb').read()[:8])"
```

## Status

The sources are published here: `osfs/` (Linux shim, Windows hook + launcher,
lazy page store, x86-64 asm decoder), and `core/xeno_core.h`, the header-only
XENO core they build against. The XENO monorepo remains the source of truth for
the full test suite.

Verified from this tree with MinGW (i7-7660U, 2C/4T): the Windows shim
(`xenofs_win.c -lpsapi`), the launcher and the lazy page-store test all build.
The Linux shim (`libxenofs.c`) is glibc-only and is built and tested under WSL
Ubuntu in the monorepo.

Re-ran the full VFS suite against this tree (WSL Ubuntu 24.04, glibc, gcc 13.3),
using the monorepo's `tests/osfs_test.sh` unchanged: **17 ✅ / 0 ❌, exit 0**.
It builds `libxenofs.so` and `xenofs_pack` here, then checks SHA-256 after the
original is deleted, mmap/statx/openat(dirfd)/cat/concurrent readers, XNF2 and
XN2G and XN27 containers, the odd-size regression and the write passthrough.
The lazy suite (`tests/osfs_lazy_test.sh`) also passes here: **24 ✅ / 0 ❌,
exit 0** over 128 MiB virtual XN2G + 64 MiB XNF2 (bounded 8 MiB residency,
fopen/read/dd/splice/copy_file_range/sendfile/mmap paths, corrupted-chunk EIO
and the expected SIGBUS, ENOENT preserved).
Two benign messages appear in the log: an inline Python snippet raising
`NameError: sys` and a missing `xeno` CLI for the XN27 test; the corresponding
checks still pass.

## License

MIT.
