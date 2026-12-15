# XL (`xeno-lang`) inside `XENO-OS` (`osfs`)

Proves end-to-end execution of an **XL-compiled kernel** ([`xl_bf16_kernel.xl`](xl_bf16_kernel.xl) → [`xl_bf16_kernel.c`](xl_bf16_kernel.c) via `bahira/xeno-lang/xlc.py`) operating over dense BF16 weight tiles served transparently from compressed `.xeno` (`XNF2`) containers after the raw `.bin` file is removed.

## How it works

1. [`xl_bf16_kernel.xl`](xl_bf16_kernel.xl) defines `@export fn bf16_tile_gemv(out: f32[256], w_bf16: u16[262144], x: f32[1024]) -> f64`, converting `u16` BF16 bit patterns in XL via `from_bits_f32(u32(w) << 16)`.
2. [`xl_xenos_host.c`](xl_xenos_host.c) opens/mmaps a virtual BF16 tensor file via normal libc/Win32 calls (`fopen` / `fread` or `mmap` / `CreateFileMapping`) and streams each 512 KiB tile straight into `xl_bf16_tile_gemv`.
3. Under **Linux** (`LD_PRELOAD=osfs/libxenofs.so`) or **Windows** (`xenofs.exe`), the raw uncompressed file does not exist on disk — `XENO-OS` serves it on the fly (even in bounded-memory lazy mode `XENO_OS_LAZY_MIN=0`).

## Reproduce

```bash
# Linux / WSL
bash tests/osfs_xl_test.sh

# Windows (also covered by osfs/win/test_xenofs.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File osfs\win\test_xenofs.ps1
```

If `bahira/xeno-lang` is checked out next to this repo, regenerate the C99 kernel directly from `.xl` with:

```bash
python ../xeno-lang/xlc.py osfs/xl_bridge/xl_bf16_kernel.xl -o osfs/xl_bridge/xl_bf16_kernel.c
```
