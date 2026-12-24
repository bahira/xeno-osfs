# XVM / VM Taxonomy in the `bahira` Ecosystem

The acronym **`XVM`** currently refers to **six distinct implementations** across the `bahira` repositories, plus three adjacent VM/bare-metal projects. This document clarifies each entity's actual scope, implementation, and limits.

| # | Name / Repository | Actual Mechanism | Primary Source |
| :- | :--- | :--- | :--- |
| 1 | **`xeno-browser` (`XVM v1`)** | Python `zlib`-compressed JSON page arena (`2 MiB` decompressed window + optional backing cap) + append-only `mmap` vault + C99 layout/adblock helpers | `bahira/xeno-browser`: `xvm_arena.py`, `xvm_mmap_vault.py`, `kernels/xl_html_shield.c` |
| 2 | **`bahira/xeno/tools` (`XVM v2`)** | Dashboard event arena (`XVMEventArena`: `zlib` slabs + `SHA-256` verify + `xl_xvm_pick_victim`, optional `max_backing_bytes`) | `bahira/xeno`: `tools/xvm_dashboard_core.py`, `tools/kernels/dashboard_xl_runtime.c` |
| 3 | **`xeno-osfs` (`libxenofs.c` = `XVM v3`)** | Transparent compressed VFS (`LD_PRELOAD` `PROT_NONE`/`SIGSEGV` + `FALLOC_FL_PUNCH_HOLE` FIFO/LFU/aging-LFU memfd window on Linux; Win32 IAT on Windows). Described as "XVM (XENO Virtual Memory)" in `bahira/xeno/docs/data/ecosystem_status.json:24`. **Source of truth for `core/xeno_core.h` and `osfs/libxenofs.c` is `bahira/xeno`.** | `osfs/libxenofs.c`, `osfs/win/xenofs_win.c`, `core/xeno_core.h` |
| 4 | **`xeno-osfs/osfs/vm/` (`XVM v4`)** | Bytecode tensor VM (8 opcodes: `NOP`, `RMSNORM`, `GEMV_BF16`, `ACT`, `SWIGLU`, `ADD`, `SOFTMAX_ARGMAX`, `HALT`) executing XL-compiled C99 kernels over `.xeno` BF16 banks via `XENO-OS`. Present **only** in `bahira/xeno-osfs`. | `osfs/vm/{xvm.h,xvm.c,xvm_cli.c,xvm_kernels.c}` |
| 5 | **`xeno-lang` (`XVM v5`)** | Persistent Mode checkpoint arena (`XVMPersistentArena`: `zlib` cold slabs + `SHA-256` verified restore + bounded hot RAM + XL-compiled `xl_persistent_xvm_arena_evict_i32` aging-utility eviction protecting pinned champions) for deadline-driven optimization runs. | `bahira/xeno-lang`: `tests/persistent_engine.xl`, `tools/persistent_runner.py` |
| 6 | **`xeno-osfs/osfs/vm/` (`XVM v6 + XVM-CERT`)** | Zero-unpack compressed weight banks (`XV6B`: `XBT1` lossless `0.0` drift + `TCQ8` `2.375 bpp` trellis) + `SuperPage` bound-skip + Lean 4 Bernstein `--mode cert` + blind dual-CRC `Lazarus-ECC` 1..4 B burst healing + SHA-256 Merkle & Freivalds `F_{2^61-1}` receipt (`pack-v6` / `run-v6`). | `osfs/vm/xvm_v6_cert.h`, `tests/test_xvm_v6_cert.c` |

## Related Projects (Not "XVM")

- **`bahira/SpearVM` (`SPUR-64`)**: SIMD math/NN library plus a register-based bytecode VM and W^X x86-64 JIT compiler (`src/spur_posix.c`).
- **`bahira/kernel-forge`**: Stack-based bytecode VM (`float64`, `Fraction`, interval arithmetic) with Bernstein polynomial error certificates for transcendental approximations.
- **`bahira/xeno-kernel`**: Bare-metal x86-64 UEFI kernel (no OS/libc) running *inside* QEMU+OVMF — not a virtual machine itself.

## Sync Ownership

- **`bahira/xeno`** is the canonical upstream for `core/xeno_core.h` and `osfs/libxenofs.c` (plus synced copies of `osfs/{asm,linux,win,xenofs_pack.c,xl_bridge}`).
- **`bahira/xeno-osfs`** mirrors those files and additionally hosts `osfs/vm/` (`XVM v4`).
