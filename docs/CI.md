# CI Proof & Verbatim Outputs (`bahira/xeno-osfs`)

Every measurement and output block below comes verbatim from GitHub Actions run **[#49652496530](https://github.com/bahira/xeno-osfs/actions/runs/49652496530)** on commit **`b7e306c`** (`main`).

| Job | Runner | Result | Link |
|---|---|---|---|
| `linux` | `ubuntu-latest` (`x86_64`) | `success` | [Run 49652496530](https://github.com/bahira/xeno-osfs/actions/runs/49652496530) |
| `windows` | `windows-latest` (`MSYS2 UCRT64`) | `success` | [Run 49652496530](https://github.com/bahira/xeno-osfs/actions/runs/49652496530) |

---

## Linux Job Output (`ubuntu-latest`)

### 1. Assembly vs C Intrinsics (`osfs/asm/test_v7_dec.c`)
```text
asm v7 : 6.0 GB/s   C intrinsics : 6.2 GB/s   BIT-EXACT ✅
```

### 2. VFS v2 & v3 Lazy Suites (`osfs_test.sh`, `osfs_lazy_test.sh`, `osfs_xl_test.sh`)
```text
XENO-OS v2 VFS suite: 17/17 bit-exact (replayed in forced lazy mode with 1 MiB window)
XN2G : 128 Mio virtuels -> 22975050 o ; XNF2 : 64 Mio virtuels -> 97580529 o
✅ mmap lazy shift=1 : 3000 accès aléatoires + balayage complet bit-exact (budget 1 Mio)
✅ eager OpenMP : XNF2 corrompu -> EIO (sans segfault)
PASS: XL kernel executed bit-identically over XENO-OS (eager + lazy stdio + lazy mmap)
```

### 3. `XVM` Out-of-Core Execution, Bound Pruning & Tiny-Dataset Training (`tests/osfs_vm_test.sh`)
`36 MiB` (`37,748,736` bytes, 72 tiles) compressed `.xeno` (`XNF2`), raw `.bin` deleted, executed inside a **`2 MiB`** `XENO-OS` lazy memfd budget (`18×` overcommit):

```text
  raw exact : XVM io=mmap mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=192 skipped=0 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=3.329
  raw prune : XVM io=mmap mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=96 skipped=96 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=1.651
== compress to XNF2, delete raw weights, enforce 2 MiB XENO-OS lazy memfd budget ==
  xeno stdio: XVM io=stdio mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=192 skipped=0 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=85.609
  xeno mmap : XVM io=mmap mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=192 skipped=0 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=110.235
  xeno prune: XVM io=mmap mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=96 skipped=96 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=55.279

TRAIN dataset=spiral mode=libm_silu   epochs=600 loss0=1.0085 lossN=0.0000 acc=100.0% ms=15.313 speedup=1.00x w_hash=3b93b38d79cb9a1e
TRAIN dataset=spiral mode=xl_exact    epochs=600 loss0=1.0085 lossN=0.0000 acc=100.0% ms=14.886 speedup=1.03x w_hash=67884c72e104fb21
TRAIN dataset=spiral mode=spear_fast  epochs=600 loss0=1.0027 lossN=0.0000 acc=100.0% ms=12.301 speedup=1.24x w_hash=d7b7b176a86ef0fb
TRAIN dataset=spiral mode=spear_swish epochs=600 loss0=1.0082 lossN=0.0006 acc=100.0% ms=12.927 speedup=1.18x w_hash=0859415bd44ac8f2
TRAIN dataset=poly mode=libm_silu     epochs=600 loss0=0.3224 lossN=0.0000 acc=0.0%   ms=15.465 speedup=1.00x w_hash=4bdd1acb4c8220a0
TRAIN dataset=poly mode=xl_exact      epochs=600 loss0=0.3224 lossN=0.0000 acc=0.0%   ms=14.989 speedup=1.03x w_hash=f80263d41bcaf15f
TRAIN dataset=poly mode=spear_fast    epochs=600 loss0=0.3200 lossN=0.0000 acc=0.0%   ms=12.294 speedup=1.26x w_hash=59fcf2a80d289337
TRAIN dataset=poly mode=spear_swish   epochs=600 loss0=0.3227 lossN=0.0000 acc=0.0%   ms=12.862 speedup=1.20x w_hash=c1c0842eb4200703

ACT silu     iters=20000 xl_exact=11.042ms spear_fast=1.181ms speedup=9.35x  sink=-125.6
ACT gelu     iters=20000 xl_exact=18.251ms spear_fast=1.174ms speedup=15.55x sink=2127.2
ACT mish     iters=20000 xl_exact=54.051ms spear_fast=1.176ms speedup=45.95x sink=451.2
ACT softplus iters=20000 xl_exact=25.895ms spear_fast=1.189ms speedup=21.77x sink=21692.5
ACT sigmoid  iters=20000 xl_exact=10.006ms spear_fast=3.053ms speedup=3.28x  sink=19991.9
ACT normcdf  iters=20000 xl_exact=15.390ms spear_fast=3.057ms speedup=5.03x  sink=19987.8

PASS: XVM executed 36 MiB virtual MLP inside 2 MiB XENO-OS window (18x) with 0-drift parity, bound-skip, and corruption trap
```

---

## Windows Job Output (`windows-latest`, `MSYS2 UCRT64`)

```text
xvm exact: XVM io=mmap mode=xl_exact virtual_bytes=8388608 tiles=16 layers=8 touched=96 skipped=0 top1=684 checksum=-24098.495089 out_hash=439052b961b1e1c4
TRAIN dataset=spiral mode=libm_silu   epochs=600 loss0=1.0082 lossN=0.0000 acc=100.0% ms=30.964 speedup=1.00x w_hash=2ab17568e612471f
TRAIN dataset=spiral mode=xl_exact    epochs=600 loss0=1.0082 lossN=0.0000 acc=100.0% ms=16.007 speedup=1.93x w_hash=63fa323330ac3102
TRAIN dataset=spiral mode=spear_fast  epochs=600 loss0=1.0022 lossN=0.0000 acc=100.0% ms=13.406 speedup=2.31x w_hash=ce7a04f479c58d08
TRAIN dataset=spiral mode=spear_swish epochs=600 loss0=1.0079 lossN=0.0000 acc=100.0% ms=13.828 speedup=2.24x w_hash=7073a2b59c4a620f
PASS: transparent stat + read + mmap + certutil + XL/XVM-in-XENO-OS bit-exact (XN27 + XNF2)
```
