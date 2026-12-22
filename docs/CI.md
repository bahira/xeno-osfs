# CI Proof & Verbatim Outputs (`bahira/xeno-osfs`)

> **Latest verified green run (2026-12-22):** commit **`015c7aa`** (`main`, `XVM v1–v5` taxonomy update) — `XENO-OS CI` **[#50963217272](https://github.com/bahira/xeno-osfs/actions/runs/50963217272)** (`linux` + `windows` PASS), `Shift-Left Gate` **[#50963217600](https://github.com/bahira/xeno-osfs/actions/runs/50963217600)** PASS.

Every measurement and output block below comes verbatim from GitHub Actions run **[#49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739)** on commit **`57f3366`** (`main`).

| Job | Runner | Result | Link |
|---|---|---|---|
| `linux` | `ubuntu-latest` (`x86_64`) | `success` | [Run 49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) |
| `windows` | `windows-latest` (`MSYS2 UCRT64`) | `success` | [Run 49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) |

---

## Linux Job Output (`ubuntu-latest`)

### 1. Assembly vs C Intrinsics (`osfs/asm/test_v7_dec.c`)
```text
asm v7 : 5.9 GB/s   C intrinsics : 6.3 GB/s   BIT-EXACT ✅
```

### 2. VFS v2 & v3 Lazy Suites (`osfs_test.sh`, `osfs_lazy_test.sh`, `osfs_xl_test.sh`)
```text
XENO-OS v2 VFS suite: 17/17 bit-exact (replayed in forced lazy mode with 1 MiB window)
XN2G : 128 Mio virtuels -> 22975050 o ; XNF2 : 64 Mio virtuels -> 97580529 o
✅ mmap lazy shift=1 : 3000 accès aléatoires + balayage complet bit-exact (budget 1 Mio)
✅ eager OpenMP : XNF2 corrompu -> EIO (sans segfault)
PASS: XL kernel executed bit-identically over XENO-OS (eager + lazy stdio + lazy mmap)
```

### 3. `XVM` Out-of-Core Execution, Bound Pruning & Tiny-Dataset / `tiny_lm` Training (`tests/osfs_vm_test.sh`)
`36 MiB` (`37,748,736` bytes, 72 tiles) compressed `.xeno` (`XNF2`), raw `.bin` deleted, executed inside a **`2 MiB`** `XENO-OS` lazy memfd budget (`18×` overcommit):

```text
  xeno prune: XVM io=mmap mode=xl_exact virtual_bytes=37748736 tiles=72 layers=16 touched=96 skipped=96 top1=296 checksum=510.350280 out_hash=bfa993c06a5d2036 ms=54.400
  xeno fast : XVM io=mmap mode=spear_fast virtual_bytes=37748736 tiles=72 layers=16 touched=192 skipped=0 top1=296 checksum=502.312130 out_hash=f9e6d19bdacc0f89 ms=111.247
== XVM tiny-dataset training over compressed 2 MiB XENO-OS frozen backbone ==
TRAIN dataset=spiral mode=libm_silu   epochs=600 loss0=1.0085 lossN=0.0000 acc=100.0% ms=15.751 speedup=1.00x w_hash=8598997367566767
TRAIN dataset=spiral mode=xl_exact    epochs=600 loss0=1.0085 lossN=0.0000 acc=100.0% ms=15.318 speedup=1.03x w_hash=67884c72e104fb21
TRAIN dataset=spiral mode=spear_fast  epochs=600 loss0=1.0027 lossN=0.0000 acc=100.0% ms=12.592 speedup=1.25x w_hash=d7b7b176a86ef0fb
TRAIN dataset=spiral mode=spear_swish epochs=600 loss0=1.0082 lossN=0.0006 acc=100.0% ms=13.398 speedup=1.18x w_hash=0859415bd44ac8f2
TRAIN dataset=poly mode=libm_silu   epochs=600 loss0=0.3224 lossN=0.0000 acc=0.0% ms=15.395 speedup=1.00x w_hash=3252ffd845921d90
TRAIN dataset=poly mode=xl_exact    epochs=600 loss0=0.3224 lossN=0.0000 acc=0.0% ms=15.158 speedup=1.02x w_hash=f80263d41bcaf15f
TRAIN dataset=poly mode=spear_fast  epochs=600 loss0=0.3200 lossN=0.0000 acc=0.0% ms=12.479 speedup=1.23x w_hash=59fcf2a80d289337
TRAIN dataset=poly mode=spear_swish epochs=600 loss0=0.3227 lossN=0.0000 acc=0.0% ms=13.146 speedup=1.17x w_hash=c1c0842eb4200703
TRAIN dataset=tiny_lm mode=libm_silu   epochs=400 loss0=2.7734 lossN=0.0003 acc=100.0% ms=52.472 speedup=1.00x w_hash=2adcb3e517592e67
TRAIN dataset=tiny_lm mode=xl_exact    epochs=400 loss0=2.7734 lossN=0.0003 acc=100.0% ms=51.954 speedup=1.01x w_hash=f29a873b5b255acd
TRAIN dataset=tiny_lm mode=spear_fast  epochs=400 loss0=2.7779 lossN=0.0003 acc=100.0% ms=50.326 speedup=1.04x w_hash=b939183fc0e01bcb
TRAIN dataset=tiny_lm mode=spear_swish epochs=400 loss0=2.7733 lossN=0.0003 acc=100.0% ms=51.016 speedup=1.03x w_hash=0582be9959e9c011
== bench SPEAR fast-slots vs XL exact inside XVM ==
ACT silu     iters=20000 xl_exact=11.053ms spear_fast=1.188ms speedup=9.30x sink=-125.6
ACT gelu     iters=20000 xl_exact=18.626ms spear_fast=1.204ms speedup=15.47x sink=2127.2
ACT mish     iters=20000 xl_exact=54.012ms spear_fast=1.241ms speedup=43.53x sink=451.2
ACT softplus iters=20000 xl_exact=25.846ms spear_fast=1.185ms speedup=21.81x sink=21692.5
ACT sigmoid  iters=20000 xl_exact=10.025ms spear_fast=3.056ms speedup=3.28x sink=19991.9
ACT normcdf  iters=20000 xl_exact=15.443ms spear_fast=3.054ms speedup=5.06x sink=19987.8

PASS: XVM executed 36 MiB virtual MLP inside 2 MiB XENO-OS window (18x) with 0-drift parity, bound-skip, and corruption trap
```

---

## Windows Job Output (`windows-latest`, `MSYS2 UCRT64`)

```text
xvm exact: XVM io=mmap mode=xl_exact virtual_bytes=8388608 tiles=16 layers=8 touched=96 skipped=0 top1=684 checksum=-24098.495138 out_hash=bdbfd27a0508a610
xvm fast : XVM io=mmap mode=spear_fast virtual_bytes=8388608 tiles=16 layers=8 touched=96 skipped=0 top1=96 checksum=-31385.568791 out_hash=163caf2bd15e73f6
TRAIN dataset=spiral mode=libm_silu   epochs=600 loss0=1.0082 lossN=0.0000 acc=100.0% ms=29.293 speedup=1.00x w_hash=f7ba985fea4542d8
TRAIN dataset=spiral mode=xl_exact    epochs=600 loss0=1.0082 lossN=0.0000 acc=100.0% ms=12.666 speedup=2.31x w_hash=8dd0df61ffa65d93
TRAIN dataset=spiral mode=spear_fast  epochs=600 loss0=1.0022 lossN=0.0000 acc=100.0% ms=9.917 speedup=2.95x w_hash=e5bbce8334e893de
TRAIN dataset=spiral mode=spear_swish epochs=600 loss0=1.0079 lossN=0.0000 acc=100.0% ms=10.454 speedup=2.80x w_hash=1cc9566c6a102a1c
TRAIN dataset=tiny_lm mode=libm_silu   epochs=400 loss0=2.7734 lossN=0.0003 acc=100.0% ms=53.968 speedup=1.00x w_hash=a4f2ed59aa946918
TRAIN dataset=tiny_lm mode=xl_exact    epochs=400 loss0=2.7734 lossN=0.0003 acc=100.0% ms=41.304 speedup=1.31x w_hash=ab8b292c7827fb54
TRAIN dataset=tiny_lm mode=spear_fast  epochs=400 loss0=2.7778 lossN=0.0003 acc=100.0% ms=38.317 speedup=1.41x w_hash=9c7b977d29b97142
TRAIN dataset=tiny_lm mode=spear_swish epochs=400 loss0=2.7733 lossN=0.0003 acc=100.0% ms=38.488 speedup=1.40x w_hash=9e1537ee338cf331
PASS: transparent stat + read + mmap + certutil + XL/XVM-in-XENO-OS bit-exact (XN27 + XNF2)
```
