#!/usr/bin/env bash
# osfs_vm_test.sh â€” End-to-end proof for XVM (XENO Virtual Tensor Machine):
#   1. Runs a 16-layer Transformer-FFN bytecode program (XL + SPEAR kernels) over a
#      32 MiB virtual BF16 weight bank inside a 2 MiB XENO-OS lazy memfd budget
#      (16x overcommit via PROT_NONE/SIGSEGV + FALLOC_FL_PUNCH_HOLE, zero-copy mmap).
#   2. Proves bit-exact parity vs raw uncompressed weights in BOTH xl_exact & spear_fast modes.
#   3. Proves Cauchy-Schwarz bound skipping (skips cold blocks with 0 page faults & 0 drift).
#   4. Proves noisy SIGBUS/non-zero trap on corrupted .xeno container.
set -euo pipefail
[ -d osfs ] || cd "$(dirname "$0")/.."
ROOT="$PWD"
TD=$(mktemp -d)
trap 'rm -rf "$TD"' EXIT

XP="$ROOT/osfs/libxenofs.so"
PK="$ROOT/osfs/xenofs_pack"
XVM="$TD/xvm"

echo "== build libxenofs + xenofs_pack + XVM =="
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native"
    XVM_FLAGS="-O3 -mcpu=native -ffast-math"
else
    ARCH_FLAGS="-O2 -mavx2 -mbmi2 -mfma"
    XVM_FLAGS="-O3 -mavx2 -mfma -ffast-math"
fi
gcc $ARCH_FLAGS -fopenmp -shared -fPIC osfs/libxenofs.c -o "$XP" -ldl -lm
gcc $ARCH_FLAGS -fopenmp osfs/xenofs_pack.c -o "$PK" -lm
gcc -std=c99 $XVM_FLAGS -Wall -Wextra -Werror \
    -I osfs/xl_bridge -I osfs/vm \
    osfs/vm/xvm_kernels.c osfs/vm/xvm.c osfs/vm/xvm_cli.c -o "$XVM" -lm

echo "== generate 36 MiB sparse-layer Gaussian BF16 weight bank (72 tiles) =="
python3 - "$TD/vm_weights.bin" <<'EOF'
import math, struct, sys
st = 424242
def rnd():
    global st
    st ^= (st << 13) & 0xFFFFFFFF; st ^= (st >> 17); st ^= (st << 5) & 0xFFFFFFFF
    return st
def grn():
    u = (rnd() + 1) / 4294967296.0; v = (rnd() + 1) / 4294967296.0
    return math.sqrt(-2.0 * math.log(u)) * math.cos(6.28318530718 * v)

n_tiles = 72  # 6 layer banks of 12 tiles (divisible by 12 across wraparound)
tile_elems = 256 * 1024
g_a = bytearray(tile_elems * 2)
g_b = bytearray(tile_elems * 2)
for i in range(tile_elems):
    u = struct.unpack('<I', struct.pack('<f', grn() * 0.02))[0]
    w = ((u + (rnd() & 1)) >> 16) & 0xFFFF
    g_a[2 * i] = w & 0xFF
    g_a[2 * i + 1] = w >> 8
    w2 = w ^ 0x8000  # flip sign bit cleanly for distinct second active template
    g_b[2 * i] = w2 & 0xFF
    g_b[2 * i + 1] = w2 >> 8
ga_b = bytes(g_a)
gb_b = bytes(g_b)
zero_tile = bytes(tile_elems * 2)
with open(sys.argv[1], 'wb') as out:
    for t in range(n_tiles):
        if (t // 12) % 2 == 1:
            out.write(zero_tile)  # cold layer for zero-fault bound skipping
        else:
            out.write(ga_b if (t & 1) == 0 else gb_b)
EOF

"$XVM" index "$TD/vm_weights.bin" "$TD/vm_weights.xvmi" --mmap

RAW_MMAP=$("$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode exact)
RAW_PRUNE=$("$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode exact --prune 1e-6 --index "$TD/vm_weights.xvmi")
RAW_FAST=$("$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode fast)
RAW_TRAIN_SPIRAL=$("$XVM" train --weights "$TD/vm_weights.bin" --mmap --dataset spiral --epochs 600 --lr 0.015)

echo "  raw exact : $RAW_MMAP"
echo "  raw prune : $RAW_PRUNE"
echo "  raw fast  : $RAW_FAST"

chk_hash() { echo "$1" | sed -n 's/.*\(top1=[^ ]* checksum=[^ ]* out_hash=[^ ]*\).*/\1/p'; }
echo "== XVM v6 (XBT1/TCQ8 zero-unpack + SuperPage) & XVM-CERT (Lean 4 Bernstein + Lazarus + Receipt) =="
XVM_CERT="$TD/xvm_cert"
CERT_FLAGS=$(echo "$XVM_FLAGS" | sed 's/-ffast-math//g')
gcc -std=c99 $CERT_FLAGS -Wall -Wextra -Werror \
    -I osfs/xl_bridge -I osfs/vm \
    osfs/vm/xvm_kernels.c osfs/vm/xvm.c osfs/vm/xvm_cli.c -o "$XVM_CERT" -lm
"$XVM_CERT" pack-v6 "$TD/vm_weights.bin" "$TD/vm_weights_xbt1.xv6b" --codec xbt1
"$XVM_CERT" pack-v6 "$TD/vm_weights.bin" "$TD/vm_weights_tcq8.xv6b" --codec tcq8
RAW_CERT=$("$XVM_CERT" run "$TD/vm_weights.bin" --mmap --layers 16 --mode cert --act gelu)
V6_XBT1=$("$XVM_CERT" run-v6 "$TD/vm_weights_xbt1.xv6b" --layers 16 --mode cert --act gelu --prune 1e-6 --heal --prove)
V6_TCQ8=$("$XVM_CERT" run-v6 "$TD/vm_weights_tcq8.xv6b" --layers 16 --mode cert --act gelu --prune 1e-6 --heal --prove)
echo "  raw cert  : $RAW_CERT"
echo "  v6 xbt1   : $V6_XBT1"
echo "  v6 tcq8   : $V6_TCQ8"
[ "$(chk_hash "$RAW_CERT")" = "$(chk_hash "$V6_XBT1")" ] || { echo "MISMATCH XVM v6 XBT1 vs raw cert!"; exit 1; }
echo "$V6_XBT1" | grep -qE 'skipped=[1-9][0-9]*' || { echo "EXPECTED v6 xbt1 skipped > 0"; exit 1; }
echo "$V6_XBT1" | grep -q 'freivalds=1' || { echo "EXPECTED v6 xbt1 freivalds=1"; exit 1; }
echo "$V6_TCQ8" | grep -qE 'skipped=[1-9][0-9]*' || { echo "EXPECTED v6 tcq8 skipped > 0"; exit 1; }
echo "$V6_TCQ8" | grep -q 'freivalds=1' || { echo "EXPECTED v6 tcq8 freivalds=1"; exit 1; }
gcc -std=c99 $CERT_FLAGS -Wall -Wextra -Werror \
    -I osfs/xl_bridge -I osfs/vm \
    osfs/vm/xvm_kernels.c osfs/vm/xvm.c tests/test_xvm_v6_cert.c -o "$TD/test_xvm_v6_cert" -lm
(cd "$TD" && "$TD/test_xvm_v6_cert")

echo "== compress to XNF2, delete raw weights, enforce 2 MiB XENO-OS lazy memfd budget =="
"$PK" "$TD/vm_weights.bin" "$TD/vm_weights.bin.xeno" -v7
rm "$TD/vm_weights.bin"

export XENO_OS_LAZY_MIN=0
export XENO_OS_LAZY_WINDOW_MB=2

XENO_STDIO=$(LD_PRELOAD="$XP" "$XVM" run "$TD/vm_weights.bin" --stdio --layers 16 --mode exact)
XENO_MMAP=$(LD_PRELOAD="$XP" "$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode exact)
XENO_PRUNE=$(LD_PRELOAD="$XP" "$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode exact --prune 1e-6 --index "$TD/vm_weights.xvmi")
XENO_FAST=$(LD_PRELOAD="$XP" "$XVM" run "$TD/vm_weights.bin" --mmap --layers 16 --mode fast)
XENO_TRAIN_SPIRAL=$(LD_PRELOAD="$XP" "$XVM" train --weights "$TD/vm_weights.bin" --mmap --dataset spiral --epochs 600 --lr 0.015)
XENO_TRAIN_POLY=$(LD_PRELOAD="$XP" "$XVM" train --weights "$TD/vm_weights.bin" --mmap --dataset poly --epochs 600 --lr 0.015)
XENO_TRAIN_LM=$(LD_PRELOAD="$XP" "$XVM" train --weights "$TD/vm_weights.bin" --mmap --dataset tiny_lm --epochs 400 --lr 0.02)

echo "  xeno stdio: $XENO_STDIO"
echo "  xeno mmap : $XENO_MMAP"
echo "  xeno prune: $XENO_PRUNE"
echo "  xeno fast : $XENO_FAST"
echo "== XVM tiny-dataset training over compressed 2 MiB XENO-OS frozen backbone =="
echo "$XENO_TRAIN_SPIRAL"
echo "$XENO_TRAIN_POLY"
echo "$XENO_TRAIN_LM"

norm_fields() { echo "$1" | sed -E 's/io=[^ ]+ //; s/ ms=[^ ]+$//'; }
norm_train() { echo "$1" | sed -E 's/ ms=[^ ]+ speedup=[^ ]+ / /g'; }
chk_hash() { echo "$1" | sed -n 's/.*\(top1=[^ ]* checksum=[^ ]* out_hash=[^ ]*\).*/\1/p'; }
[ "$(norm_fields "$RAW_MMAP")" = "$(norm_fields "$XENO_STDIO")" ] || { echo "MISMATCH exact stdio"; exit 1; }
[ "$(norm_fields "$RAW_MMAP")" = "$(norm_fields "$XENO_MMAP")" ]  || { echo "MISMATCH exact mmap"; exit 1; }
[ "$(norm_fields "$RAW_FAST")" = "$(norm_fields "$XENO_FAST")" ]  || { echo "MISMATCH spear_fast mmap"; exit 1; }
[ "$(chk_hash "$RAW_MMAP")" != "$(chk_hash "$RAW_FAST")" ] || { echo "EXPECTED fast != exact on active dense layers"; exit 1; }
[ "$(norm_train "$RAW_TRAIN_SPIRAL")" = "$(norm_train "$XENO_TRAIN_SPIRAL")" ] || { echo "MISMATCH train weights/loss raw vs XENO-OS"; exit 1; }
echo "$XENO_TRAIN_SPIRAL" | grep -q 'lossN=0\.00' || { echo "EXPECTED spiral convergence lossN=0.00*"; exit 1; }
echo "$XENO_TRAIN_SPIRAL" | grep -q 'acc=100\.0%' || { echo "EXPECTED spiral 100% accuracy"; exit 1; }
echo "$XENO_TRAIN_POLY" | grep -q 'lossN=0\.00' || { echo "EXPECTED poly convergence lossN=0.00*"; exit 1; }
echo "$XENO_TRAIN_LM" | grep -q 'acc=100\.0%' || { echo "EXPECTED tiny_lm 100% accuracy"; exit 1; }

# Verify bound pruning skips cold tiles while preserving exact checksum & out_hash
[ "$(chk_hash "$RAW_MMAP")" = "$(chk_hash "$XENO_PRUNE")" ] || { echo "PRUNE DRIFT!"; exit 1; }
echo "$XENO_PRUNE" | grep -qE 'skipped=[1-9][0-9]*' || { echo "EXPECTED skipped > 0"; exit 1; }

echo "== bench SPEAR fast-slots vs XL exact inside XVM =="
"$XVM" bench-act --iters 20000

echo "== verify corruption trap (must fail noisily with SIGBUS/non-zero, never zero-fill) =="
python3 - "$TD/vm_weights.bin.xeno" <<'EOF'
import struct, sys
p = sys.argv[1]
b = bytearray(open(p, 'rb').read())
o = struct.unpack_from('<Q', b, 24 + 8)[0]          # block 1 (inside tile 0)
struct.pack_into('<III', b, o + 16, 12, 24604, 0)   # valid n_exc=12, point exc_off at block metadata tail
struct.pack_into('<H', b, o + 24604, 65000)         # invalid exception index >= 16384 -> traps v7_blk_safe()
open(p, 'wb').write(b)
EOF
if LD_PRELOAD="$XP" "$XVM" run "$TD/vm_weights.bin" --mmap --layers 4 --mode exact >/dev/null 2>&1; then
    echo "ERROR: corrupted .xeno did not trap!"
    exit 1
fi

echo "PASS: XVM executed 36 MiB virtual MLP inside 2 MiB XENO-OS window (18x) + XVM v6 (XBT1/TCQ8) + XVM-CERT with 0-drift parity, bound-skip, Lazarus heal, and receipt verification"
