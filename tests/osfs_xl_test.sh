#!/usr/bin/env bash
# osfs_xl_test.sh — Execute a genuine XL-compiled BF16 kernel inside XENO-OS
# (stdio + PROT_NONE/SIGSEGV lazy mmap over a deleted 8 MiB BF16 XNF2 weight file).
set -euo pipefail
[ -d osfs ] || cd "$(dirname "$0")/.."
ROOT="$PWD"
TD=$(mktemp -d)
trap 'rm -rf "$TD"' EXIT

XP="$ROOT/osfs/libxenofs.so"
PK="$ROOT/osfs/xenofs_pack"
HOST="$TD/xl_xenos_host"

echo "== build XENO-OS + XL host =="
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native"
else
    ARCH_FLAGS="-O2 -mavx2 -mbmi2 -mfma"
fi
gcc $ARCH_FLAGS -fopenmp -shared -fPIC osfs/libxenofs.c -o "$XP" -ldl -lm
gcc $ARCH_FLAGS -fopenmp osfs/xenofs_pack.c -o "$PK" -lm
gcc -O2 -Wall -Wextra -I osfs/xl_bridge osfs/xl_bridge/xl_xenos_host.c osfs/xl_bridge/xl_bf16_kernel.c -o "$HOST" -lm

echo "== generate 8 MiB Gaussian BF16 tensor (16 XL tiles) =="
python3 - "$TD/weights_bf16.bin" <<'EOF'
import math, struct, sys
st = 1337
def rnd():
    global st
    st ^= (st << 13) & 0xFFFFFFFF; st ^= (st >> 17); st ^= (st << 5) & 0xFFFFFFFF
    return st
def grn():
    u = (rnd() + 1) / 4294967296.0; v = (rnd() + 1) / 4294967296.0
    return math.sqrt(-2.0 * math.log(u)) * math.cos(6.28318530718 * v)
n = 16 * 256 * 1024  # 4,194,304 uint16 = 8 MiB
d = bytearray(n * 2)
for i in range(n):
    u = struct.unpack('<I', struct.pack('<f', grn() * 0.02))[0]
    w = ((u + (rnd() & 1)) >> 16) & 0xFFFF
    d[2 * i] = w & 0xFF
    d[2 * i + 1] = w >> 8
open(sys.argv[1], 'wb').write(d)
EOF

RAW_STDIO=$("$HOST" "$TD/weights_bf16.bin")
RAW_MMAP=$("$HOST" "$TD/weights_bf16.bin" --mmap)
echo "  raw stdio : $RAW_STDIO"

"$PK" "$TD/weights_bf16.bin" "$TD/weights_bf16.bin.xeno" -v7
rm "$TD/weights_bf16.bin"

EAGER_STDIO=$(XENO_OS_LAZY=0 LD_PRELOAD="$XP" "$HOST" "$TD/weights_bf16.bin")
LAZY_STDIO=$(XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=1 LD_PRELOAD="$XP" "$HOST" "$TD/weights_bf16.bin")
LAZY_MMAP=$(XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=1 LD_PRELOAD="$XP" "$HOST" "$TD/weights_bf16.bin" --mmap)

echo "  eager     : $EAGER_STDIO"
echo "  lazy stdio: $LAZY_STDIO"
echo "  lazy mmap : $LAZY_MMAP"

[ "$RAW_STDIO" = "$EAGER_STDIO" ] || { echo "MISMATCH eager stdio"; exit 1; }
[ "$RAW_STDIO" = "$LAZY_STDIO" ]  || { echo "MISMATCH lazy stdio"; exit 1; }
[ "$RAW_MMAP" = "$LAZY_MMAP" ]  || { echo "MISMATCH lazy mmap"; exit 1; }

echo "PASS: XL kernel executed bit-identically over XENO-OS (eager + lazy stdio + lazy mmap)"
