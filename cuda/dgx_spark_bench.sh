#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# nvcc lives in /usr/local/cuda/bin, which is often not on login PATH on DGX Spark.
if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-13/bin /usr/local/cuda-13.0/bin /usr/local/cuda-12/bin; do
        if [ -x "$d/nvcc" ]; then
            export PATH="$d:$PATH"
            break
        fi
    done
fi

echo "=== DGX Spark / T4 CUDA Bench: XVM v6 + XVM-CERT ==="
echo "Host: $(uname -m) | $(uname -sr)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
else
    CC=""
fi
nvcc --version | head -n4

echo "[1/2] XVM v6 zero-alloc hardening + streaming prefix inspector..."
TD="$(mktemp -d)"
gcc -std=c99 -O3 -Wall -Wextra -Werror -DXVM_TEST_WRAP_ALLOC \
    -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc \
    -I ../osfs/vm ../tests/test_xvm_v6_hardening.c -o "$TD/test_xvm_v6_hardening" -lm
(cd "$TD" && "$TD/test_xvm_v6_hardening" --receipt /tmp/xvm_v6_hardening_hw_receipt.json)
rm -rf "$TD"

echo "[2/2] xvm_v6_dgx_spark.cu (cc=${CC:-fallback})..."
BIN="/tmp/xvm_v6_dgx_spark"
if nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra xvm_v6_dgx_spark.cu -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=native"
elif [ -n "$CC" ] && nvcc -O3 -std=c++17 -arch="sm_${CC}" -Xcompiler -Wall,-Wextra xvm_v6_dgx_spark.cu -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=sm_${CC}"
else
    echo "Fallback: compiling with PTX compute_90 forward-compat"
    nvcc -O3 -std=c++17 -gencode arch=compute_90,code=compute_90 -Xcompiler -Wall,-Wextra xvm_v6_dgx_spark.cu -o "$BIN"
fi
"$BIN"
