#!/bin/sh
# build.sh - build + run the userfaultfd lazy VFS test (Linux / WSL).
# From the repo root:  sh osfs/linux/build.sh [original_file] [window_mb]
set -e
cd "$(dirname "$0")/../.."          # repo root
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    CORE_FLAGS="-O3 -mcpu=native -ffp-contract=off -fopenmp -Icore"
else
    CORE_FLAGS="-O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore"
fi
echo "== building libxeno_uffd.so + test =="
gcc $CORE_FLAGS -shared -fPIC osfs/linux/xeno_uffd.c -o osfs/linux/libxeno_uffd.so -lm -lpthread
gcc $CORE_FLAGS -o osfs/linux/test_xeno_uffd osfs/linux/test_xeno_uffd.c osfs/linux/xeno_uffd.c -lm -lpthread
echo "== running test =="
./osfs/linux/test_xeno_uffd "$@"
