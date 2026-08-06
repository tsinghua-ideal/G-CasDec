#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

NPROCS=${NPROCS:-$(nproc)}
FASTLANES_GPU_JOBS=${FASTLANES_GPU_JOBS:-$NPROCS}
NVCOMP_JOBS=${NVCOMP_JOBS:-1}
OURS_JOBS=${OURS_JOBS:-3}

# Ours compression uses OpenMP for parallelism. Set OMP_NUM_THREADS to control the number of threads used for compression.
export OMP_NUM_THREADS="$NPROCS"

./scripts/foreach.py -j "$FASTLANES_GPU_JOBS" -- public_bi ./scripts/fastlanes_gpu/compress.sh
./scripts/foreach.py -j "$NVCOMP_JOBS" -- public_bi ./scripts/nvcomp/compress.sh
./scripts/foreach.py -j "$FASTLANES_GPU_JOBS" -- public_bi ./scripts/tile_based/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours_nofusion/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours_nobufreuse/compress.sh

./scripts/foreach.py --type float -- public_bi ./scripts/galp/compress.sh
./scripts/foreach.py --type float -j "$OURS_JOBS" -- public_bi ./scripts/ours_float/compress.sh

lo_orderdate=$(./scripts/ssb/dir.sh lo orderdate)
lo_discount=$(./scripts/ssb/dir.sh lo discount)
lo_quantity=$(./scripts/ssb/dir.sh lo quantity)
lo_partkey=$(./scripts/ssb/dir.sh lo partkey)
lo_suppkey=$(./scripts/ssb/dir.sh lo suppkey)
lo_custkey=$(./scripts/ssb/dir.sh lo custkey)
lo_supplycost=$(./scripts/ssb/dir.sh lo supplycost)

./scripts/ours/compress.sh "$lo_orderdate"
./scripts/ours/compress.sh "$lo_discount"
./scripts/ours/compress.sh "$lo_quantity"
./scripts/ours/compress.sh "$lo_partkey"
./scripts/ours/compress.sh "$lo_suppkey"
./scripts/ours/compress.sh "$lo_custkey"
./scripts/ours/compress.sh "$lo_supplycost"

./scripts/fastlanes_gpu/compress.sh "$lo_orderdate"
./scripts/tile_based/compress.sh "$lo_orderdate"
./scripts/ours_novarlen/compress.sh "$lo_orderdate"
./scripts/ours_nofusion/compress.sh "$lo_orderdate"
./scripts/ours_nobufreuse/compress.sh "$lo_orderdate"

./scripts/fastlanes_gpu/compress.sh "$lo_custkey"
./scripts/tile_based/compress.sh "$lo_custkey"
./scripts/ours_novarlen/compress.sh "$lo_custkey"
