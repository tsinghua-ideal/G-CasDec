#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

NPROCS=${NPROCS:-$(nproc)}
BTRBLOCKS_JOBS=${BTRBLOCKS_JOBS:-8}
FASTLANES_CPU_JOBS=${FASTLANES_CPU_JOBS:-$NPROCS}
FASTLANES_CPU_REPO=${FASTLANES_CPU_REPO:-../FastLanes}
OURS_JOBS=${OURS_JOBS:-3}

# Ours compression uses OpenMP for parallelism. Set OMP_NUM_THREADS to control the number of threads used for compression.
export OMP_NUM_THREADS="$NPROCS"

./scripts/foreach.py -j "$BTRBLOCKS_JOBS" -- public_bi ./scripts/btrblocks/compress.sh
./scripts/foreach.py -j "$FASTLANES_CPU_JOBS" -- public_bi ./scripts/fastlanes_cpu/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours_fastlanes_cpu_trees/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours_nopad/compress.sh
./scripts/foreach.py -j "$OURS_JOBS" -- public_bi ./scripts/ours_novarlen/compress.sh
