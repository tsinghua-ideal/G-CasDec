#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

NPROCS=${NPROCS:-$(nproc)}
BUILD_JOBS=${BUILD_JOBS:-$NPROCS}
FASTLANES_GPU_REPO=${FASTLANES_GPU_REPO:-../FastLanesGPU}
TILE_BASED_REPO=${TILE_BASED_REPO:-../gpu-compression}
FASTLANES_GPU_CXX=${FASTLANES_GPU_CXX:-clang++}
TILE_BASED_CUDA_PATH=${TILE_BASED_CUDA_PATH:-${CUDA_PATH:-/opt/cuda}}

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j "$BUILD_JOBS"

cmake -S "$FASTLANES_GPU_REPO" -B "$FASTLANES_GPU_REPO/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$FASTLANES_GPU_CXX"
cmake --build "$FASTLANES_GPU_REPO/build" --config Release -j "$BUILD_JOBS"

mkdir -p \
  "${TILE_BASED_REPO}/bin/bench" \
  "${TILE_BASED_REPO}/obj/bench" \
  "${TILE_BASED_REPO}/bin/ssb" \
  "${TILE_BASED_REPO}/obj/ssb"
make -C "$TILE_BASED_REPO" CUDA_PATH="$TILE_BASED_CUDA_PATH" -j "$BUILD_JOBS" \
  bin/ssb/q11r \
  bin/ssb/q21r \
  bin/ssb/q31r \
  bin/ssb/q41r
