#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

BENCH_JOBS=${BENCH_JOBS:-1}
FASTLANES_GPU_REPO=${FASTLANES_GPU_REPO:-../FastLanesGPU}
TILE_BASED_REPO=${TILE_BASED_REPO:-../gpu-compression}

./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/nvcomp/decompress.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/fastlanes_gpu/decompress.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/tile_based/decompress.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours/decompress.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours_nofusion/decompress.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours_nobufreuse/decompress.sh

./scripts/foreach.py --type float -j "$BENCH_JOBS" -- public_bi ./scripts/galp/decompress.sh
./scripts/foreach.py --type float -j "$BENCH_JOBS" -- public_bi ./scripts/ours_float/decompress.sh

./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/fastlanes_gpu/aggregate.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/tile_based/aggregate.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours/aggregate.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours_nofusion/aggregate.sh
./scripts/foreach.py -j "$BENCH_JOBS" -- public_bi ./scripts/ours_nobufreuse/aggregate.sh

./scripts/foreach.py --type float -j "$BENCH_JOBS" -- public_bi ./scripts/galp/aggregate.sh
./scripts/foreach.py --type float -j "$BENCH_JOBS" -- public_bi ./scripts/ours_float/aggregate.sh

lo_orderdate=$(./scripts/ssb/dir.sh lo orderdate)
lo_custkey=$(./scripts/ssb/dir.sh lo custkey)

./scripts/fastlanes_gpu/aggregate.sh "$lo_orderdate"
./scripts/tile_based/aggregate.sh "$lo_orderdate"
./scripts/ours/aggregate.sh "$lo_orderdate"
./scripts/ours_novarlen/aggregate.sh "$lo_orderdate"

./scripts/fastlanes_gpu/aggregate.sh "$lo_custkey"
./scripts/tile_based/aggregate.sh "$lo_custkey"
./scripts/ours/aggregate.sh "$lo_custkey"
./scripts/ours_novarlen/aggregate.sh "$lo_custkey"

./scripts/ssb/ours_q11.sh
./scripts/ssb/ours_q21.sh
./scripts/ssb/ours_q31.sh
./scripts/ssb/ours_q41.sh

"${FASTLANES_GPU_REPO}/build/fastlanes/src/fls_q11_bitpacked_opt_v4"
"${FASTLANES_GPU_REPO}/build/fastlanes/src/fls_q21"
"${FASTLANES_GPU_REPO}/build/fastlanes/src/fls_q31"
"${FASTLANES_GPU_REPO}/build/fastlanes/src/fls_q41"

"${TILE_BASED_REPO}/bin/ssb/q11r"
"${TILE_BASED_REPO}/bin/ssb/q21r"
"${TILE_BASED_REPO}/bin/ssb/q31r"
"${TILE_BASED_REPO}/bin/ssb/q41r"

"${FASTLANES_GPU_REPO}/build/crystal-opt/src/crystal_opt_q11"
"${FASTLANES_GPU_REPO}/build/crystal-opt/src/crystal_opt_q21"
"${FASTLANES_GPU_REPO}/build/crystal-opt/src/crystal_opt_q31"
"${FASTLANES_GPU_REPO}/build/crystal-opt/src/crystal_opt_q41"
