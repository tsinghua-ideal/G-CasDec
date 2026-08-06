#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

NPROCS=${NPROCS:-$(nproc)}
BUILD_JOBS=${BUILD_JOBS:-$NPROCS}
BTRBLOCKS_REPO=${BTRBLOCKS_REPO:-../btrblocks}
FASTLANES_CPU_REPO=${FASTLANES_CPU_REPO:-../FastLanes}

cmake -S "$BTRBLOCKS_REPO" -B "$BTRBLOCKS_REPO/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BTRBLOCKS_REPO/build" --config Release -j "$BUILD_JOBS" --target csvtobtr
rm -f "$ROOT_DIR"/baseline/btrblocks
ln -s $(readlink -f "$BTRBLOCKS_REPO/build/csvtobtr") "$ROOT_DIR"/baseline/btrblocks

pushd "$FASTLANES_CPU_REPO"
pip install --no-build-isolation --break-system-packages -vvv -e .
popd
