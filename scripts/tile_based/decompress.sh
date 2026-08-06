#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

TILE_BASED_DIR="${COLUMN_DIR}/tile_based"

BENCH_FILE="${BENCH_FILE:-${TILE_BASED_DIR}/decompress_benchmark.txt}"

LOG_FILE="${TILE_BASED_DIR}/decompress.log"

set -x

./build/baseline/tile_based/tile_based_decompress -i "${TILE_BASED_DIR}" -o "${TILE_BASED_DIR}/decompressed.dat" --output-benchmark "${BENCH_FILE}" "$@" 2>&1 | tee "$LOG_FILE"
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Decompression FAILED!!! See log at ${LOG_FILE}."
    exit 1
fi

set +x

cmp "${COLUMN_DIR}/raw.dat" "${TILE_BASED_DIR}/decompressed.dat"
if [ $? -eq 0 ]; then
    echo "Decompression result check PASSED"
else
    echo "Decompression result check FAILED!!! See cmp above."
    exit 1
fi
