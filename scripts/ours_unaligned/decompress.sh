#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/ssb/s100/lo_orderdate
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

INPUT_DIR="${COLUMN_DIR}/ours"
OURS_DIR="${COLUMN_DIR}/ours_unaligned"
mkdir -p "$OURS_DIR"

BENCH_FILE="${BENCH_FILE:-${OURS_DIR}/decompress_benchmark.txt}"
LOG_FILE="${OURS_DIR}/decompress.log"

set -x

./build/tool/decompress_unaligned -i "${INPUT_DIR}/data.dat" --checksum --output "${OURS_DIR}/decompressed.dat" --output-benchmark "${BENCH_FILE}" "$@" 2>&1 | tee "$LOG_FILE"
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Decompression FAILED!!! See log at ${LOG_FILE}."
    exit 1
fi

cmp "${COLUMN_DIR}/raw.dat" "${OURS_DIR}/decompressed.dat"
if [ $? -eq 0 ]; then
    echo "Decompression result check PASSED"
else
    echo "Decompression result check FAILED!!! See cmp above."
    exit 1
fi
