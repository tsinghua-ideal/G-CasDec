#!/usr/bin/env bash
set -o pipefail

COLUMN_DIR="$1" # e.g., ./data/public_bi/CMSprovider_1/0
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

GALP_DIR="${COLUMN_DIR}/galp"
BENCH_FILE="${BENCH_FILE:-${GALP_DIR}/decompress_benchmark.txt}"
LOG_FILE="${GALP_DIR}/decompress.log"

set -x

./build/baseline/galp/galp_decompress -i "${GALP_DIR}" -o "${GALP_DIR}/decompressed.dat" --output-benchmark "${BENCH_FILE}" "$@" 2>&1 | tee "$LOG_FILE"
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Decompression FAILED!!! See log at ${LOG_FILE}."
    exit 1
fi

set +x

cmp "${COLUMN_DIR}/raw.dat" "${GALP_DIR}/decompressed.dat"
if [ $? -eq 0 ]; then
    echo "Decompression result check PASSED"
else
    echo "Decompression result check FAILED!!! See cmp above."
    exit 1
fi
