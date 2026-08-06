#!/usr/bin/env bash

NO_OVERWRITE=false
if [ "$1" == "--no-overwrite" ]; then
    NO_OVERWRITE=true
    shift
fi

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

OURS_DIR="${COLUMN_DIR}/ours_nobufreuse"
mkdir -p "$OURS_DIR"

INPUT_FILE="${COLUMN_DIR}/raw.dat"
OUTPUT_FILE="${OURS_DIR}/data.dat"

STATS_FILE="${OURS_DIR}/stats.txt"

LOG_FILE="${OURS_DIR}/compress.log"

PRINT="${CASDEC_COMPRESS_PRINT:-0}"

if [ "$NO_OVERWRITE" = true ]; then
    if [ -f "${OUTPUT_FILE}" ]; then
        echo "Output file already exists and --no-overwrite specified. Exiting."
        exit 0
    fi
fi

set -x

CASDEC_ABLATION_NO_OP_FUSION=1 CASDEC_ABLATION_NO_BUFFER_REUSE=1 ./build/tool/compress --input "${INPUT_FILE}" -o "${OUTPUT_FILE}" --output-statistics "${STATS_FILE}" --checksum --print "$PRINT" "$@" 2>&1 | tee -p "$LOG_FILE" >(head -n 100) > /dev/null
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Compression FAILED!!! See log at ${LOG_FILE}."
    exit 1
fi
