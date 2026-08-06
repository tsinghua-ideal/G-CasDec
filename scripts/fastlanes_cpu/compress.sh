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

FASTLANES_CPU_DIR="${COLUMN_DIR}/fastlanes_cpu"
mkdir -p "$FASTLANES_CPU_DIR"

OUTPUT_FILE="${FASTLANES_CPU_DIR}/data.fls"
LOG_FILE="${FASTLANES_CPU_DIR}/compress.log"

if [ "$NO_OVERWRITE" = true ]; then
    if [ -f "${OUTPUT_FILE}" ]; then
        echo "Output file already exists and --no-overwrite specified. Exiting."
        exit 0
    fi
fi

set -x
./scripts/fastlanes_cpu/compress.py "${COLUMN_DIR}" "${OUTPUT_FILE}" "$@" 2>&1 | tee -p "$LOG_FILE" > /dev/null
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Compression FAILED!!! See log at ${LOG_FILE}."
    exit 1
fi
