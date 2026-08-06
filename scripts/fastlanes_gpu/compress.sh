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

FASTLANES_GPU_DIR="${COLUMN_DIR}/fastlanes_gpu"
mkdir -p "$FASTLANES_GPU_DIR"

INPUT_FILE="${COLUMN_DIR}/raw.dat"
METADATA_FILE="${FASTLANES_GPU_DIR}/metadata.txt"

LOG_FILE="${FASTLANES_GPU_DIR}/compress.log"

if [ "$NO_OVERWRITE" = true ]; then
    if [ -f "${METADATA_FILE}" ]; then
        echo "Output file already exists and --no-overwrite specified. Exiting."
        exit 0
    fi
fi

set -x

./build/baseline/fastlanes_gpu/fastlanes_gpu_compress -i "${INPUT_FILE}" -o "${FASTLANES_GPU_DIR}" "$@" 2>&1 | tee "${LOG_FILE}"
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Compression FAILED!!! See log at $LOG_FILE"
    exit 1
fi
