#!/usr/bin/env bash
set -o pipefail

NO_OVERWRITE=false
if [ "$1" == "--no-overwrite" ]; then
    NO_OVERWRITE=true
    shift
fi

COLUMN_DIR="$1" # e.g., ./data/public_bi/CMSprovider_1/0
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

GALP_DIR="${COLUMN_DIR}/galp"
mkdir -p "$GALP_DIR"

INPUT_FILE="${COLUMN_DIR}/raw.dat"
METADATA_FILE="${GALP_DIR}/metadata.txt"
LOG_FILE="${GALP_DIR}/compress.log"

if [ "$NO_OVERWRITE" = true ] && [ -f "${METADATA_FILE}" ]; then
    echo "Output file already exists and --no-overwrite specified. Exiting."
    exit 0
fi

set -x

./build/baseline/galp/galp_compress -i "${INPUT_FILE}" -o "${GALP_DIR}" "$@" 2>&1 | tee "${LOG_FILE}"
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "Compression FAILED!!! See log at $LOG_FILE"
    exit 1
fi
