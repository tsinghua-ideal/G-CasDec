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

BTRBLOCKS_DIR="${COLUMN_DIR}/btrblocks"
mkdir -p "$BTRBLOCKS_DIR"

CSV_FILE="${COLUMN_DIR}/raw.csv"
YAML_FILE="${COLUMN_DIR}/schema.yaml"
STATS_FILE="${BTRBLOCKS_DIR}/stats.txt"
COMPRESSIONOUT_FILE="${BTRBLOCKS_DIR}/compressionout.txt"

if [ "$NO_OVERWRITE" = true ]; then
    if [ -f "${STATS_FILE}" ] && [ -f "${COMPRESSIONOUT_FILE}" ]; then
        echo "Output files already exist and --no-overwrite specified. Exiting."
        exit 0
    fi
    shift
fi

set -xe

# Note the trailing slash in -binary path
./baseline/btrblocks -csv "${CSV_FILE}" -yaml "${YAML_FILE}" -create_binary -binary "${BTRBLOCKS_DIR}/" -threads ${NPROCS:-$(nproc)}

# No trailing slash needed
./baseline/btrblocks -yaml "${YAML_FILE}" -create_btr -stats "$STATS_FILE" -compressionout "$COMPRESSIONOUT_FILE" -btr "${BTRBLOCKS_DIR}" -binary "${BTRBLOCKS_DIR}" -threads ${NPROCS:-$(nproc)}
