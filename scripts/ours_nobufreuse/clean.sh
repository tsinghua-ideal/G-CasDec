#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

OURS_DIR="${COLUMN_DIR}/ours_nobufreuse"
OUTPUT_FILE="${OURS_DIR}/data.dat"
DECOMPRESSED_FILE="${OURS_DIR}/decompressed.dat"

rm -f "$OUTPUT_FILE" "$DECOMPRESSED_FILE"
