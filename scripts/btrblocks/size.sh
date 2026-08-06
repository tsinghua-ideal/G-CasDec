#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

BTRBLOCKS_DIR="${COLUMN_DIR}/btrblocks"
STATS_FILE="${BTRBLOCKS_DIR}/stats.txt"

if [ ! -f "$STATS_FILE" ]; then
    >&2 echo "Error: Stats file ${STATS_FILE} does not exist."
    exit 1
fi

# Extract the compressed size from the stats file: the last row, third column
COMPRESSED_SIZE=$(tail -n 1 "$STATS_FILE" | cut -d',' -f3)
echo "$COMPRESSED_SIZE"
