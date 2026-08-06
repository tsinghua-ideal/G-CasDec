#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/CMSprovider_1/0

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

GALP_DIR="${COLUMN_DIR}/galp"
awk '$1 == "compressed_size_bytes" { print $2; found = 1 } END { exit found ? 0 : 1 }' "${GALP_DIR}/metadata.txt"
