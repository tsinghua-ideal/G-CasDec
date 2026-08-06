#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/CMSprovider_1/0

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

OURS_DIR="${COLUMN_DIR}/ours_float"
stat -c%s "${OURS_DIR}/data.dat"
