#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

stat -c%s "${COLUMN_DIR}/raw.dat"
