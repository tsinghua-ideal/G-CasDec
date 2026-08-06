#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/ssb/s100/lo_orderdate

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

stat -c%s "${COLUMN_DIR}/ours/data.dat"
