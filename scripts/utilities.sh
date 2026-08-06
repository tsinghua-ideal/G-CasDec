#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22
shift

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir> [<additional_args>...]"
    exit 1
fi

set -xe

./build/tool/utilities --input "${COLUMN_DIR}/raw.dat" "$@"
