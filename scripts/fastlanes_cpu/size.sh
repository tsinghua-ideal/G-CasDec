#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

FASTLANES_CPU_DIR="${COLUMN_DIR}/fastlanes_cpu"
stat -c%s "${FASTLANES_CPU_DIR}/data.fls"
