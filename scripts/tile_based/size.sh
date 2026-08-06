#!/usr/bin/env bash

COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22

if [ -z "$COLUMN_DIR" ]; then
    >&2 echo "Usage: $0 <column_dir>"
    exit 1
fi

TILE_BASED_DIR="${COLUMN_DIR}/tile_based"
exts=("bin" "binoff" "dbin" "dbinoff" "valbin" "valbinoff" "rlbin" "rlbinoff")

# Sum the sizes of all relevant files if exists
total_size=0
for ext in "${exts[@]}"; do
    file_path="${TILE_BASED_DIR}/data.${ext}"
    if [ -f "$file_path" ]; then
        file_size=$(stat -c%s "$file_path")
        total_size=$((total_size + file_size))
    fi
done
echo $total_size
