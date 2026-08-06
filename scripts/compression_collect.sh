#!/usr/bin/env -S bash -e

DATA_TYPE="integer"
if [ "$1" = "--type" ]; then
  DATA_TYPE="$2"
  shift 2
fi

DATASET_NAME="$1" # e.g., public_bi, ssb

if [ -z "$DATASET_NAME" ]; then
  echo "Usage: $0 [--type integer|float] <dataset_name>"
  exit 1
fi

case "$DATA_TYPE" in
  integer)
    OUTPUT_FILE="./data/${DATASET_NAME}_plots/compression_results.csv"
    COLUMN_TYPE_DIR="integer_columns"
    ;;
  float)
    OUTPUT_FILE="./data/${DATASET_NAME}_plots/compression_float_results.csv"
    COLUMN_TYPE_DIR="float_columns"
    ;;
  *)
    echo "Usage: $0 [--type integer|float] <dataset_name>"
    exit 1
    ;;
esac
mkdir -p "$(dirname "$OUTPUT_FILE")"

function process_integer_column() {
  local table_name=$1
  local column_number=$2
  local column_dir=$("./scripts/${DATASET_NAME}/dir.sh" "$table_name" "$column_number" 2>/dev/null)
  local raw=$(./scripts/raw_size.sh "$column_dir")
  local btrblocks=$(./scripts/btrblocks/size.sh "$column_dir")
  local fastlanes_cpu=$(./scripts/fastlanes_cpu/size.sh "$column_dir")
  local fastlanes_gpu=$(./scripts/fastlanes_gpu/size.sh "$column_dir")
  local nvcomp=$(./scripts/nvcomp/size.sh "$column_dir")
  local ours=$(./scripts/ours/size.sh "$column_dir")
  local ours_fastlanes_cpu_trees=$(./scripts/ours_fastlanes_cpu_trees/size.sh "$column_dir")
  local ours_nobufreuse=$(./scripts/ours_nobufreuse/size.sh "$column_dir")
  local ours_nofusion=$(./scripts/ours_nofusion/size.sh "$column_dir")
  local ours_nopad=$(./scripts/ours_nopad/size.sh "$column_dir")
  local ours_novarlen=$(./scripts/ours_novarlen/size.sh "$column_dir")
  local tile_based=$(./scripts/tile_based/size.sh "$column_dir")
  echo "${table_name},${column_number},${raw},${btrblocks},${fastlanes_cpu},${fastlanes_gpu},${nvcomp},${ours},${ours_fastlanes_cpu_trees},${ours_nobufreuse},${ours_nofusion},${ours_nopad},${ours_novarlen},${tile_based}" >> "$OUTPUT_FILE"
}

function process_float_column() {
  local table_name=$1
  local column_number=$2
  local column_dir=$("./scripts/${DATASET_NAME}/dir.sh" "$table_name" "$column_number" 2>/dev/null)
  local raw=$(./scripts/raw_size.sh "$column_dir")
  local galp=$(./scripts/galp/size.sh "$column_dir")
  local ours_float=$(./scripts/ours_float/size.sh "$column_dir")
  echo "${table_name},${column_number},${raw},${galp},${ours_float}" >> "$OUTPUT_FILE"
}

case "$DATA_TYPE" in
  integer)
    echo "table_name,column_number,raw_size,btrblocks_size,fastlanes_cpu_size,fastlanes_gpu_size,nvcomp_size,ours_size,ours_fastlanes_cpu_trees_size,ours_nobufreuse_size,ours_nofusion_size,ours_nopad_size,ours_novarlen_size,tile_based_size" > "$OUTPUT_FILE"
    PROCESS_COLUMN=process_integer_column
    ;;
  float)
    echo "table_name,column_number,raw_size,galp_size,ours_float_size" > "$OUTPUT_FILE"
    PROCESS_COLUMN=process_float_column
    ;;
esac

SCRIPT_DIR=$(dirname "$0")

while IFS= read -r TABLE_NAME; do
  while IFS= read -r COLUMN_NUMBER; do
    "$PROCESS_COLUMN" "$TABLE_NAME" "$COLUMN_NUMBER"
  done < "${SCRIPT_DIR}/${DATASET_NAME}/${COLUMN_TYPE_DIR}/${TABLE_NAME}.txt"
done < "${SCRIPT_DIR}/${DATASET_NAME}/tables.txt"
