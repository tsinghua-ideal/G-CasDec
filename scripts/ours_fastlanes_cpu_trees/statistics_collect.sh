#!/usr/bin/env -S bash -e

DATASET_NAME="$1" # e.g., public_bi, ssb

if [ -z "$DATASET_NAME" ]; then
  echo "Usage: $0 <dataset_name>"
  exit 1
fi

OUTPUT_FILE="./data/${DATASET_NAME}_plots/ours_fastlanes_cpu_trees_statistics.csv"
mkdir -p "$(dirname "$OUTPUT_FILE")"

filenames=()

SCRIPT_DIR=$(dirname "$0")

while IFS= read -r TABLE_NAME; do
  while IFS= read -r COLUMN_NUMBER; do
    column_dir=$("./scripts/${DATASET_NAME}/dir.sh" "$TABLE_NAME" "$COLUMN_NUMBER" 2>/dev/null)
    filenames+=("$column_dir/ours_fastlanes_cpu_trees/stats.txt")
  done < "${SCRIPT_DIR}/../${DATASET_NAME}/integer_columns/${TABLE_NAME}.txt"
done < "${SCRIPT_DIR}/../${DATASET_NAME}/tables.txt"

cat "${filenames[@]}" | ./build/tool/merge_statistics > "$OUTPUT_FILE"
