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
    OUTPUT_FILE="./data/${DATASET_NAME}_plots/decompression_results.csv"
    COLUMN_TYPE_DIR="integer_columns"
    ;;
  float)
    OUTPUT_FILE="./data/${DATASET_NAME}_plots/decompression_float_results.csv"
    COLUMN_TYPE_DIR="float_columns"
    ;;
  *)
    echo "Usage: $0 [--type integer|float] <dataset_name>"
    exit 1
    ;;
esac
mkdir -p "$(dirname "$OUTPUT_FILE")"

# Time is the first column
function get_time() {
  local benchmark_file=$1
  local schema=$(awk -F',' 'NR==1 {print $1}' "$benchmark_file")
  if [ "$schema" != "time" ]; then
    >&2 echo "Unexpected benchmark schema in $benchmark_file: $schema"
    exit 1
  fi
  awk -F',' 'NR==2 {print $1}' "$benchmark_file"
}

# Speed is the second column
function get_speed() {
  local benchmark_file=$1
  local schema=$(awk -F',' 'NR==1 {print $2}' "$benchmark_file")
  if [ "$schema" != "speed" ]; then
    >&2 echo "Unexpected benchmark schema in $benchmark_file: $schema"
    exit 1
  fi
  awk -F',' 'NR==2 {print $2}' "$benchmark_file"
}

function process_integer_column() {
  local table_name=$1
  local column_number=$2
  local column_dir=$("./scripts/${DATASET_NAME}/dir.sh" "$table_name" "$column_number" 2>/dev/null)
  local fastlanes_gpu_benchmark="${column_dir}/fastlanes_gpu/decompress_benchmark.txt"
  local fastlanes_gpu_time="$(get_time "$fastlanes_gpu_benchmark")"
  local fastlanes_gpu_speed="$(get_speed "$fastlanes_gpu_benchmark")"
  local nvcomp_benchmark="${column_dir}/nvcomp/decompress_benchmark.txt"
  local nvcomp_time="$(get_time "$nvcomp_benchmark")"
  local nvcomp_speed="$(get_speed "$nvcomp_benchmark")"
  local ours_benchmark="${column_dir}/ours/decompress_benchmark.txt"
  local ours_time="$(get_time "$ours_benchmark")"
  local ours_speed="$(get_speed "$ours_benchmark")"
  local ours_nobufreuse_benchmark="${column_dir}/ours_nobufreuse/decompress_benchmark.txt"
  local ours_nobufreuse_time="$(get_time "$ours_nobufreuse_benchmark")"
  local ours_nobufreuse_speed="$(get_speed "$ours_nobufreuse_benchmark")"
  local ours_nofusion_benchmark="${column_dir}/ours_nofusion/decompress_benchmark.txt"
  local ours_nofusion_time="$(get_time "$ours_nofusion_benchmark")"
  local ours_nofusion_speed="$(get_speed "$ours_nofusion_benchmark")"
  local ours_novarlen_benchmark="${column_dir}/ours_novarlen/decompress_benchmark.txt"
  local ours_novarlen_time="$(get_time "$ours_novarlen_benchmark")"
  local ours_novarlen_speed="$(get_speed "$ours_novarlen_benchmark")"
  local tile_based_benchmark="${column_dir}/tile_based/decompress_benchmark.txt"
  local tile_based_time="$(get_time "$tile_based_benchmark")"
  local tile_based_speed="$(get_speed "$tile_based_benchmark")"
  echo "${table_name},${column_number},${fastlanes_gpu_time},${fastlanes_gpu_speed},${nvcomp_time},${nvcomp_speed},${ours_time},${ours_speed},${ours_nobufreuse_time},${ours_nobufreuse_speed},${ours_nofusion_time},${ours_nofusion_speed},${ours_novarlen_time},${ours_novarlen_speed},${tile_based_time},${tile_based_speed}" >> "$OUTPUT_FILE"
}

function process_float_column() {
  local table_name=$1
  local column_number=$2
  local column_dir=$("./scripts/${DATASET_NAME}/dir.sh" "$table_name" "$column_number" 2>/dev/null)
  local galp_benchmark="${column_dir}/galp/decompress_benchmark.txt"
  local galp_time="$(get_time "$galp_benchmark")"
  local galp_speed="$(get_speed "$galp_benchmark")"
  local ours_float_benchmark="${column_dir}/ours_float/decompress_benchmark.txt"
  local ours_float_time="$(get_time "$ours_float_benchmark")"
  local ours_float_speed="$(get_speed "$ours_float_benchmark")"
  echo "${table_name},${column_number},${galp_time},${galp_speed},${ours_float_time},${ours_float_speed}" >> "$OUTPUT_FILE"
}

case "$DATA_TYPE" in
  integer)
    echo "table_name,column_number,fastlanes_gpu_time,fastlanes_gpu_speed,nvcomp_time,nvcomp_speed,ours_time,ours_speed,ours_nobufreuse_time,ours_nobufreuse_speed,ours_nofusion_time,ours_nofusion_speed,ours_novarlen_time,ours_novarlen_speed,tile_based_time,tile_based_speed" > "$OUTPUT_FILE"
    PROCESS_COLUMN=process_integer_column
    ;;
  float)
    echo "table_name,column_number,galp_time,galp_speed,ours_float_time,ours_float_speed" > "$OUTPUT_FILE"
    PROCESS_COLUMN=process_float_column
    ;;
esac

SCRIPT_DIR=$(dirname "$0")

while IFS= read -r TABLE_NAME; do
  while IFS= read -r COLUMN_NUMBER; do
    "$PROCESS_COLUMN" "$TABLE_NAME" "$COLUMN_NUMBER"
  done < "${SCRIPT_DIR}/${DATASET_NAME}/${COLUMN_TYPE_DIR}/${TABLE_NAME}.txt"
done < "${SCRIPT_DIR}/${DATASET_NAME}/tables.txt"
