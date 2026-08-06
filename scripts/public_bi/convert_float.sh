#!/usr/bin/env -S bash -e

SCRIPT_DIR=$(dirname "$0")
COLUMN_DIR="$1" # e.g., ./data/public_bi/CMSprovider_1/0

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir>"
    exit 1
fi

COLUMN_NUMBER=$(basename "$COLUMN_DIR") # e.g., 0
TABLE_NAME=$(basename "$(dirname "$COLUMN_DIR")") # e.g., CMSprovider_1
COLUMN_NAME="${TABLE_NAME}_${COLUMN_NUMBER}"
COLUMN_DIR_COMPUTED=$("${SCRIPT_DIR}/dir.sh" "${TABLE_NAME}" "${COLUMN_NUMBER}")
if [ "$COLUMN_DIR_COMPUTED" != "$COLUMN_DIR" ]; then
    echo "Error: Computed column dir '${COLUMN_DIR_COMPUTED}' does not match expected '${COLUMN_DIR}'"
    exit 1
fi

# Common setup
INPUT_FILE="./data/public_bi/${TABLE_NAME}.csv"
mkdir -p "$COLUMN_DIR"

# First get all output files paths ready
OUTPUT_FLOAT_BIN_FILE="${COLUMN_DIR}/raw.dat"

# Check if output files already exist
if [ -f "$OUTPUT_FLOAT_BIN_FILE" ]; then
    echo "All output files for ${TABLE_NAME} column ${COLUMN_NUMBER} already exist. Skipping conversion."
    exit 0
fi

# Count number of rows
NUM_ROWS=$(wc -l < "$INPUT_FILE")
echo "Table ${TABLE_NAME} has ${NUM_ROWS} rows."

# Output binary column, for our use
echo "Converting ${INPUT_FILE}, column ${COLUMN_NUMBER} to float32 binary column file ${OUTPUT_FLOAT_BIN_FILE}"
./build/tool/extract_column --type float32 "$INPUT_FILE" "$COLUMN_NUMBER" "$OUTPUT_FLOAT_BIN_FILE"
