#!/usr/bin/env -S bash -e

SCRIPT_DIR=$(dirname "$0")
COLUMN_DIR="$1" # e.g., ./data/public_bi/RealEstate1_1/22

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir>"
    exit 1
fi

COLUMN_NUMBER=$(basename "$COLUMN_DIR") # e.g., 22
TABLE_NAME=$(basename "$(dirname "$COLUMN_DIR")") # e.g., RealEstate1_1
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
OUTPUT_BIN_FILE="${COLUMN_DIR}/raw.dat"
OUTPUT_CSV_FILE="${COLUMN_DIR}/raw.csv"
SCHEMA_JSON_FILE="${COLUMN_DIR}/schema.json"
SCHEMA_YAML_FILE="${COLUMN_DIR}/schema.yaml"

# Check if output files already exist
if [ -f "$OUTPUT_BIN_FILE" ] && [ -f "$OUTPUT_CSV_FILE" ] && [ -f "$SCHEMA_JSON_FILE" ] && [ -f "$SCHEMA_YAML_FILE" ]; then
    echo "All output files for ${TABLE_NAME} column ${COLUMN_NUMBER} already exist. Skipping conversion."
    exit 0
fi

# Count number of rows
NUM_ROWS=$(wc -l < "$INPUT_FILE")
echo "Table ${TABLE_NAME} has ${NUM_ROWS} rows."

# Output binary column, for our use
echo "Converting ${INPUT_FILE}, column ${COLUMN_NUMBER} to binary column file ${OUTPUT_BIN_FILE}"
./build/tool/extract_column "$INPUT_FILE" "$COLUMN_NUMBER" "$OUTPUT_BIN_FILE"

# Output CSV column, for FastLanes and BtrBlocks
echo "Converting ${INPUT_FILE}, column ${COLUMN_NUMBER} to csv column file ${OUTPUT_CSV_FILE}"
./build/tool/extract_column "$INPUT_FILE" "$COLUMN_NUMBER" "$OUTPUT_CSV_FILE" --output-csv

# JSON schema for FastLanes
cat > "$SCHEMA_JSON_FILE" <<EOF
{
  "columns": [
    {
      "name": "${COLUMN_NAME}",
      "type": "INT"
    }
  ]
}
EOF

# YAML schema for BtrBlocks
cat > "$SCHEMA_YAML_FILE" <<EOF
columns:
  - name: ${COLUMN_NAME}
    type: integer
EOF
