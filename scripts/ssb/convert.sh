#!/usr/bin/env -S bash -e

SCRIPT_DIR=$(dirname "$0")
SCALE_FACTOR=$(cat "$SCRIPT_DIR/scale_factor.txt")
COLUMN_DIR="$1" # e.g., ./data/ssb/s100/lo_orderdate

if [ -z "$COLUMN_DIR" ]; then
    echo "Usage: $0 <column_dir>"
    exit 1
fi

COLUMN_NAME=$(basename "$COLUMN_DIR") # e.g., lo_orderdate
TABLE_NAME=$(echo "$COLUMN_NAME" | cut -d'_' -f1) # e.g., lo
COLUMN_NUMBER=$(echo "$COLUMN_NAME" | cut -d'_' -f2-) # e.g., orderdate
COLUMN_DIR_COMPUTED=$("${SCRIPT_DIR}/dir.sh" "${TABLE_NAME}" "${COLUMN_NUMBER}")
if [ "$COLUMN_DIR_COMPUTED" != "$COLUMN_DIR" ]; then
    echo "Error: Computed column dir '${COLUMN_DIR_COMPUTED}' does not match expected '${COLUMN_DIR}'"
    exit 1
fi

# Common setup
INPUT_BIN_FILE=$(./build/tool/utilities --input-ssb-dir ./external/ssb/data/s${SCALE_FACTOR}_columnar --input-ssb-column $COLUMN_NAME --show-input-path 2>/dev/null)
mkdir -p "$COLUMN_DIR"

# First get all output files paths ready
OUTPUT_BIN_FILE="${COLUMN_DIR}/raw.dat"
OUTPUT_CSV_FILE="${COLUMN_DIR}/raw.csv"
SCHEMA_JSON_FILE="${COLUMN_DIR}/schema.json"
SCHEMA_YAML_FILE="${COLUMN_DIR}/schema.yaml"

# Check if output files already exist
if [ -f "$OUTPUT_BIN_FILE" ] && [ -f "$OUTPUT_CSV_FILE" ] && [ -f "$SCHEMA_JSON_FILE" ] && [ -f "$SCHEMA_YAML_FILE" ]; then
    echo "All output files for ${COLUMN_NAME} already exist. Skipping conversion."
    exit 0
fi

# Output binary column, for our use
echo "Linking SSB column ${COLUMN_NAME} at ${INPUT_BIN_FILE} to binary column file ${OUTPUT_BIN_FILE}"
if [ -f "$OUTPUT_BIN_FILE" ]; then
    rm "$OUTPUT_BIN_FILE"
fi
ln "$INPUT_BIN_FILE" "$OUTPUT_BIN_FILE"

# Output CSV column, for FastLanes and BtrBlocks
echo "Converting SSB column ${COLUMN_NAME} to csv column file ${OUTPUT_CSV_FILE}"
./build/tool/utilities --input "${OUTPUT_BIN_FILE}" > "${OUTPUT_CSV_FILE}"

# JSON schema for FastLanes
cat > "${SCHEMA_JSON_FILE}" <<EOF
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
cat > "${SCHEMA_YAML_FILE}" <<EOF
columns:
  - name: ${COLUMN_NAME}
    type: integer
EOF
