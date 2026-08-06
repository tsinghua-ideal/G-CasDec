#!/usr/bin/env -S bash -e

# This script transforms the table name and column number into the column directory.

SCRIPT_DIR=$(dirname "$0")
SCALE_FACTOR=$(cat "$SCRIPT_DIR/scale_factor.txt")
TABLE_NAME="$1" # e.g., lo
COLUMN_NUMBER="$2" # e.g., orderdate

if [ -z "$TABLE_NAME" ] || [ -z "$COLUMN_NUMBER" ]; then
    >&2 echo "Usage: $0 <table_name> <column_number>"
    exit 1
fi

COLUMN_NAME="${TABLE_NAME}_${COLUMN_NUMBER}"

COLUMN_DIR="./data/ssb/s${SCALE_FACTOR}/${COLUMN_NAME}"

echo "${COLUMN_DIR}"
