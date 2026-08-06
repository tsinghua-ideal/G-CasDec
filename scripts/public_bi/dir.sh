#!/usr/bin/env -S bash -e

# This script transforms the table name and column number into the column directory.

TABLE_NAME="$1" # e.g., RealEstate1_1
COLUMN_NUMBER="$2" # e.g., 22

if [ -z "$TABLE_NAME" ] || [ -z "$COLUMN_NUMBER" ]; then
    >&2 echo "Usage: $0 <table_name> <column_number>"
    exit 1
fi

COLUMN_DIR="./data/public_bi/${TABLE_NAME}/${COLUMN_NUMBER}"

echo "${COLUMN_DIR}"
