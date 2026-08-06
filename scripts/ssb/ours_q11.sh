#!/usr/bin/env bash
set -e

SCRIPT_DIR=$(dirname "$0")
SCALE_FACTOR=$(cat "$SCRIPT_DIR/scale_factor.txt")

LO_ORDERDATE="$($SCRIPT_DIR/dir.sh lo orderdate)/ours/data.dat"
LO_DISCOUNT="$($SCRIPT_DIR/dir.sh lo discount)/ours/data.dat"
LO_QUANTITY="$($SCRIPT_DIR/dir.sh lo quantity)/ours/data.dat"
UNCOMPRESSED_LO_EXTENDEDPRICE="$($SCRIPT_DIR/dir.sh lo extendedprice)/raw.dat"

BENCH_FILE="${BENCH_FILE:-./external/ssb/data/s${SCALE_FACTOR}_columnar/benchmark/ours/q11.txt}"
mkdir -p "$(dirname "$BENCH_FILE")"

TMP_RESULT=$(mktemp)
trap 'rm -f "$TMP_RESULT"' EXIT
REF_RESULT="${SCRIPT_DIR}/queries/s${SCALE_FACTOR}/q11.txt"
if [ ! -f "$REF_RESULT" ]; then
    echo "Missing reference result: $REF_RESULT" >&2
    exit 1
fi

set -x

./build/benchmark/ssb/ssb_q11 \
    --lo-orderdate "$LO_ORDERDATE" \
    --lo-discount "$LO_DISCOUNT" \
    --lo-quantity "$LO_QUANTITY" \
    --uncompressed-lo-extendedprice "$UNCOMPRESSED_LO_EXTENDEDPRICE" \
    --output-benchmark "$BENCH_FILE" > "$TMP_RESULT"

set +x

if diff -u "$REF_RESULT" "$TMP_RESULT"; then
    echo "SSB Q11 PASSED"
else
    echo "SSB Q11 FAILED!!! See diff above." >&2
    exit 1
fi
