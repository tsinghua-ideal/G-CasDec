#!/usr/bin/env bash
set -e

SCRIPT_DIR=$(dirname "$0")
SCALE_FACTOR=$(cat "$SCRIPT_DIR/scale_factor.txt")

LO_ORDERDATE="$($SCRIPT_DIR/dir.sh lo orderdate)/ours/data.dat"
LO_CUSTKEY="$($SCRIPT_DIR/dir.sh lo custkey)/ours/data.dat"
LO_SUPPKEY="$($SCRIPT_DIR/dir.sh lo suppkey)/ours/data.dat"
UNCOMPRESSED_LO_REVENUE="$($SCRIPT_DIR/dir.sh lo revenue)/raw.dat"
UNCOMPRESSED_D_DATEKEY="$($SCRIPT_DIR/dir.sh d datekey)/raw.dat"
UNCOMPRESSED_D_YEAR="$($SCRIPT_DIR/dir.sh d year)/raw.dat"
UNCOMPRESSED_C_CUSTKEY="$($SCRIPT_DIR/dir.sh c custkey)/raw.dat"
UNCOMPRESSED_C_NATION="$($SCRIPT_DIR/dir.sh c nation)/raw.dat"
UNCOMPRESSED_C_REGION="$($SCRIPT_DIR/dir.sh c region)/raw.dat"
UNCOMPRESSED_S_SUPPKEY="$($SCRIPT_DIR/dir.sh s suppkey)/raw.dat"
UNCOMPRESSED_S_NATION="$($SCRIPT_DIR/dir.sh s nation)/raw.dat"
UNCOMPRESSED_S_REGION="$($SCRIPT_DIR/dir.sh s region)/raw.dat"

BENCH_FILE="${BENCH_FILE:-./external/ssb/data/s${SCALE_FACTOR}_columnar/benchmark/ours/q31.txt}"
mkdir -p "$(dirname "$BENCH_FILE")"

TMP_RESULT=$(mktemp)
trap 'rm -f "$TMP_RESULT"' EXIT
REF_RESULT="${SCRIPT_DIR}/queries/s${SCALE_FACTOR}/q31.txt"
if [ ! -f "$REF_RESULT" ]; then
    echo "Missing reference result: $REF_RESULT" >&2
    exit 1
fi

set -x

./build/benchmark/ssb/ssb_q31 \
    --lo-orderdate "$LO_ORDERDATE" \
    --lo-custkey "$LO_CUSTKEY" \
    --lo-suppkey "$LO_SUPPKEY" \
    --uncompressed-lo-revenue "$UNCOMPRESSED_LO_REVENUE" \
    --uncompressed-d-datekey "$UNCOMPRESSED_D_DATEKEY" \
    --uncompressed-d-year "$UNCOMPRESSED_D_YEAR" \
    --uncompressed-c-custkey "$UNCOMPRESSED_C_CUSTKEY" \
    --uncompressed-c-nation "$UNCOMPRESSED_C_NATION" \
    --uncompressed-c-region "$UNCOMPRESSED_C_REGION" \
    --uncompressed-s-suppkey "$UNCOMPRESSED_S_SUPPKEY" \
    --uncompressed-s-nation "$UNCOMPRESSED_S_NATION" \
    --uncompressed-s-region "$UNCOMPRESSED_S_REGION" \
    --output-benchmark "$BENCH_FILE" > "$TMP_RESULT"

set +x

if diff -u "$REF_RESULT" "$TMP_RESULT"; then
    echo "SSB Q31 PASSED"
else
    echo "SSB Q31 FAILED!!! See diff above." >&2
    exit 1
fi
