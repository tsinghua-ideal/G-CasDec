#!/usr/bin/env -S bash -e

SCRIPT_DIR=$(dirname "$0")
SCALE_FACTOR=$(cat "$SCRIPT_DIR/scale_factor.txt")

pushd ./external/ssb
python3 util.py gen "$SCALE_FACTOR"
python3 util.py transform "$SCALE_FACTOR"
popd
