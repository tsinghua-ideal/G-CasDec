#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

column_dir=$(./scripts/ssb/dir.sh lo orderdate)

./scripts/ours_unaligned/decompress.sh "$column_dir"
./scripts/ssb/ncu_bench.py
