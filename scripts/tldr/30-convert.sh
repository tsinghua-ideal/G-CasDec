#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

./scripts/foreach.py -- public_bi ./scripts/public_bi/convert.sh
./scripts/foreach.py --type float -- public_bi ./scripts/public_bi/convert_float.sh
./scripts/foreach.py -- ssb ./scripts/ssb/convert.sh
