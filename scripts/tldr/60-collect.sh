#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

./scripts/compression_collect.sh --type float public_bi
./scripts/ours_float/statistics_collect.sh public_bi
./scripts/decompression_collect.sh --type float public_bi
./scripts/aggregation_collect.sh --type float public_bi

./scripts/compression_collect.sh public_bi
./scripts/ours/statistics_collect.sh public_bi
./scripts/decompression_collect.sh public_bi
./scripts/aggregation_collect.sh public_bi

./scripts/compression_collect.sh ssb
./scripts/aggregation_collect.sh ssb
