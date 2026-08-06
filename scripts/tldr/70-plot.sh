#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
cd "$ROOT_DIR"

./scripts/compression_plot.py --type float public_bi
./scripts/cdf_plot.py --type float decompression public_bi
./scripts/cdf_plot.py --type float aggregation public_bi
./scripts/performance_vs_compression_plot.py --type float decompression public_bi
./scripts/performance_vs_compression_plot.py --type float aggregation public_bi

./scripts/cdf_plot.py decompression public_bi
./scripts/performance_vs_compression_plot.py decompression public_bi

./scripts/cdf_plot.py aggregation public_bi
./scripts/performance_vs_compression_plot.py aggregation public_bi

./scripts/performance_vs_compression_plot.py aggregation ssb

./scripts/ssb_plot.py
./scripts/tldr/paper_results.py --section gpu
