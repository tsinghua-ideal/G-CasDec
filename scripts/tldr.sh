#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}/.."

./scripts/tldr/10-build.sh
./scripts/tldr/11-build-cpu-baselines.sh
./scripts/tldr/20-generate-ssb.sh
./scripts/tldr/30-convert.sh
./scripts/tldr/40-compress.sh
./scripts/tldr/41-compress-cpu-baselines.sh
./scripts/tldr/50-benchmark.sh
./scripts/tldr/52-benchmark-profiling.sh
./scripts/tldr/60-collect.sh
./scripts/tldr/70-plot.sh
./scripts/tldr/71-plot-cpu-baselines.sh
./scripts/tldr/72-plot-profiling.sh
