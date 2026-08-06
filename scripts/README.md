# Scripts

## File Structure

Each column has its own directory under `./data`. Inside the column directory, there are raw data files and compressed data files organized by algorithm. For example:

```
./data/public_bi/RealEstate1_1/22
├── btrblocks
│   ├── 1_RealEstate1_1_22.bitmap
│   ├── 1_RealEstate1_1_22.integer
│   ├── 1_RealEstate1_1_22.integer.stats
│   ├── column0_part0
│   ├── compressionout.txt
│   ├── metadata
│   └── stats.txt
├── fastlanes_cpu
│   └── data.fls
├── fastlanes_gpu
│   ├── compress.log
│   ├── data.dat
│   ├── decompress_benchmark.txt
│   ├── decompressed.dat
│   ├── decompress.log
│   └── metadata.txt
├── nvcomp
│   ├── compress.log
│   ├── data.dat
│   ├── decompressed.dat
│   └── decompress.log
├── ours
│   ├── compress.log
│   ├── data.dat
│   ├── decompress_benchmark.txt
│   ├── decompressed.dat
│   ├── decompress.log
│   └── stats.txt
├── raw.csv
├── raw.dat
├── schema.json
└── schema.yaml
```

### Getting the Column Directory

To obtain the column directory for a specific dataset, run `./scripts/<dataset>/dir.sh <table_name> <column_number>`. For example, to get the column directory for column 22 of the `RealEstate1_1` table in the `public_bi` dataset, run:

```bash
./scripts/public_bi/dir.sh RealEstate1_1 22
```

### Using `./scripts/foreach.py` to Parallelize Commands

Usage:

```
./scripts/foreach.py [--type {integer,float}] [-j jobs] <dataset> <command> [<command_args>...]
```

This script obtains all columns listed in `tables.txt` and `{type}_columns` and runs the specified command for each column in parallel. The default type is integer. For example, to run `tree -h` for all columns in the SSB dataset serially, run:

```bash
./scripts/foreach.py -j 1 -- ssb tree -h
```

## Preparing Datasets

### SSB

SSB scale factor defaults to 100. To change this, edit `./scripts/ssb/scale_factor.txt`.

To generate the SSB dataset, run:

```bash
./scripts/ssb/generate.sh
```

### Public BI

Download the Public BI dataset, and place them under `./data/public_bi`.

## Converting Datasets to Data Files

Run `./scripts/<dataset>/convert.sh $(./scripts/<dataset>/dir.sh <table_name> <column_number>)` to generate the raw data files `raw.csv`, `raw.dat`, `schema.json`, and `schema.yaml` for the specified column. For example, to convert column 22 of the `RealEstate1_1` table in the `public_bi` dataset, run:

```bash
./scripts/public_bi/convert.sh $(./scripts/public_bi/dir.sh RealEstate1_1 22)
```

To parallelize this process, you can use `./scripts/foreach.py`. For example, to convert all integer columns in the `public_bi` dataset, run:

```bash
./scripts/foreach.py public_bi ./scripts/public_bi/convert.sh
```

To convert the Public BI float columns for floating-point benchmark, run:

```bash
./scripts/foreach.py --type float public_bi ./scripts/public_bi/convert_float.sh
```

### TL;DR

```bash
for DATASET in public_bi ssb; do
  ./scripts/foreach.py "${DATASET}" "./scripts/${DATASET}/convert.sh"
done
./scripts/foreach.py --type float public_bi ./scripts/public_bi/convert_float.sh
```

## Compress

**Adding New Fusions**: When you are adding a *new scheme* or compressing *new datasets*, you might want to add new fusions. But since we have an SMEM-aware compression algorithm, it might reject a good cascade simply because no appropriate fusion exists in the list. To avoid this, you should set the environment variable `CASDEC_BUFFER_OUTLIER_MAJORITY_PERCENTAGE=100` before running the compression script to disable the outlier detection so that the compressor optimizes for size only. Then, you collect statistics using `./scripts/ours/statistics_collect.sh`, to see failed fusions that look like `numFailed...`. Then, add the missing fusions to `./include/casdec/plan/op.hpp`. After that, unset `CASDEC_BUFFER_OUTLIER_MAJORITY_PERCENTAGE` and rerun the compression.

When you are running in a container that has restricted number of CPUs compared with the number of physical cores, you should set `NPROCS` to your available CPU cores when running scripts in `./scripts/tldr`. When you are running `./scripts/foreach.py` directly, set appropriate `-j` value and set `OMP_NUM_THREADS` to your available CPU cores to control the number of threads used for compression.

### TL;DR

```bash
for DATASET in public_bi ssb; do
  ./scripts/foreach.py -j 8 -- "${DATASET}" ./scripts/btrblocks/compress.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/fastlanes_cpu/compress.sh
  ./scripts/foreach.py -j 32 -- "${DATASET}" ./scripts/fastlanes_gpu/compress.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/nvcomp/compress.sh
  ./scripts/foreach.py -j 3 -- "${DATASET}" ./scripts/ours/compress.sh
  ./scripts/foreach.py -j 32 -- "${DATASET}" ./scripts/tile_based/compress.sh
  ./scripts/compression_collect.sh "${DATASET}"
  ./scripts/compression_plot.py "${DATASET}"
  ./scripts/ours/statistics_collect.sh "${DATASET}"
done
```

To update plans without redoing the whole compression, run `./scripts/foreach.py -a=--update-plan -j 3 "${DATASET}" ./scripts/ours/compress.sh`.

## Decompress

### TL;DR

```bash
for DATASET in public_bi ssb; do
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/nvcomp/decompress.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/fastlanes_gpu/decompress.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/ours/decompress.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/tile_based/decompress.sh
  ./scripts/decompression_collect.sh "${DATASET}"
  ./scripts/cdf_plot.py decompression "${DATASET}"
  ./scripts/performance_vs_compression_plot.py decompression "${DATASET}"
done
```

## Aggregate

```bash
for DATASET in public_bi ssb; do
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/fastlanes_gpu/aggregate.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/ours/aggregate.sh
  ./scripts/foreach.py -j 1 -- "${DATASET}" ./scripts/tile_based/aggregate.sh
  ./scripts/aggregation_collect.sh "${DATASET}"
  ./scripts/cdf_plot.py aggregation "${DATASET}"
  ./scripts/performance_vs_compression_plot.py aggregation "${DATASET}"
done
```

## SSB `lo_orderdate` Aligned-Decompression Ablation

Compress the column.

```bash
COLUMN_DIR="$(./scripts/ssb/dir.sh lo orderdate)"

./scripts/ours/compress.sh "$COLUMN_DIR"
./scripts/ours_nofusion/compress.sh "$COLUMN_DIR"
./scripts/ours_nobufreuse/compress.sh "$COLUMN_DIR"
./scripts/ours_novarlen/compress.sh "$COLUMN_DIR"
./scripts/fastlanes_gpu/compress.sh "$COLUMN_DIR"
./scripts/tile_based/compress.sh "$COLUMN_DIR"
```

Run correctness tests.

```bash
./scripts/ours_unaligned/decompress.sh "$COLUMN_DIR"
```

Run Nsight Compute benchmarks and plot.

```bash
./scripts/ssb/ncu_bench.py
./scripts/ssb/ncu_plot.py
```

The output is `./data/ssb_plots/ncu/ncu.pdf`.

## Floating-Point Tests

```bash
./scripts/foreach.py --type float -- public_bi ./scripts/galp/compress.sh
./scripts/foreach.py --type float -j 1 -- public_bi ./scripts/galp/decompress.sh
./scripts/foreach.py --type float -j 1 -- public_bi ./scripts/galp/aggregate.sh
./scripts/foreach.py --type float -j 3 -- public_bi ./scripts/ours_float/compress.sh
./scripts/foreach.py --type float -j 1 -- public_bi ./scripts/ours_float/decompress.sh
./scripts/foreach.py --type float -j 1 -- public_bi ./scripts/ours_float/aggregate.sh
./scripts/compression_collect.sh --type float public_bi
./scripts/decompression_collect.sh --type float public_bi
./scripts/aggregation_collect.sh --type float public_bi
./scripts/compression_plot.py --type float public_bi
./scripts/cdf_plot.py --type float decompression public_bi
./scripts/cdf_plot.py --type float aggregation public_bi
./scripts/performance_vs_compression_plot.py --type float decompression public_bi
./scripts/performance_vs_compression_plot.py --type float aggregation public_bi
```
