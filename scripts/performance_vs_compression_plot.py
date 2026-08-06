#!/usr/bin/env python3

import argparse
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from easypyplot import pdf

from plot_common import get_name, get_color, require_performance_data, require_size_data

INTEGER_ALGOS_DECOMPRESSION = [
  "ours",
  "fastlanes_gpu",
  "tile_based",
  "nvcomp",
]

INTEGER_ALGOS_AGGREGATION = [
  "ours",
  "fastlanes_gpu",
  "tile_based",
]

FLOAT_ALGOS = [
  "galp",
  "ours_float",
]

SPEEDUP_LIMIT = 2.0
COMPRESSION_RATIO_LOWER_LIMIT = 0.8
COMPRESSION_RATIO_UPPER_LIMIT = 10.0

def baseline_for(data_type: str) -> str:
  match data_type:
    case "integer":
      return "fastlanes_gpu"
    case "float":
      return "galp"
  raise ValueError(f"Unknown data type: {data_type}")

def algos_for(mode: str, data_type: str) -> List[str]:
  match data_type:
    case "integer":
      match mode:
        case "decompression":
          return INTEGER_ALGOS_DECOMPRESSION
        case "aggregation":
          return INTEGER_ALGOS_AGGREGATION
    case "float":
      return FLOAT_ALGOS
  raise ValueError(f"Unknown mode/data type: {mode}/{data_type}")

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(
    description="Analyze compression ratios from a CSV file."
  )
  p.add_argument(
    "mode",
    type=str,
    choices=["decompression", "aggregation", "both"],
    help="Mode to analyze (determines required columns and algorithms)",
  )
  p.add_argument(
    "dataset",
    type=str,
    choices=["public_bi", "ssb"],
    help="Dataset to analyze (determines default CSV path)",
  )
  p.add_argument(
    "--type",
    type=str,
    choices=["integer", "float"],
    default="integer",
    help="Data type to plot.",
  )
  return p.parse_args(argv)

def validate_columns(algos: List[str], df: pd.DataFrame) -> None:
  required_columns = ["table_name", "column_number"]
  for algo in algos:
    required_columns.append(f"{algo}_size")
    required_columns.append(f"{algo}_speed")
  missing = [c for c in required_columns if c not in df.columns]
  if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

def add_better_arrow(ax: plt.Axes) -> None:
  bbox_props = {
    "boxstyle": "rarrow",
    "facecolor": (1.0, 1.0, 1.0),
    "edgecolor": "black",
    # "lw": 2,
  }
  ax.text(
      0.92,
      0.85,
      "Better",
      ha="center",
      va="center",
      rotation=45,
      size=10,
      bbox=bbox_props,
      transform=ax.transAxes,
  )

def draw_performance_vs_compression(
  ax: plt.Axes,
  df: pd.DataFrame,
  algos: List[str],
  mode: str,
  baseline: str,
  out: str,
  *,
  show_xlabel: bool = True,
  show_legend: bool = True,
) -> None:
  require_size_data(df, algos, f"{mode} vs compression plot {out}")
  require_performance_data(df, algos, f"{mode} vs compression plot {out}")

  # Plot each non-baseline algorithm
  markers = ["o", "s", "D", "^", "v", "x"]

  for marker_idx, algo in enumerate(algos):
    if algo == baseline:
      continue

    # Compute ratios
    x = df[f"{baseline}_size"] / df[f"{algo}_size"]
    y = df[f"{algo}_speed"] / df[f"{baseline}_speed"]

    ax.scatter(
      x,
      y,
      label=get_name(algo),
      marker=markers[marker_idx % len(markers)],
      color=get_color(algo),
      zorder=len(algos) - marker_idx,
      alpha=0.7,
      edgecolors="none",
      s=10,
    )

  # Reference lines at 1x
  ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
  ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)

  if show_xlabel:
    ax.set_xlabel(f"Normalized Compression Ratio")
  ax.set_ylabel(f"Normalized {mode.capitalize()} Speed")
  ax.set_xscale("log", base=2)
  ax.set_xlim(COMPRESSION_RATIO_LOWER_LIMIT, COMPRESSION_RATIO_UPPER_LIMIT)
  ax.set_ylim(0, SPEEDUP_LIMIT)
  if show_legend:
    ax.legend(loc="upper left")
  ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
  # ax.set_title(f"{mode.capitalize()} Speed vs Compressed Size")

  add_better_arrow(ax)

def plot_performance_vs_compression(
  df: pd.DataFrame,
  algos: List[str],
  mode: str,
  baseline: str,
  out: str,
) -> None:
  pdfpage, fig = pdf.plot_setup(out, figsize=(5, 3))
  ax = fig.gca()
  draw_performance_vs_compression(ax, df, algos, mode, baseline, out)

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved plot to {out}")

def plot_both_performance_vs_compression(
  dfs: Dict[str, pd.DataFrame],
  algos_by_mode: Dict[str, List[str]],
  baseline: str,
  out: str,
) -> None:
  pdfpage, fig = pdf.plot_setup(out, figsize=(5, 4.2))
  top_ax, bottom_ax = fig.subplots(2, 1, sharex=True)

  draw_performance_vs_compression(
    top_ax,
    dfs["decompression"],
    algos_by_mode["decompression"],
    "decompression",
    baseline,
    out,
    show_xlabel=False,
  )
  draw_performance_vs_compression(
    bottom_ax,
    dfs["aggregation"],
    algos_by_mode["aggregation"],
    "aggregation",
    baseline,
    out,
    show_legend=False,
  )
  top_ax.tick_params(labelbottom=False)

  plt.tight_layout(h_pad=0.2)
  pdf.plot_teardown(pdfpage)
  print(f"Saved plot to {out}")

# compression_ratio: raw_size / compressed_size
# speed: tuples/sec
# time = 1 / speed + compressed_size / pcie_bandwidth
def time_coprocessor_model(compression_ratio: float, speed: float) -> float:
  pcie_bandwidth = 64e9  # PCIe 5.0 x16, 64 GB/s
  size_per_tuple = 4.0 # one word
  time_per_tuple = 1.0 / speed + size_per_tuple / compression_ratio / pcie_bandwidth
  return time_per_tuple

def plot_ssb_novarlen_scatter(df: pd.DataFrame, mode: str, out_path: str) -> None:
  algos = [
    "ours",
    "fastlanes_gpu",
    "tile_based",
    "ours_novarlen",
  ]

  selected_cols = [
    'orderdate',
    'custkey',
  ]

  subset = (
    df[(df["table_name"] == "lo") & (df["column_number"].isin(selected_cols))]
      .sort_values(["table_name", "column_number"])
      .reset_index(drop=True)
  )
  missing_cols = [
    col
    for col in selected_cols
    if not ((subset["table_name"] == "lo") & (subset["column_number"] == col)).any()
  ]
  if missing_cols:
    raise ValueError(f"SSB varlen scatter {out_path} missing columns: {missing_cols}")
  require_size_data(subset, algos, f"SSB varlen scatter {out_path}")
  require_performance_data(subset, algos, f"SSB varlen scatter {out_path}")

  # Pre-compute compression ratios
  for algo in algos:
    if f"{algo}_size" in subset.columns:
      subset[f"{algo}_ratio"] = subset["raw_size"] / subset[f"{algo}_size"]

  pdfpage, fig = pdf.plot_setup(out_path, figsize=(5, 3))
  ax = fig.gca()

  markers = ["o", "s", "D", "^", "v", "x"]
  line_styles = ["-", "-.", ":", "--"]

  for marker_idx, algo in enumerate(algos):
    for col_idx, col in enumerate(selected_cols):
      mask = subset["column_number"] == col

      x = subset.loc[mask, f"{algo}_ratio"]
      y = subset.loc[mask, f"{algo}_speed"]

      sc = ax.scatter(
        x,
        y,
        marker=markers[marker_idx % len(markers)],
        color=get_color(algo),
        alpha=0.7,
        edgecolors="black",
        linewidths=1.5,
        s=100,
        zorder=3,
      )
      sc.set_linestyle(line_styles[col_idx % len(line_styles)])

  ax.set_xlim(1, None)
  ax.set_ylim(0, None)

  ax.set_xlabel("Compression Ratio")
  ax.set_ylabel("Decompression Speed (Aggregation)\n(elements/sec)")

  handles = []
  for marker_idx, algo in enumerate(algos):
    h = ax.scatter(
      [], [],
      marker=markers[marker_idx % len(markers)],
      color=get_color(algo),
      edgecolors="none",
      label=get_name(algo),
    )
    handles.append(h)
  for col_idx, col in enumerate(selected_cols):
    h = ax.scatter(
      [], [],
      marker='o',
      edgecolors='black',
      facecolors='none',
      linewidths=1.5,
      label=f"$\\mathtt{{lo\\_{col}}}$",
    )
    h.set_linestyle(line_styles[col_idx % len(line_styles)])
    handles.append(h)
  ax.legend(handles=handles, loc="upper left")

  ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
  # ax.set_title(f"{mode.capitalize()} Speed vs Compression Ratio of Selected Columns")

  # Add "Better" arrow
  bbox_props = {
    "boxstyle": "rarrow",
    "facecolor": (1.0, 1.0, 1.0),
    "edgecolor": "black",
    # "lw": 2,
  }
  ax.text(
      0.90,
      0.85,
      "Better",
      ha="center",
      va="center",
      rotation=45,
      size=10,
      bbox=bbox_props,
      transform=ax.transAxes,
  )

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved plot to {out_path}")

def load_performance_vs_compression_data(
  dataset: str,
  mode: str,
  suffix: str,
  algos: List[str],
) -> pd.DataFrame:
  csv_compression = f"./data/{dataset}_plots/compression{suffix}_results.csv"
  csv_performance = f"./data/{dataset}_plots/{mode}{suffix}_results.csv"

  df_compression = pd.read_csv(csv_compression)
  df_performance = pd.read_csv(csv_performance)
  df = pd.merge(
    df_performance,
    df_compression,
    on=["table_name", "column_number"],
    how="outer",
    indicator=True,
  )
  missing_merge = df["_merge"] != "both"
  if missing_merge.any():
    rows = (
      df.loc[missing_merge, ["table_name", "column_number", "_merge"]]
        .head(10)
        .to_string(index=False)
    )
    raise ValueError(
      f"Error: {csv_performance} and {csv_compression} have mismatched rows; "
      f"{int(missing_merge.sum())} affected rows\n{rows}"
    )
  df = df.drop(columns=["_merge"])
  validate_columns(algos, df)
  return df

def main():
  args = parse_args()
  suffix = "_float" if args.type == "float" else ""
  baseline = baseline_for(args.type)

  if args.mode == "both":
    modes = ["decompression", "aggregation"]
    algos_by_mode = {mode: algos_for(mode, args.type) for mode in modes}
    dfs = {
      mode: load_performance_vs_compression_data(
        args.dataset,
        mode,
        suffix,
        algos_by_mode[mode],
      )
      for mode in modes
    }
    out = f"./data/{args.dataset}_plots/both{suffix}_vs_compression.pdf"
    plot_both_performance_vs_compression(dfs, algos_by_mode, baseline, out)
    return

  algos = algos_for(args.mode, args.type)
  df = load_performance_vs_compression_data(args.dataset, args.mode, suffix, algos)
  out = f"./data/{args.dataset}_plots/{args.mode}{suffix}_vs_compression.pdf"
  plot_performance_vs_compression(df, algos, args.mode, baseline, out)

  # Plot SSB novarlen scatter plot
  if args.type == "integer" and args.dataset == "ssb":
    plot_ssb_novarlen_scatter(df, args.mode, out_path=f"./data/ssb_plots/ssb_{args.mode}_varlen.pdf")

if __name__ == "__main__":
  main()
