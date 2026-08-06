#!/usr/bin/env python3

import argparse
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from easypyplot import pdf

from plot_common import get_name, get_color, require_size_data

INTEGER_ALGOS = [
  "ours",
  "ours_novarlen",
  "ours_nopad",
  "fastlanes_gpu",
  "tile_based",
  "nvcomp",
  "fastlanes_cpu",
  "btrblocks",
]

FLOAT_ALGOS = [
  "galp",
  "ours_float",
]

ALGOS = INTEGER_ALGOS
REQUIRED_COLUMNS: List[str] = []

def set_plot_type(data_type: str) -> str:
  global ALGOS, REQUIRED_COLUMNS
  match data_type:
    case "integer":
      ALGOS = INTEGER_ALGOS
      suffix = ""
    case "float":
      ALGOS = FLOAT_ALGOS
      suffix = "_float"
    case _:
      raise ValueError(f"Unknown data type: {data_type}")
  REQUIRED_COLUMNS = ["table_name", "column_number", "raw_size"]
  for algo in ALGOS:
    REQUIRED_COLUMNS.append(f"{algo}_size")
  return suffix

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(
    description="Analyze compression ratios from a CSV file."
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

def validate_columns(df: pd.DataFrame) -> None:
  missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
  if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

def plot_cdf(
  df: pd.DataFrame,
  algos: List[str],
  out_path: Optional[str] = None,
) -> None:
  # Compute and plot empirical CDFs for compression rates of each algorithm
  require_size_data(df, algos, f"CDF plot {out_path}")
  pdfpage, fig = pdf.plot_setup(out_path, figsize=(5, 3))
  ax = fig.gca()

  for i, algo in enumerate(algos):
    # Keep rows where raw and algo sizes are present
    col = f"{algo}_size"
    sub = df[[col, "raw_size"]]

    rates = (sub["raw_size"] / sub[col]).to_numpy()
    N = len(rates)
    x_sorted = np.sort(rates)

    y = np.arange(1, x_sorted.size + 1) / N
    ax.step(x_sorted, y, where="post", label=get_name(algo), color=get_color(algo), zorder=len(algos) - i, linewidth=1.5)

  ax.set_xscale("log", base=2)
  ax.set_xlim(0.99, 100.0)
  ax.set_ylim(0.0, 1.0)
  ax.set_xlabel("Compression Ratio")
  ax.set_ylabel("Cumulative Distribution (CDF)")
  # ax.set_title("CDF of Compression Rates by Algorithm")
  ax.grid(True, linestyle="--", alpha=0.4)
  ax.legend(loc="upper left")

  # Add "Better" arrow
  bbox_props = {
    "boxstyle": "rarrow",
    "facecolor": (1.0, 1.0, 1.0),
    "edgecolor": "black",
    # "lw": 2,
  }
  ax.text(
      0.80,
      0.30,
      "Better",
      ha="center",
      va="center",
      rotation=-45,
      size=10,
      bbox=bbox_props,
      transform=ax.transAxes,
  )

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved compression CDF plot to: {out_path}")

def format_ratio(x: float) -> str:
  # Keep 3 significant decimal figures
  return f"{x:.3g}"

def compression_summary_row(df: pd.DataFrame, algo: str) -> Dict[str, float | int | str]:
  size_col = f"{algo}_size"
  raw = pd.to_numeric(df["raw_size"], errors="coerce")
  size = pd.to_numeric(df[size_col], errors="coerce")
  raw_complete = len(df) > 0 and raw.notna().all() and (raw > 0).all()
  complete = raw_complete and size.notna().all() and (size >= 0).all()
  raw_sum = raw.sum() if raw_complete else np.nan
  compressed_sum = size.sum() if complete else np.nan
  ratio = (
    np.inf if complete and compressed_sum == 0
    else raw_sum / compressed_sum if complete
    else np.nan
  )
  return {
    "algo": algo,
    "num_columns": len(df),
    "raw_size": int(raw_sum) if pd.notna(raw_sum) else np.nan,
    "compressed_size": int(compressed_sum) if pd.notna(compressed_sum) else np.nan,
    "compression_ratio": ratio,
  }

def summarize_compression(df: pd.DataFrame, out_path: str) -> Dict[str, float]:
  rows = []
  for algo in ALGOS:
    size = pd.to_numeric(df[f"{algo}_size"], errors="coerce")
    if not size.notna().any():
      continue
    require_size_data(df, [algo], f"compression summary {out_path}")
    row = compression_summary_row(df, algo)
    if pd.notna(row["compression_ratio"]):
      rows.append(row)
  pd.DataFrame(rows).to_csv(out_path, index=False)
  print(f"Wrote compression summary to {out_path}")
  print("Average compression ratio across algorithms:")
  for row in rows:
    print(f"- {get_name(row['algo'])}: {format_ratio(row['compression_ratio'])} ({row['compressed_size']} bytes)")
  return {
    str(row["algo"]): float(row["compression_ratio"])
    for row in rows
  }

def summarize_fastlanes_cpu_improvement(df: pd.DataFrame, out_path: str) -> None:
  required = ["table_name", "column_number", "ours_size", "fastlanes_cpu_size"]
  if any(col not in df.columns for col in required):
    return
  require_size_data(df, ["ours", "fastlanes_cpu"], f"FastLanes-CPU improvement analysis {out_path}")
  tmp = df[required].copy()
  tmp["ours_size"] = pd.to_numeric(tmp["ours_size"], errors="coerce")
  tmp["fastlanes_cpu_size"] = pd.to_numeric(tmp["fastlanes_cpu_size"], errors="coerce")
  tmp["ratio_fastlanes_cpu_ours"] = np.where(
    tmp["ours_size"] == 0,
    np.inf,
    tmp["fastlanes_cpu_size"] / tmp["ours_size"],
  )
  tmp["diff_ours_fastlanes_cpu"] = tmp["ours_size"] - tmp["fastlanes_cpu_size"]
  summary = tmp.sort_values("ratio_fastlanes_cpu_ours", ascending=False)
  summary.insert(0, "rank", np.arange(1, len(summary) + 1))
  summary.to_csv(out_path, index=False)
  print(f"Wrote FastLanes-CPU improvement analysis to {out_path}")
  print("\nTop-10 columns by (ours_size - fastlanes_cpu_size):")
  for _, r in tmp.nlargest(min(10, len(tmp)), "diff_ours_fastlanes_cpu").iterrows():
    print(f"- {r['table_name']}[{r['column_number']}]: {int(r['diff_ours_fastlanes_cpu'])} bytes (ours={int(r['ours_size'])}, fastlanes_cpu={int(r['fastlanes_cpu_size'])})")
  print("\nTop-10 columns by (fastlanes_cpu_size / ours_size):")
  for _, r in summary.head(10).iterrows():
    print(f"- {r['table_name']}[{r['column_number']}]: {format_ratio(r['ratio_fastlanes_cpu_ours'])}x (fastlanes_cpu={int(r['fastlanes_cpu_size'])}, ours={int(r['ours_size'])})")

def plot_bars(averages: Dict[str, float], out_path: str) -> None:
  pdfpage, fig = pdf.plot_setup(out_path, figsize=(5, 3))
  ax = fig.gca()

  algos_to_plot = [algo for algo in ALGOS if algo in averages]
  names = [get_name(algo) for algo in algos_to_plot]
  values = [averages[algo] for algo in algos_to_plot]
  colors = [get_color(algo) for algo in algos_to_plot]

  x = np.arange(len(algos_to_plot))
  bars = ax.bar(x, values, color=colors)

  ax.set_xticks(x)
  ax.set_xticklabels(names, rotation=30, ha="right")
  ax.set_ylabel("Compression Ratio")
  ax.grid(axis="y", linestyle="--", alpha=0.4)

  # Add numbers above bars
  for bar, val in zip(bars, values):
    height = bar.get_height()
    ax.text(
      bar.get_x() + bar.get_width() / 2.0,
      height,
      f"{val:.2f}",
      ha="center",
      va="bottom",
      fontsize=9
    )

  # Increase y-limit slightly to accommodate text
  ax.set_ylim(0, max(values) * 1.15)

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved compression bar chart to: {out_path}")

def compute_histogram_y_break(counts: np.ndarray) -> Optional[Tuple[float, float]]:
  positive_counts = np.sort(counts[counts > 0].astype(float))
  if positive_counts.size < 3:
    return None

  gaps = np.diff(positive_counts)
  if gaps.size == 0:
    return None

  gap_idx = int(np.argmax(gaps))
  other_gap_sum = gaps.sum() - gaps[gap_idx]
  if gaps[gap_idx] <= other_gap_sum:
    return None

  lower_count = positive_counts[gap_idx]
  upper_count = positive_counts[gap_idx + 1]
  non_break_gaps = np.delete(gaps, gap_idx)
  positive_non_break_gaps = non_break_gaps[non_break_gaps > 0]
  default_gap_margin = gaps[gap_idx] / (positive_counts.size + 1)
  if positive_non_break_gaps.size > 0:
    gap_margin = min(positive_non_break_gaps.mean(), default_gap_margin)
  else:
    gap_margin = default_gap_margin
  break_low = lower_count + gap_margin
  break_high = upper_count - gap_margin
  if break_low >= break_high:
    return None
  return break_low, break_high

def auto_subplots_adjust(fig: plt.Figure, axes: List[plt.Axes]) -> None:
  """Set subplot margins from rendered tick/label extents."""
  fig.canvas.draw()
  renderer = fig.canvas.get_renderer()
  fig_width, fig_height = fig.get_size_inches() * fig.dpi
  pad = plt.rcParams["font.size"] * fig.dpi / 72.0

  left_pad = right_pad = bottom_pad = top_pad = 0.0
  for ax in axes:
    axes_bbox = ax.get_window_extent(renderer)
    tight_bbox = ax.get_tightbbox(renderer)
    left_pad = max(left_pad, axes_bbox.x0 - tight_bbox.x0)
    right_pad = max(right_pad, tight_bbox.x1 - axes_bbox.x1)
    bottom_pad = max(bottom_pad, axes_bbox.y0 - tight_bbox.y0)
    top_pad = max(top_pad, tight_bbox.y1 - axes_bbox.y1)

  left = max(0.0, (left_pad + pad) / fig_width)
  right = min(1.0, 1.0 - (right_pad + pad) / fig_width)
  bottom = max(0.0, (bottom_pad + pad) / fig_height)
  top = min(1.0, 1.0 - (top_pad + pad) / fig_height)
  assert left < right
  assert bottom < top
  fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)

def get_visible_major_tick_step(ax: plt.Axes) -> float:
  ax.figure.canvas.draw()
  y_min, y_max = ax.get_ylim()
  visible_ticks = ax.get_yticks()
  visible_ticks = visible_ticks[
    (visible_ticks >= y_min) &
    (visible_ticks <= y_max)
  ]
  positive_diffs = np.diff(visible_ticks)
  positive_diffs = positive_diffs[positive_diffs > 0]
  assert positive_diffs.size > 0
  return float(positive_diffs[0])

def sync_broken_y_ticks(
  top_ax: plt.Axes,
  bottom_ax: plt.Axes,
) -> None:
  tick_step = get_visible_major_tick_step(bottom_ax)
  bottom_ax.yaxis.set_major_locator(mticker.MultipleLocator(tick_step))
  top_ax.yaxis.set_major_locator(mticker.MultipleLocator(tick_step))

def draw_ratio_histogram(
  ax: plt.Axes,
  counts: np.ndarray,
  bin_edges: np.ndarray,
) -> None:
  ax.bar(
    bin_edges[:-1],
    counts,
    width=np.diff(bin_edges),
    align="edge",
    color=get_color("ours"),
    alpha=0.85,
  )
  ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
  ax.grid(axis="y", linestyle="--", alpha=0.4)
  ax.set_xlim(bin_edges[0], bin_edges[-1])

def plot_public_bi_ratio_histogram(
  df: pd.DataFrame,
  baseline_algo: str,
  out_path: str,
) -> None:
  # Histogram of (ours compression ratio / baseline compression ratio)
  # = (raw/ours_size) / (raw/baseline_size) = baseline_size / ours_size
  baseline_col = f"{baseline_algo}_size"
  required = ["ours_size", baseline_col]
  require_size_data(
    df,
    ["ours", baseline_algo],
    f"Public BI ratio histogram {out_path}",
  )

  tmp = df[required].apply(pd.to_numeric, errors="coerce")
  if tmp.empty:
    print(f"No valid rows for Public BI {baseline_algo} histogram plot.")
    return

  ratio = tmp[baseline_col] / tmp["ours_size"]
  if not np.isfinite(ratio).all():
    raise ValueError(f"Public BI {baseline_algo} histogram has infinite ratios.")
  counts, bin_edges = np.histogram(ratio.to_numpy(), bins=40)
  y_break = compute_histogram_y_break(counts)

  pdfpage, fig = pdf.plot_setup(out_path, figsize=((5, 3) if y_break is None else (5, 2)))
  if y_break is None:
    ax = fig.gca()
    draw_ratio_histogram(ax, counts, bin_edges)
    ax.set_ylabel("Count")
    ax.set_xlabel(f"{get_name('ours')} / {get_name(baseline_algo)} Compression Ratio")
    plt.tight_layout()
  else:
    break_low, break_high = y_break
    fig.clear()
    top_ax, bottom_ax = fig.subplots(
      2,
      1,
      sharex=True,
      gridspec_kw={"height_ratios": [1, 3], "hspace": 0.08},
    )
    draw_ratio_histogram(top_ax, counts, bin_edges)
    draw_ratio_histogram(bottom_ax, counts, bin_edges)

    bottom_ax.set_ylim(0, break_low)
    top_ax.set_ylim(break_high, counts.max() + (counts.max() - break_high) * 0.5)
    top_ax.spines["bottom"].set_visible(False)
    bottom_ax.spines["top"].set_visible(False)
    top_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    bottom_ax.set_xlabel(f"Compression Ratio Improvement")
    bottom_ax.set_ylabel("Count")

    marker_args = dict(
      marker=[(-1, -0.5), (1, 0.5)],
      markersize=7,
      linestyle="none",
      color="black",
      mec="black",
      mew=1,
      clip_on=False,
    )
    top_ax.plot([0, 1], [0, 0], transform=top_ax.transAxes, **marker_args)
    bottom_ax.plot([0, 1], [1, 1], transform=bottom_ax.transAxes, **marker_args)
    auto_subplots_adjust(fig, [top_ax, bottom_ax])
    sync_broken_y_ticks(top_ax, bottom_ax)
    auto_subplots_adjust(fig, [top_ax, bottom_ax])
  pdf.plot_teardown(pdfpage)
  print(f"Saved Public BI ratio histogram to: {out_path}")

def attach_stats(df: pd.DataFrame, dataset: str, suffix: str = "") -> pd.DataFrame:
  def get_ours_stats_dict(table_name: str, column_number: str) -> Dict[str, int]:
    stats_file = f"./data/{dataset}/{table_name}/{column_number}/ours{suffix}/stats.txt"
    stats = {}
    num_failed = 0
    with open(stats_file, 'r') as f:
      for line in f:
        key, value = line.strip().split(',')
        if key.startswith("numFailed:"):
          num_failed += int(value)
          continue
        stats[f"{key}{suffix}"] = int(value)
    stats[f"numFailed{suffix}"] = num_failed
    return stats
  ours_stats_example = get_ours_stats_dict("RealEstate1_1", "22")
  ours_stats_keys = list(ours_stats_example.keys())
  def get_ours_stats_list(table_name: str, column_number: str) -> pd.Series:
    stats = get_ours_stats_dict(table_name, column_number)
    assert list(stats.keys()) == ours_stats_keys
    return pd.Series(stats.values())
  tmp = df.copy()
  tmp[ours_stats_keys] = tmp.apply(lambda row: get_ours_stats_list(row['table_name'], row['column_number']), axis=1)
  return tmp

def summarize_varlen(df_stats: pd.DataFrame, out_path: str) -> None:
  # Record number of items
  num_columns = len(df_stats)
  varlen_rows = df_stats[
    (df_stats["numNumLevels[1]"] < df_stats["numChunks"])
  ]
  num_varlen = len(varlen_rows)
  algos = [algo for algo in ALGOS if f"{algo}_size" in df_stats.columns]
  rows = []
  for algo in algos:
    size = pd.to_numeric(varlen_rows[f"{algo}_size"], errors="coerce")
    if not size.notna().any():
      continue
    require_size_data(varlen_rows, [algo], f"varlen compression summary {out_path}")
    row = compression_summary_row(varlen_rows, algo)
    if pd.isna(row["compression_ratio"]):
      continue
    rows.append({
      "algo": row["algo"],
      "num_columns": num_columns,
      "num_varlen_columns": num_varlen,
      "varlen_fraction": num_varlen / num_columns if num_columns else np.nan,
      "raw_size": row["raw_size"],
      "compressed_size": row["compressed_size"],
      "compression_ratio": row["compression_ratio"],
    })
  pd.DataFrame(rows).to_csv(out_path, index=False)
  print(f"Wrote varlen compression analysis to {out_path}")
  print(f"\nAblation: {num_varlen} out of {num_columns} columns ({num_varlen / num_columns:.2%}) can be variable-length-compressed. Average compression ratio across algorithms:")
  for row in rows:
    print(f"- {get_name(row['algo'])}: {format_ratio(row['compression_ratio'])} ({row['compressed_size']} bytes)")

def plot_ssb_novarlen_bar_chart(df: pd.DataFrame, out_path: str) -> None:
  selected_algos = [
    "fastlanes_cpu",
    "fastlanes_gpu",
    "tile_based",
    "ours",
    "ours_novarlen",
  ]

  selected_cols = [
    'orderdate',
    'custkey',
  ]

  subset = (
    df[df["table_name"] == "lo"]
      .sort_values(["table_name", "column_number"])
      .reset_index(drop=True)
  )
  if selected_cols:
    subset = subset[subset["column_number"].isin(selected_cols)]
  if subset.empty:
    print("No 'lo' rows matching selected columns to plot.")
    return
  require_size_data(subset, selected_algos, f"SSB varlen bar chart {out_path}")

  labels = [
    f"{tbl}_{col}"
    for tbl, col in zip(subset["table_name"], subset["column_number"])
  ]

  fig_width = max(6, len(labels) * 0.6)
  pdfpage, fig = pdf.plot_setup(out_path, figsize=(fig_width, 4.5))
  ax = fig.gca()

  x = np.arange(len(labels), dtype=float)
  width = 0.12
  center_shift = width * (len(selected_algos) - 1) / 2

  for idx, algo in enumerate(selected_algos):
    values = subset["raw_size"] / subset[f"{algo}_size"]
    ax.bar(
      x - center_shift + idx * width,
      values,
      width,
      label=get_name(algo),
      color=get_color(algo)
    )

  ax.set_ylabel("Compression Ratio")
  ax.set_xticks(x)
  ax.set_xticklabels(labels, rotation=45, ha="right")
  # ax.set_title("SSB LINEORDER Compression Ratios")
  ax.grid(axis="y", linestyle="--", alpha=0.3)
  ax.legend()

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved SSB bar chart to: {out_path}")

def main():
  args = parse_args()
  suffix = set_plot_type(args.type)
  args.csv = f"./data/{args.dataset}_plots/compression{suffix}_results.csv"
  args.out = f"./data/{args.dataset}_plots/compression{suffix}_cdf.pdf"

  df = pd.read_csv(args.csv)

  validate_columns(df)
  analysis_prefix = f"./data/{args.dataset}_plots/compression{suffix}"
  averages = summarize_compression(df, f"{analysis_prefix}_summary.csv")

  if args.dataset == "public_bi":
    cdf_algos = ALGOS
    if args.type == "integer":
      cdf_algos = [
        "ours",
        "fastlanes_gpu",
        "tile_based",
        "nvcomp",
        "fastlanes_cpu",
        "btrblocks",
      ]
    plot_cdf(df, algos=cdf_algos, out_path=args.out)

  plot_bars(averages, out_path=f"./data/{args.dataset}_plots/compression{suffix}_bars.pdf")

  if args.type == "float":
    return

  summarize_fastlanes_cpu_improvement(
    df,
    f"./data/{args.dataset}_plots/compression_fastlanes_cpu_improvement.csv",
  )

  if args.dataset == "public_bi":
    df_stats = attach_stats(df, dataset=args.dataset)
    summarize_varlen(
      df_stats,
      f"./data/{args.dataset}_plots/compression_varlen_summary.csv",
    )

  # Plot SSB novarlen bar chart
  if args.dataset == "ssb":
    plot_ssb_novarlen_bar_chart(df, out_path=f"./data/ssb_plots/ssb_compression_varlen.pdf")

  if args.dataset == "public_bi":
    plot_public_bi_ratio_histogram(
      df,
      baseline_algo="fastlanes_cpu",
      out_path="./data/public_bi_plots/compression_ratio_hist_ours_over_fastlanes_cpu.pdf",
    )
    plot_public_bi_ratio_histogram(
      df,
      baseline_algo="ours_fastlanes_cpu_trees",
      out_path="./data/public_bi_plots/compression_ratio_hist_ours_over_ours_fastlanes_cpu_trees.pdf",
    )

if __name__ == "__main__":
  main()
