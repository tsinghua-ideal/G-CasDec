#!/usr/bin/env python3

import argparse
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from easypyplot import pdf

from plot_common import get_name, get_color, require_performance_data

INTEGER_ALGOS_DECOMPRESSION = [
  "ours",
  "ours_nobufreuse",
  "ours_nofusion",
  "fastlanes_gpu",
  "tile_based",
  "nvcomp",
]

INTEGER_ALGOS_AGGREGATION = [
  "ours",
  "ours_nobufreuse",
  "ours_nofusion",
  "fastlanes_gpu",
  "tile_based",
]

FLOAT_ALGOS = [
  "galp",
  "ours_float",
]

ALGO_BASELINE = "fastlanes_gpu"
TARGET_ALGO = "ours"
SPEEDUP_LIMIT = 2.0

def algos_for(mode: str, data_type: str) -> List[str]:
  global ALGO_BASELINE, TARGET_ALGO
  match data_type:
    case "integer":
      ALGO_BASELINE = "fastlanes_gpu"
      TARGET_ALGO = "ours"
      match mode:
        case "decompression":
          return INTEGER_ALGOS_DECOMPRESSION
        case "aggregation":
          return INTEGER_ALGOS_AGGREGATION
    case "float":
      ALGO_BASELINE = "galp"
      TARGET_ALGO = "ours_float"
      return FLOAT_ALGOS
  raise ValueError(f"Unknown mode/data type: {mode}/{data_type}")

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(
    description="Analyze compression ratios from a CSV file."
  )
  p.add_argument(
    "mode",
    type=str,
    choices=["decompression", "aggregation"],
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
    required_columns.append(f"{algo}_time")
    required_columns.append(f"{algo}_speed")
  missing = [c for c in required_columns if c not in df.columns]
  if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

def _compute_speedup_cdfs(algos: List[str], df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
  cdfs = {}
  base_vals = df[f"{ALGO_BASELINE}_speed"].to_numpy()
  for algo in algos:
    if algo == ALGO_BASELINE:
      continue
    speedups = df[f"{algo}_speed"].to_numpy() / base_vals
    speedups = np.sort(speedups)
    y = np.arange(1, len(speedups) + 1) / len(speedups)
    cdfs[algo] = {"x": speedups, "y": y}
  return cdfs

def plot_cdfs(cdfs: Dict[str, Dict[str, np.ndarray]], out_path: str) -> None:
  pdfpage, fig = pdf.plot_setup(out_path, figsize=(6,4), fontsize=12)
  ax = fig.gca()

  for algo, data in cdfs.items():
    ax.plot(
        data["x"],
        data["y"],
        label=get_name(algo),
        color=get_color(algo)
    )

  ax.set_xlim(0.0, SPEEDUP_LIMIT)
  ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.5)
  ax.set_xlabel(f"Speedup vs {get_name(ALGO_BASELINE)}")
  ax.set_ylabel("CDF")
  # ax.set_title(f"{args.mode.capitalize()} Speedup CDF")
  ax.grid(alpha=0.3, which="both", linestyle="--")
  ax.legend()

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved CDF plot to {out_path}")

def _compute_total_times(algos: List[str], df: pd.DataFrame) -> Dict[str, float]:
  total_times = {}
  for algo in algos:
    times = pd.to_numeric(df[f"{algo}_time"], errors="coerce")
    total_times[algo] = times.sum()
  return total_times

def summarize_total_times(
  total_times: Dict[str, float],
  algos: List[str],
  out_path: str,
  mode: str,
) -> None:
  rows = []
  target_time = total_times.get(TARGET_ALGO)
  baseline_time = total_times.get(ALGO_BASELINE)
  for algo in algos:
    total_time = total_times[algo]
    rows.append({
      "algo": algo,
      "total_time_ms": total_time,
      "time_vs_target": (
        total_time / target_time
        if target_time not in (None, 0)
        else np.nan
      ),
      "time_vs_baseline": (
        total_time / baseline_time
        if baseline_time not in (None, 0)
        else np.nan
      ),
    })
  pd.DataFrame(rows).to_csv(out_path, index=False)
  print(f"Wrote total-time analysis to {out_path}")
  print(f"Total {mode.capitalize()} Times:")
  for algo, total_time in total_times.items():
    print(f"  {get_name(algo)}: {total_time:.3f} ms")

def summarize_topk_slowdowns(topk: pd.DataFrame, out_path: str) -> None:
  topk.to_csv(out_path, index=False)
  print(f"Wrote top-k slowdown analysis to {out_path}")
  print(f"\nTop 10 columns where {TARGET_ALGO} is slower than {ALGO_BASELINE}:")
  print(topk[["table_name", "column_number", f"{TARGET_ALGO}_time", f"{ALGO_BASELINE}_time", "time_diff"]])

def plot_bars(total_times: Dict[str, float], algos: List[str], out_path: str) -> None:
  pdfpage, fig = pdf.plot_setup(out_path, figsize=(5, 3))
  ax = fig.gca()

  names = [get_name(algo) for algo in algos]
  colors = [get_color(algo) for algo in algos]
  times = [total_times[algo] for algo in algos]
  x = np.arange(len(algos))

  bars = ax.bar(x, times, color=colors)

  ax.set_xticks(x)
  ax.set_xticklabels(names)
  ax.set_ylabel("Total Time (ms)")
  ax.grid(axis="y", linestyle="--", alpha=0.5)

  for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f"{height:.1f}",
            ha="center", va="bottom")

  plt.tight_layout()
  pdf.plot_teardown(pdfpage)
  print(f"Saved bar plot to {out_path}")

def _compute_topk_ours_minus_baseline(algos: List[str], df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
  tmp = df.copy()
  tmp["time_diff"] = tmp[f"{TARGET_ALGO}_time"] - tmp[f"{ALGO_BASELINE}_time"]
  topk = tmp.nlargest(k, "time_diff")
  return topk

def main():
  args = parse_args()
  algos = algos_for(args.mode, args.type)
  suffix = "_float" if args.type == "float" else ""
  csv = f"./data/{args.dataset}_plots/{args.mode}{suffix}_results.csv"

  df = pd.read_csv(csv)
  validate_columns(algos, df)
  require_performance_data(df, algos, f"{args.mode} plot {csv}")
  cdfs = _compute_speedup_cdfs(algos, df)
  plot_cdfs(cdfs, out_path=f"./data/{args.dataset}_plots/{args.mode}{suffix}_cdf.pdf")

  total_times = _compute_total_times(algos, df)
  summary_out = f"./data/{args.dataset}_plots/{args.mode}{suffix}_summary.csv"
  summarize_total_times(total_times, algos, summary_out, args.mode)

  plot_bars(total_times, algos, out_path=f"./data/{args.dataset}_plots/{args.mode}{suffix}_bars.pdf")

  topk = _compute_topk_ours_minus_baseline(algos, df, k=10)
  summarize_topk_slowdowns(
    topk,
    f"./data/{args.dataset}_plots/{args.mode}{suffix}_top_slowdowns.csv",
  )

if __name__ == "__main__":
  main()
