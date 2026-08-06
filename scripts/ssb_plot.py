#!/usr/bin/env python3

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import pandas as pd
from pathlib import Path
from easypyplot import pdf

from plot_common import get_name, get_color, require_numeric_columns

SPECIAL_ALGOS = [
  "ours",
  "fastlanes_gpu",
  "tile_based",
  "crystal_opt",
]

# Processing speed in tuples per second
@dataclass
class PerfData:
  query_speeds: list[float]
  h2d_speeds: list[float]

with open('./scripts/ssb/scale_factor.txt') as scale_factor_file:
  SCALE_FACTOR = int(scale_factor_file.read().strip())
PERF_DIR = f'./external/ssb/data/s{SCALE_FACTOR}_columnar/benchmark'

def get_perf_query(family: int, sub: int = 1) -> PerfData:
  benchmark_file_name = f"q{family}{sub}.txt"
  query_speeds = []
  h2d_speeds = []
  for algo in SPECIAL_ALGOS:
    file_path = os.path.join(PERF_DIR, algo, benchmark_file_name)
    if not os.path.exists(file_path):
      raise FileNotFoundError(f"missing benchmark file: {file_path}")
    # Read the benchmark CSV file
    benchmark = pd.read_csv(file_path)
    if benchmark.empty:
      raise ValueError(f"empty benchmark file: {file_path}")
    require_numeric_columns(
      benchmark,
      ["speed", "h2d_speed", "time", "h2d_time"],
      file_path,
      positive={"speed", "h2d_speed"},
      nonnegative={"time", "h2d_time"},
    )
    # Scale speeds to 10^9 tuples/sec
    benchmark["speed"] /= 1e9
    benchmark["h2d_speed"] /= 1e9
    print(f"Loaded {file_path}:")
    print(benchmark)
    query_speeds.append(benchmark["speed"][0])
    h2d_speeds.append(benchmark["h2d_speed"][0])
  return PerfData(query_speeds=query_speeds, h2d_speeds=h2d_speeds)

def summarize_query_performance(
  perf_data: dict[str, PerfData],
  t_query: np.ndarray,
  t_h2d: np.ndarray,
  t_sum: np.ndarray,
  out_path: str,
) -> None:
  queries = list(perf_data.keys())
  rows = []
  for query_idx, query in enumerate(queries):
    ours_query_speed = perf_data[query].query_speeds[0]
    ours_total_time = t_sum[0, query_idx]
    for algo_idx, algo in enumerate(SPECIAL_ALGOS):
      rows.append({
        "query": query,
        "algo": algo,
        "query_speed_gtuples_per_s": perf_data[query].query_speeds[algo_idx],
        "h2d_speed_gtuples_per_s": perf_data[query].h2d_speeds[algo_idx],
        "query_time_ps_per_tuple": t_query[algo_idx, query_idx],
        "h2d_time_ps_per_tuple": t_h2d[algo_idx, query_idx],
        "total_time_ps_per_tuple": t_sum[algo_idx, query_idx],
        "query_speedup_ours_over_algo": (
          ours_query_speed / perf_data[query].query_speeds[algo_idx]
        ),
        "total_speedup_ours_over_algo": (
          t_sum[algo_idx, query_idx] / ours_total_time
        ),
      })
  Path(out_path).parent.mkdir(parents=True, exist_ok=True)
  pd.DataFrame(rows).to_csv(out_path, index=False)
  print(f"Wrote SSB query analysis to {out_path}")
  for row in rows:
    if row["algo"] == "ours":
      continue
    print(
      f"Speedup of ours over {row['algo']} for {row['query']}: "
      f"{row['total_speedup_ours_over_algo']:.2f}x"
    )

def main():
  perf_data = {
    "Q1.1": get_perf_query(1, 1),
    "Q2.1": get_perf_query(2, 1),
    "Q3.1": get_perf_query(3, 1),
    "Q4.1": get_perf_query(4, 1),
  }
  queries = list(perf_data.keys())
  n_groups = len(queries)
  n_algos = len(SPECIAL_ALGOS)

  # Prepare data: Convert tuples/sec to ps/tuple
  # Time (ps) = (1 / (Speed * 10^9)) * 10^12 = 1e12 / (Speed * 1e9) = 1e3 / Speed
  t_query = np.zeros((n_algos, n_groups))
  t_h2d = np.zeros((n_algos, n_groups))
  t_sum = np.zeros((n_algos, n_groups))

  for i, q in enumerate(queries):
    q_speeds = perf_data[q].query_speeds
    h_speeds = perf_data[q].h2d_speeds
    for j in range(n_algos):
      t_query[j, i] = 1e3 / q_speeds[j]
      t_h2d[j, i] = 1e3 / h_speeds[j]
      t_sum[j, i] = t_query[j, i] + t_h2d[j, i]

  summarize_query_performance(
    perf_data,
    t_query,
    t_h2d,
    t_sum,
    './data/ssb_plots/ssb_query_summary.csv',
  )

  output_path = './data/ssb_plots/ssb_perf_breakdown.pdf'
  pdfpage, fig = pdf.plot_setup(output_path, figsize=(5, 3))
  ax = fig.gca()

  bar_width = 0.18
  indices = np.arange(n_groups)

  for j in range(n_algos):
    pos = indices + (j - n_algos/2 + 0.5) * bar_width

    # Plot Query time (bottom part, solid color)
    ax.bar(pos, t_query[j], bar_width, label=get_name(SPECIAL_ALGOS[j]),
           color=get_color(SPECIAL_ALGOS[j]), edgecolor='black')

    # Plot H2D time (top part, hatched)
    # We use white facecolor with colored edge and hatch to distinguish
    ax.bar(pos, t_h2d[j], bar_width, bottom=t_query[j],
           color='white', edgecolor=get_color(SPECIAL_ALGOS[j]), hatch='///')

  ax.set_ylabel('Time per Tuple (ps)')
  ax.set_xticks(indices)
  ax.set_xticklabels(queries)
  # ax.set_title('SSB Performance Breakdown')

  plt.tight_layout()

  # Create custom legends.
  handles, labels = ax.get_legend_handles_labels()
  # Take only the first n_algos handles (avoid duplicates from loop)
  algo_handles = handles[:n_algos]

  stack_handles = [
    mpatches.Patch(facecolor='gray', edgecolor='black', label='Query (Solid)'),
    mpatches.Patch(facecolor='white', edgecolor='black', hatch='///', label='H2D (Hatched)'),
  ]

  algo_legend = ax.legend(
    handles=algo_handles,
    loc='upper left',
  )
  ax.add_artist(algo_legend)
  fig.canvas.draw()
  renderer = fig.canvas.get_renderer()
  algo_legend_bbox = algo_legend.get_window_extent(renderer=renderer)
  legend_gap_px = 5
  stack_legend_anchor = ax.transAxes.inverted().transform(
    (algo_legend_bbox.x1 + legend_gap_px, algo_legend_bbox.y1)
  )
  ax.legend(
    handles=stack_handles,
    loc='upper left',
    bbox_to_anchor=stack_legend_anchor,
    borderaxespad=0.0,
  )

  pdf.plot_teardown(pdfpage)
  print(f"Plot saved to {output_path}")

if __name__ == "__main__":
  main()
