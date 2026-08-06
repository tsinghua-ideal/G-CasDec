#!/usr/bin/env python3

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from easypyplot import pdf

sys.path.append(str(Path(__file__).resolve().parents[1]))
from plot_common import get_color  # noqa: E402


TARGETS = [
    "ours",
    "ours_unaligned",
    "ours_nofusion",
    "ours_nobufreuse",
    "ours_novarlen",
    "fastlanes_gpu",
    "tile_based",
]

TARGET_LABELS = {
    "ours": "G-CasDec",
    "ours_unaligned": "Unaligned",
    "ours_nofusion": "NoFusion",
    "ours_nobufreuse": "NoBufReuse",
    "ours_novarlen": "NoVarLen",
    "fastlanes_gpu": "FastLanes-GPU",
    "tile_based": "Tile-Based",
}

TARGET_COLORS = {
    "ours_unaligned": "#E69F00",
}

STALL_RE = re.compile(
    r"(?:^|:)smsp__average_warps_issue_stalled_(.*)_per_issue_active\.ratio$"
)

STALL_CATEGORIES = [
    "long_scoreboard",
    "barrier",
    "mio_throttle",
    "short_scoreboard",
    "wait",
    "not_selected",
]

STALL_LABELS = {
    "long_scoreboard": "Long scoreboard",
    "short_scoreboard": "Short scoreboard",
    "mio_throttle": "MIO throttle",
    "not_selected": "Not selected",
    "wait": "Wait",
    "barrier": "Barrier",
}

STALL_COLORS = {
    "long_scoreboard": "#009ADE",
    "barrier": "#AF58BA",
    "mio_throttle": "#FF1F5B",
    "short_scoreboard": "#00CD6C",
    "wait": "#FFC61E",
    "not_selected": "#F28522",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_column_dir(root: Path) -> Path:
    proc = subprocess.run(
        [str(root / "scripts" / "ssb" / "dir.sh"), "lo", "orderdate"],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return root / proc.stdout.strip()


def parse_args() -> argparse.Namespace:
    root = repo_root()
    default_dir = root / "data" / "ssb_plots" / "ncu"
    parser = argparse.ArgumentParser(
        description="Plot Nsight Compute SSB lo_orderdate aggregation metrics."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=default_dir,
        help="Directory containing summary.csv and all_metrics.csv/stall_reasons.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_dir / "ncu.pdf",
        help="Output PDF path.",
    )
    parser.add_argument(
        "--column-dir",
        type=Path,
        default=default_column_dir(root),
        help="Column directory used to compute compression ratios.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_float(value: str) -> float:
    if value == "":
        raise ValueError("missing numeric value")
    return float(value.replace(",", ""))


def load_summary(input_dir: Path) -> dict[str, dict[str, float]]:
    rows = read_csv(input_dir / "summary.csv")
    summary: dict[str, dict[str, float]] = {target: {} for target in TARGETS}
    for row in rows:
        target = row["target"]
        if target in summary:
            summary[target][row["summary_metric"]] = parse_float(row["value"])
    return summary


def load_stalls(input_dir: Path) -> dict[str, dict[str, float]]:
    stalls: dict[str, dict[str, float]] = {target: {} for target in TARGETS}
    all_metrics = input_dir / "all_metrics.csv"

    if all_metrics.exists():
        for row in read_csv(all_metrics):
            match = STALL_RE.match(row["metric_name"])
            if not match:
                continue
            target = row["target"]
            if target in stalls:
                stalls[target][match.group(1)] = parse_float(row["value"])
        return stalls

    stall_reasons = input_dir / "stall_reasons.csv"
    for row in read_csv(stall_reasons):
        match = STALL_RE.match(row["metric_name"])
        if not match:
            continue
        target = row["target"]
        if target in stalls:
            stalls[target][match.group(1)] = parse_float(row["value"])
    return stalls


def labels() -> list[str]:
    return [TARGET_LABELS[target] for target in TARGETS]


def colors() -> list[str]:
    return [
        TARGET_COLORS[target] if target in TARGET_COLORS else get_color(target)
        for target in TARGETS
    ]


def values(summary: dict[str, dict[str, float]], metric: str) -> list[float]:
    return [summary[target][metric] for target in TARGETS]


def run_size_script(root: Path, script: str, column_dir: Path) -> int:
    proc = subprocess.run(
        [str(root / script), str(column_dir)],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return int(proc.stdout.strip())


def load_compression_ratios(column_dir: Path) -> dict[str, float]:
    root = repo_root()
    raw_size = run_size_script(root, "scripts/raw_size.sh", column_dir)
    ratios = {}
    for target in TARGETS:
        compressed_size = run_size_script(root, f"scripts/{target}/size.sh", column_dir)
        ratios[target] = np.inf if compressed_size == 0 else raw_size / compressed_size
    return ratios


def occupancy_line(summary: dict[str, dict[str, float]]) -> float:
    peaks = []
    for target in TARGETS:
        active = summary[target]["active_warps_per_scheduler"]
        occupancy = summary[target]["achieved_occupancy"]
        if active > 0 and occupancy > 0:
            peaks.append(active / (occupancy / 100.0))
    if not peaks:
        return 0.0
    return float(round(np.median(peaks)))


def add_value_labels(ax, bars, fmt: str, pad: float = 0.02) -> None:
    y_min, y_max = ax.get_ylim()
    offset = (y_max - y_min) * pad
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=6.5,
        )


def plot_target_bars(
    ax,
    vals: list[float],
    title: str,
    ylabel: str,
    label_fmt: str | None = None,
) -> None:
    x = np.arange(len(TARGETS))
    bars = ax.bar(x, vals, color=colors(), edgecolor="black", linewidth=0.55)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels(), rotation=26, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ymax = max(vals) if vals else 1.0
    ax.set_ylim(0, ymax * 1.20 if ymax > 0 else 1)
    if label_fmt:
        add_value_labels(ax, bars, label_fmt)


def plot_warp_panel(ax, summary: dict[str, dict[str, float]]) -> None:
    metrics = [
        ("active_warps_per_scheduler", "Active"),
        ("eligible_warps_per_scheduler", "Eligible"),
    ]
    width = 0.36
    x = np.arange(len(TARGETS))
    for i, (metric, label) in enumerate(metrics):
        pos = x + (i - 0.5) * width
        ax.bar(
            pos,
            values(summary, metric),
            width,
            label=label,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_title("Warps per Scheduler")
    ax.set_ylabel("warps / cycle")
    ax.set_xticks(x)
    ax.set_xticklabels(labels(), rotation=26, ha="right")
    peak_warps = occupancy_line(summary)
    if peak_warps > 0:
        ax.axhline(peak_warps, color="black", linestyle="--", linewidth=0.8)
        ax.text(
            len(TARGETS) - 0.18,
            peak_warps,
            "100% occupancy",
            ha="right",
            va="bottom",
            fontsize=7.0,
        )
        ax.set_ylim(0, peak_warps * 1.14)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")


def plot_cache_panel(ax, summary: dict[str, dict[str, float]]) -> None:
    metrics = [
        ("l1tex_hit_rate", "L1TEX hit"),
        ("l2_hit_rate", "L2 hit"),
        ("dram_throughput", "DRAM util"),
    ]
    width = 0.24
    x = np.arange(len(TARGETS))
    for i, (metric, label) in enumerate(metrics):
        pos = x + (i - 1) * width
        ax.bar(
            pos,
            values(summary, metric),
            width,
            label=label,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_title("Cache and DRAM")
    ax.set_ylabel("%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels(), rotation=26, ha="right")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")


def active_stall_categories(stalls: dict[str, dict[str, float]]) -> list[str]:
    return [
        category
        for category in STALL_CATEGORIES
        if any(stalls[target][category] > 0 for target in TARGETS)
    ]


def plot_stall_panel(ax, stalls: dict[str, dict[str, float]]) -> None:
    categories = active_stall_categories(stalls)
    x = np.arange(len(TARGETS))
    bottom = np.zeros(len(TARGETS))
    for category in categories:
        vals = np.array([stalls[target][category] for target in TARGETS])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            label=STALL_LABELS.get(category, category),
            color=STALL_COLORS[category],
            edgecolor="black",
            linewidth=0.45,
        )
        bottom += vals
    ax.set_title("Selected Warp Issue Stalls")
    ax.set_ylabel("cycles per issued inst")
    ax.set_xticks(x)
    ax.set_xticklabels(labels(), rotation=26, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if categories:
        ax.legend(frameon=False, fontsize=7.2, ncols=2, loc="upper left")


def plot(input_dir: Path, out: Path, column_dir: Path) -> None:
    summary = load_summary(input_dir)
    stalls = load_stalls(input_dir)
    compression = load_compression_ratios(column_dir)

    out.parent.mkdir(parents=True, exist_ok=True)
    pdfpage, fig = pdf.plot_setup(str(out), figsize=(12.0, 7.0), fontsize=8.5)
    axes = fig.subplots(2, 3)

    plot_target_bars(
        axes[0, 0],
        [compression[target] for target in TARGETS],
        "Compression Ratio",
        "raw / compressed",
        "{:.2f}",
    )
    plot_target_bars(
        axes[0, 1],
        [value / 1e6 for value in values(summary, "duration")],
        "Kernel Duration",
        "ms",
        "{:.2f}",
    )
    plot_warp_panel(axes[0, 2], summary)
    plot_target_bars(
        axes[1, 0],
        [value / 1e9 for value in values(summary, "instructions")],
        "Executed Instructions",
        "billion inst",
        "{:.2f}",
    )
    plot_cache_panel(axes[1, 1], summary)
    plot_stall_panel(axes[1, 2], stalls)

    fig.tight_layout()
    pdf.plot_teardown(pdfpage)
    print(f"Saved Nsight Compute aggregate plot to: {out}")


def main() -> None:
    args = parse_args()
    plot(args.input_dir, args.out, args.column_dir)


if __name__ == "__main__":
    main()
