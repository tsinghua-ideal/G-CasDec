#!/usr/bin/env python3

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Target:
    name: str
    command: list[str]
    kernel_regex: str


SUMMARY_METRICS = [
    ("duration", ["gpu__time_duration.sum", "gpu__time_duration.avg"]),
    (
        "achieved_occupancy",
        [
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__warps_active.avg.pct_of_peak_sustained_active",
        ],
    ),
    ("active_warps_per_sm", ["sm__warps_active.avg.per_cycle_active"]),
    ("active_warps_per_scheduler", ["smsp__warps_active.avg.per_cycle_active"]),
    ("eligible_warps_per_scheduler", ["smsp__warps_eligible.avg.per_cycle_active"]),
    (
        "instructions",
        [
            "smsp__inst_executed.sum",
            "smsp__sass_thread_inst_executed.sum",
            "sm__inst_executed.sum",
        ],
    ),
    (
        "ipc",
        [
            "smsp__inst_executed.avg.per_cycle_active",
            "sm__inst_executed.avg.per_cycle_active",
        ],
    ),
    (
        "l1tex_hit_rate",
        [
            "l1tex__t_sector_hit_rate.pct",
            "l1tex__t_sectors_lookup_hit_rate.pct",
        ],
    ),
    (
        "l2_hit_rate",
        ["lts__t_sector_hit_rate.pct", "lts__t_sectors_lookup_hit_rate.pct"],
    ),
    (
        "dram_throughput",
        [
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        ],
    ),
    ("l1tex_throughput", ["l1tex__throughput.avg.pct_of_peak_sustained_elapsed"]),
    ("l2_throughput", ["lts__throughput.avg.pct_of_peak_sustained_elapsed"]),
    ("registers_per_thread", ["launch__registers_per_thread"]),
    ("static_smem_per_block", ["launch__shared_mem_per_block_static"]),
    ("dynamic_smem_per_block", ["launch__shared_mem_per_block_dynamic"]),
    ("block_size", ["launch__block_size"]),
    ("grid_size", ["launch__grid_size"]),
]

STALL_RE = re.compile(
    r"(?:^|:)smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio$"
)
STALL_REASON_RE = re.compile(
    r"(?:^|:)smsp__average_warps_issue_stalled_(.*)_per_issue_active\.ratio$"
)
TOTAL_STALL_METRIC = (
    "sum(smsp__average_warps_issue_stalled_*_per_issue_active.ratio "
    "excluding selected)"
)

VARIANTS = [
    "ours",
    "ours_unaligned",
    "ours_nofusion",
    "ours_nobufreuse",
    "ours_novarlen",
    "fastlanes_gpu",
    "tile_based",
]

KERNEL_REGEX = {
    "ours_unaligned": "aggregateUnalignedKernel",
    "fastlanes_gpu": "unpack|rsum",
    "tile_based": "runBinKernel|runDBinKernel|runRBinKernel",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def profile_env(desired_vectors: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["CASDEC_BENCHMARK_TOTAL_RUNS"] = "1"
    env["CASDEC_BENCHMARK_WARMUP_RUNS"] = "0"
    env["BENCH_FILE"] = "/dev/null"
    if desired_vectors is not None:
        env["CASDEC_BENCHMARK_DESIRED_VECTORS"] = desired_vectors
    return env


def run_checked(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None = None,
) -> None:
    print("+", shlex.join(cmd), flush=True)
    if log_path is None:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
        return
    with log_path.open("w") as log:
        subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def run_capture(cmd: list[str], cwd: Path, env: dict[str, str], output: Path) -> None:
    print("+", shlex.join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    output.write_text(proc.stdout)
    if proc.stderr:
        output.with_suffix(output.suffix + ".stderr").write_text(proc.stderr)


def metric_float(value: str) -> float | None:
    if value == "":
        return None
    text = value.strip().replace(",", "")
    if text.endswith("%"):
        text = text[:-1]
    try:
        return float(text)
    except ValueError:
        return None


def find_header(rows: list[list[str]]) -> int:
    for i, row in enumerate(rows):
        if "Metric Name" in row and "Metric Value" in row:
            return i
    raise RuntimeError("Could not find Nsight Compute raw CSV header")


def read_tall_raw_metrics(rows: list[list[str]]) -> list[dict[str, str]]:
    header_idx = find_header(rows)
    header = rows[header_idx]
    result = []
    for row in rows[header_idx + 1 :]:
        if len(row) != len(header):
            continue
        item = dict(zip(header, row))
        if item.get("Metric Name"):
            result.append(item)
    return result


def read_wide_raw_metrics(rows: list[list[str]]) -> list[dict[str, str]]:
    if len(rows) < 3:
        raise RuntimeError(
            "Nsight Compute raw CSV must contain header, units, and values"
        )

    header = rows[0]
    units = rows[1]
    value_rows = rows[2:]
    metadata_columns = {
        "ID",
        "Process ID",
        "Process Name",
        "Host Name",
        "Kernel Name",
        "Context",
        "Stream",
        "Block Size",
        "Grid Size",
        "Device",
        "CC",
    }

    result = []
    for values in value_rows:
        if len(values) != len(header):
            continue
        metadata = dict(zip(header, values))
        for idx, metric_name in enumerate(header):
            if metric_name in metadata_columns or metric_name == "":
                continue
            section_name = ""
            if "." in metric_name and "__" not in metric_name.split(".", 1)[0]:
                section_name = metric_name.split(".", 1)[0]
            result.append(
                {
                    "Kernel Name": metadata.get("Kernel Name", ""),
                    "Section Name": section_name,
                    "Metric Name": metric_name,
                    "Metric Unit": units[idx] if idx < len(units) else "",
                    "Metric Value": values[idx],
                }
            )
    return result


def read_raw_metrics(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        rows = list(csv.reader(file))
    if not rows:
        return []
    if any("Metric Name" in row and "Metric Value" in row for row in rows):
        return read_tall_raw_metrics(rows)
    return read_wide_raw_metrics(rows)


def index_metrics(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed = {}
    for row in rows:
        indexed.setdefault(row["Metric Name"], row)
    return indexed


def lookup_metric(
    indexed: dict[str, dict[str, str]], candidates: list[str]
) -> dict[str, str] | None:
    for candidate in candidates:
        if candidate in indexed:
            return indexed[candidate]
    for candidate in candidates:
        for name, row in indexed.items():
            if name.endswith(candidate) or candidate in name:
                return row
    return None


def total_stalled_cycles_per_instruction(rows: list[dict[str, str]]) -> float | None:
    total = 0.0
    found = False
    for row in rows:
        match = STALL_REASON_RE.match(row["Metric Name"])
        if match is None or match.group(1) == "selected":
            continue
        value = metric_float(row["Metric Value"])
        if value is None:
            continue
        total += value
        found = True
    return total if found else None


def write_all_metrics(
    metrics_by_target: dict[str, list[dict[str, str]]], output: Path
) -> None:
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["target", "kernel_name", "section_name", "metric_name", "unit", "value"]
        )
        for target_name, rows in metrics_by_target.items():
            for row in rows:
                writer.writerow(
                    [
                        target_name,
                        row.get("Kernel Name", ""),
                        row.get("Section Name", ""),
                        row.get("Metric Name", ""),
                        row.get("Metric Unit", ""),
                        row.get("Metric Value", ""),
                    ]
                )


def write_summary(
    metrics_by_target: dict[str, list[dict[str, str]]], output: Path
) -> None:
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["target", "summary_metric", "metric_name", "unit", "value"])
        for target_name, rows in metrics_by_target.items():
            indexed = index_metrics(rows)
            for label, candidates in SUMMARY_METRICS:
                row = lookup_metric(indexed, candidates)
                if row is None:
                    writer.writerow([target_name, label, "", "", ""])
                    continue
                writer.writerow(
                    [
                        target_name,
                        label,
                        row["Metric Name"],
                        row.get("Metric Unit", ""),
                        row.get("Metric Value", ""),
                    ]
                )
            total_stall = total_stalled_cycles_per_instruction(rows)
            writer.writerow(
                [
                    target_name,
                    "total_stalled_cycles_per_instruction",
                    TOTAL_STALL_METRIC,
                    "inst",
                    "" if total_stall is None else f"{total_stall:.2f}",
                ]
            )


def write_stalls(
    metrics_by_target: dict[str, list[dict[str, str]]], output: Path
) -> None:
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["target", "rank", "metric_name", "unit", "value"])
        for target_name, rows in metrics_by_target.items():
            stalls = []
            for row in rows:
                name = row["Metric Name"]
                if not STALL_RE.match(name):
                    continue
                value = metric_float(row["Metric Value"])
                if value is None:
                    continue
                stalls.append((value, row))
            stalls.sort(key=lambda item: item[0], reverse=True)
            for rank, (_value, row) in enumerate(stalls, start=1):
                writer.writerow(
                    [
                        target_name,
                        rank,
                        row["Metric Name"],
                        row.get("Metric Unit", ""),
                        row.get("Metric Value", ""),
                    ]
                )


def profile_target(
    args: argparse.Namespace,
    root: Path,
    target: Target,
    env: dict[str, str],
) -> None:
    target_dir = args.output / target.name
    target_dir.mkdir(parents=True, exist_ok=True)

    report = target_dir / f"{target.name}.ncu-rep"
    run_log = target_dir / "run.log"
    raw_csv = target_dir / "raw.csv"
    details_txt = target_dir / "details.txt"

    if not args.skip_profile:
        profile_cmd = [
            args.ncu,
            "--config-file",
            "off",
            "--target-processes",
            "all",
            "--kernel-name-base",
            "demangled",
            "--kernel-name",
            f"regex:{target.kernel_regex}",
            "--launch-count",
            "1",
            "--set",
            args.set,
            "--import-source",
            "no",
            "--quiet",
            "--force-overwrite",
            "--export",
            str(report),
            *target.command,
        ]
        run_checked(profile_cmd, root, env, run_log)

    if not report.exists():
        raise RuntimeError(f"Missing Nsight Compute report: {report}")

    raw_cmd = [
        args.ncu,
        "--config-file",
        "off",
        "--import",
        str(report),
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--print-fp",
    ]
    run_capture(raw_cmd, root, env, raw_csv)

    details_cmd = [
        args.ncu,
        "--config-file",
        "off",
        "--import",
        str(report),
        "--page",
        "details",
        "--print-details",
        "all",
        "--print-units",
        "base",
        "--print-fp",
        "--print-metric-name",
        "name",
    ]
    run_capture(details_cmd, root, env, details_txt)


def add_common_args(parser: argparse.ArgumentParser, default_output: Path) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Output directory for reports and CSV summaries.",
    )
    parser.add_argument("--ncu", default="ncu", help="Nsight Compute CLI executable.")
    parser.add_argument(
        "--set",
        default="full",
        help="Nsight Compute section set to collect. The default is the full set.",
    )
    parser.add_argument(
        "--skip-profile",
        action="store_true",
        help="Reuse existing .ncu-rep files and regenerate CSV summary outputs.",
    )


def run_profile_suite(
    args: argparse.Namespace,
    root: Path,
    target_list: list[Target],
    env: dict[str, str],
) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    for target in target_list:
        missing = [
            path
            for path in target.command
            if path.startswith("/") and not Path(path).exists()
        ]
        if missing:
            raise FileNotFoundError(f"{target.name}: missing executable(s): {missing}")
        profile_target(args, root, target, env)

    metrics_by_target = {
        target.name: read_raw_metrics(args.output / target.name / "raw.csv")
        for target in target_list
    }
    write_all_metrics(metrics_by_target, args.output / "all_metrics.csv")
    write_summary(metrics_by_target, args.output / "summary.csv")
    write_stalls(metrics_by_target, args.output / "stall_reasons.csv")
    print(f"Wrote {args.output / 'summary.csv'}")


def column_dir(root: Path) -> str:
    proc = subprocess.run(
        ["./scripts/ssb/dir.sh", "lo", "orderdate"],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return proc.stdout.strip()


def targets(root: Path) -> list[Target]:
    column = column_dir(root)
    return [
        Target(
            variant,
            [f"./scripts/{variant}/aggregate.sh", column],
            KERNEL_REGEX.get(variant, "aggregateKernel"),
        )
        for variant in VARIANTS
    ]


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Profile SSB lo_orderdate aggregation variants with Nsight Compute."
    )
    add_common_args(
        parser,
        root / "data" / "ssb_plots" / "ncu",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = repo_root()
    run_profile_suite(
        args,
        root,
        targets(root),
        profile_env(desired_vectors="1"),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
