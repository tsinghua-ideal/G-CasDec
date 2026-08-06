#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

ROOT = Path(".")
OUT_DIR = ROOT / "data" / "paper_results"

NAMES = {
    "ours": r"\sys",
    "fastlanes_gpu": "FastLanes-GPU",
    "tile_based": "Tile-Based",
    "nvcomp": "nvCOMP",
    "fastlanes_cpu": "FastLanes-CPU",
    "btrblocks": "BtrBlocks",
    "ours_novarlen": "w/o var-len compression",
    "ours_nopad": "w/o padding",
    "ours_unaligned": "w/o aligned decompr.",
    "ours_nofusion": "w/o scheme fusion",
    "ours_nobufreuse": r"w/o scheme fusion \& SMEM reuse",
    "crystal_opt": "Crystal-opt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--section",
        choices=["gpu", "cpu", "ncu", "all"],
        default="all",
        help="Which paper-result section to emit.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_speed(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{value:.1f}"


def parse_number(value: object) -> float:
    numeric = pd.to_numeric(str(value).replace(",", ""), errors="coerce")
    if pd.isna(numeric):
        raise ValueError(f"expected numeric value, got {value!r}")
    return float(numeric)


def latex_escape(value: object) -> str:
    return str(value).replace("_", r"\_")


def table_snippet(comment: str, tabular: str, body: list[str]) -> str:
    return "\n".join(
        [
            f"% {comment}",
            f"\\begin{{tabular}}{{{tabular}}}",
            r"  \toprule",
            *body,
            r"  \bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


def value_for_algo(df: pd.DataFrame, algo: str, column: str) -> float | None:
    row = df[df["algo"] == algo]
    if row.empty:
        raise ValueError(f"missing row for algorithm {algo}")
    if column not in row.columns:
        raise ValueError(f"missing column {column} for algorithm {algo}")
    value = pd.to_numeric(row[column], errors="coerce").iloc[0]
    if pd.isna(value):
        raise ValueError(f"missing value for {algo}.{column}")
    return float(value)


def ncu_summary_value(df: pd.DataFrame, target: str, metric: str) -> float | None:
    rows = df[(df["target"] == target) & (df["summary_metric"] == metric)]
    if rows.empty:
        return None
    return parse_number(rows.iloc[0]["value"])


def ncu_required_summary_value(df: pd.DataFrame, target: str, metric: str) -> float:
    value = ncu_summary_value(df, target, metric)
    if value is None:
        raise ValueError(f"missing NCU summary metric {target}.{metric}")
    return value


def generate_cpu_baseline_tables() -> str:
    public_dir = ROOT / "data" / "public_bi_plots"
    compression_summary = read_csv(public_dir / "compression_summary.csv")
    improvements = read_csv(public_dir / "compression_fastlanes_cpu_improvement.csv")
    varlen_summary = read_csv(public_dir / "compression_varlen_summary.csv")

    latex: list[str] = []

    motivation_rows = [
        r"  {\bf Public BI column}& {\bf Compression ratio impr.} \\",
        r"  \midrule",
    ]
    if len(improvements) < 3:
        raise ValueError("fewer than 3 FastLanes-CPU improvement rows")
    for _, row in improvements.head(3).iterrows():
        table = latex_escape(row["table_name"])
        column = row["column_number"]
        improvement = float(row["ratio_fastlanes_cpu_ours"])
        motivation_rows.append(
            rf"  \texttt{{{table}}}, column {column} & ${improvement:.2f}\times$ \\"
        )
    latex.append(
        table_snippet(
            "Compression Ratio Improvement Potential over FastLanes-CPU",
            "lc",
            motivation_rows,
        )
    )

    compression_rows = [
        r"  {\bf Platform} & {\bf Design} & {\bf Compression ratio} \\",
        r"  \midrule",
        r"  \multirow{4}{*}{GPU}",
    ]
    for idx, algo in enumerate(["ours", "fastlanes_gpu", "tile_based", "nvcomp"]):
        ratio = fmt_num(
            value_for_algo(compression_summary, algo, "compression_ratio"), 2
        )
        prefix = "  &" if idx else "  &"
        compression_rows.append(rf"{prefix} {NAMES[algo]} & ${ratio}$ \\")
    compression_rows.extend([r"  \midrule", r"  \multirow{2}{*}{CPU}"])
    for algo in ["fastlanes_cpu", "btrblocks"]:
        ratio = fmt_num(
            value_for_algo(compression_summary, algo, "compression_ratio"), 2
        )
        compression_rows.append(rf"  & {NAMES[algo]} & ${ratio}$ \\")
    latex.append(
        table_snippet(
            "Overall Compression Ratios on Public BI",
            "llc",
            compression_rows,
        )
    )

    base = value_for_algo(varlen_summary, "ours", "compression_ratio")
    batching_rows = [
        r"  \textbf{Design} & \textbf{Compr. ratio} \\",
        r"  \midrule",
    ]
    for algo in ["ours", "ours_novarlen", "ours_nopad"]:
        ratio = value_for_algo(varlen_summary, algo, "compression_ratio")
        tex_suffix = (
            ""
            if algo == "ours" or base in (None, 0) or ratio is None
            else rf" ({ratio / base:.2f}\times)"
        )
        batching_rows.append(rf"  {NAMES[algo]} & ${fmt_num(ratio, 2)}{tex_suffix}$ \\")
    latex.append(
        table_snippet(
            "Aligned Batching Compression Ratio Impact on Public BI",
            "lc",
            batching_rows,
        )
    )

    return "\n".join(latex)


def generate_ncu_tables() -> str:
    ncu_dir = ROOT / "data" / "ssb_plots" / "ncu"
    summary = read_csv(ncu_dir / "summary.csv")

    rows = [
        r"  \textbf{Variant} & \textbf{Kernel dur. (\unit{\ms})} & \textbf{Inst. (B)} & \textbf{Stall cyc./inst.} & \textbf{DRAM util. (\%)} & \textbf{SMEM/block (KiB)} & \textbf{Occupancy (\%)} \\",
        r"  \midrule",
    ]
    for target in ["ours", "ours_unaligned", "ours_nofusion", "ours_nobufreuse"]:
        duration_ms = ncu_required_summary_value(summary, target, "duration") / 1e6
        instructions_b = (
            ncu_required_summary_value(summary, target, "instructions") / 1e9
        )
        stalled_cycles = ncu_required_summary_value(
            summary, target, "total_stalled_cycles_per_instruction"
        )
        dram_util = ncu_required_summary_value(summary, target, "dram_throughput")
        smem_kib = (
            ncu_required_summary_value(summary, target, "static_smem_per_block")
            + ncu_required_summary_value(summary, target, "dynamic_smem_per_block")
        ) / 1024
        occupancy = ncu_required_summary_value(summary, target, "achieved_occupancy")
        rows.append(
            rf"  {NAMES[target]} & ${fmt_num(duration_ms, 2)}$ & ${fmt_num(instructions_b, 2)}$ & ${fmt_num(stalled_cycles, 2)}$ & ${fmt_num(dram_util, 1)}$ & ${fmt_num(smem_kib, 2)}$ & ${fmt_num(occupancy, 1)}$ \\"
        )

    return table_snippet(
        "Nsight Compute Metrics on SSB lo_orderdate Aggregation",
        "lcccccc",
        rows,
    )


def generate_gpu_tables() -> str:
    public_dir = ROOT / "data" / "public_bi_plots"
    decomp_summary = read_csv(public_dir / "decompression_summary.csv")
    aggr_summary = read_csv(public_dir / "aggregation_summary.csv")
    ssb_summary = read_csv(ROOT / "data" / "ssb_plots" / "ssb_query_summary.csv")

    latex: list[str] = []

    decomp_algos = ["ours", "fastlanes_gpu", "tile_based", "nvcomp"]
    decomp_times = {
        algo: value_for_algo(decomp_summary, algo, "total_time_ms")
        for algo in decomp_algos
    }
    ours_time = decomp_times["ours"]
    latex.append(
        table_snippet(
            "Decompression Time on Public BI",
            "lcccc",
            [
                r"  \textbf{Design} & \sys & FastLanes-GPU & Tile-Based & nvCOMP \\",
                r"  \midrule",
                "  "
                + r"\textbf{Time (\unit{\ms})} & "
                + " & ".join(
                    f"${fmt_num(decomp_times[algo], 3)}$" for algo in decomp_algos
                )
                + r" \\",
                "  "
                + r"\textbf{Perf diff.} & / & "
                + " & ".join(
                    f"${decomp_times[algo] / ours_time:.2f}\\times$"
                    for algo in decomp_algos[1:]
                )
                + r" \\",
            ],
        )
    )

    aggr_algos = ["ours", "fastlanes_gpu", "tile_based"]
    aggr_times = {
        algo: value_for_algo(aggr_summary, algo, "total_time_ms") for algo in aggr_algos
    }
    ours_aggr = aggr_times["ours"]
    latex.append(
        table_snippet(
            "Aggregation Time on Public BI",
            "lccc",
            [
                r"  \textbf{Design} & \sys & FastLanes-GPU & Tile-Based \\",
                r"  \midrule",
                "  "
                + r"\textbf{Time (\unit{\ms})} & "
                + " & ".join(f"${fmt_num(aggr_times[algo], 3)}$" for algo in aggr_algos)
                + r" \\",
                "  "
                + r"\textbf{Perf. diff} & / & "
                + " & ".join(
                    f"${aggr_times[algo] / ours_aggr:.2f}\\times$"
                    for algo in aggr_algos[1:]
                )
                + r" \\",
            ],
        )
    )

    ssb_rows = [
        r"  {\bf Query} & \sys & FastLanes-GPU & Tile-Based & Crystal-opt \\",
        r"  \midrule",
    ]
    for label in ["Q1.1", "Q2.1", "Q3.1", "Q4.1"]:
        query_rows = ssb_summary[ssb_summary["query"] == label]
        speeds = {
            algo: value_for_algo(query_rows, algo, "query_speed_gtuples_per_s")
            for algo in ["ours", "fastlanes_gpu", "tile_based", "crystal_opt"]
        }
        ours = speeds["ours"]
        tex_cells = [rf"  {{\bf {label}}}", f"${fmt_speed(ours)}$"]
        for algo in ["fastlanes_gpu", "tile_based", "crystal_opt"]:
            speed = speeds[algo]
            speedup = ours / speed
            tex_cells.append(rf"${fmt_speed(speed)}$ (${speedup:.2f}\times$)")
        ssb_rows.append(" & ".join(tex_cells) + r" \\")
    latex.append(
        table_snippet(
            "SSB Query Throughput under Warm Execution",
            "lcccc",
            ssb_rows,
        )
    )

    chain_rows = [
        r"  \textbf{Design} & \textbf{Decompr. (\unit{\ms})} & \textbf{Aggr. (\unit{\ms})}\\",
        r"  \midrule",
    ]
    for algo in ["ours", "ours_nofusion", "ours_nobufreuse"]:
        decomp_time = value_for_algo(decomp_summary, algo, "total_time_ms")
        aggr_time = value_for_algo(aggr_summary, algo, "total_time_ms")
        chain_rows.append(
            rf"  {NAMES[algo]} & ${fmt_num(decomp_time, 3)}$ & ${fmt_num(aggr_time, 3)}$ \\"
        )
    latex.append(
        table_snippet(
            "Chain-Based Resource Management Impact on Public BI",
            "lcc",
            chain_rows,
        )
    )

    return "\n".join(latex)


def save_latex_output(prefix: str, latex: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{prefix}.tex").write_text(latex)
    print(f"Wrote {OUT_DIR / f'{prefix}.tex'}")


def main() -> None:
    args = parse_args()
    if args.section in ("gpu", "all"):
        latex = generate_gpu_tables()
        save_latex_output("tables_gpu", latex)
    if args.section in ("cpu", "all"):
        latex = generate_cpu_baseline_tables()
        save_latex_output("tables_cpu_baselines", latex)
    if args.section in ("ncu", "all"):
        latex = generate_ncu_tables()
        save_latex_output("tables_ncu", latex)


if __name__ == "__main__":
    main()
