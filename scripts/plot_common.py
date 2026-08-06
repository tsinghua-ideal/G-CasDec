from dataclasses import dataclass

import pandas as pd

@dataclass
class Algorithm:
  display_name: str
  color: str

ALGOS = {
  "ours": Algorithm("G-CasDec", "#AF58BA"),
  "fastlanes_gpu": Algorithm("FastLanes-GPU", "#009ADE"),
  "tile_based": Algorithm("Tile-Based", "#FF1F5B"),
  "nvcomp": Algorithm("nvCOMP", "#00CD6C"),
  "crystal_opt": Algorithm("Crystal-opt", "#FFC61E"),
  "ours_novarlen": Algorithm("GPU-NoVarLen", "#F28522"),
  "fastlanes_cpu": Algorithm("FastLanes-CPU", "#A0B1BA"),
  "btrblocks": Algorithm("BtrBlocks", "#A6761D"),
  "ours_fastlanes_cpu_trees": Algorithm("G-CasDec-FLS-CPU-Trees", "C0"),
  "ours_nobufreuse": Algorithm("G-CasDec-NoBufReuse", "C1"),
  "ours_nofusion": Algorithm("G-CasDec-NoFusion", "C2"),
  "ours_nopad": Algorithm("NoVarLen-NoPad", "C3"),
  "ours_float": Algorithm("G-CasDec", "#AF58BA"),
  "galp": Algorithm("G-ALP", "#009ADE"),
}

def get_name(algo: str) -> str:
  return ALGOS[algo].display_name

def get_color(algo: str) -> str:
  return ALGOS[algo].color

def _fail_incomplete_data(df: pd.DataFrame, errors: list[tuple[str, pd.Series, str]], context: str) -> None:
  lines = [f"{context} has incomplete data."]
  for col, bad, reason in errors:
    lines.append(f"- {col}: {reason}; {int(bad.sum())} affected rows")
    cols = [c for c in ["table_name", "column_number", col] if c in df.columns]
    if cols:
      lines.append(df.loc[bad, cols].head(10).to_string(index=False))
  raise ValueError("\n".join(lines))

def require_numeric_columns(
  df: pd.DataFrame,
  columns: list[str],
  context: str,
  *,
  positive: set[str] | None = None,
  nonnegative: set[str] | None = None,
) -> None:
  positive = set() if positive is None else positive
  nonnegative = set() if nonnegative is None else nonnegative
  errors: list[tuple[str, pd.Series, str]] = []
  for col in columns:
    if col not in df.columns:
      errors.append((col, pd.Series(True, index=df.index), "missing column"))
      continue

    values = pd.to_numeric(df[col], errors="coerce")
    bad = values.isna()
    reason = "missing/non-numeric value"
    if col in positive:
      bad = bad | (values <= 0)
      reason = "missing/non-positive value"
    if col in nonnegative:
      bad = bad | (values < 0)
      reason = "missing/negative value"
    if bad.any():
      errors.append((col, bad, reason))

  if errors:
    _fail_incomplete_data(df, errors, context)

def require_size_data(df: pd.DataFrame, algos: list[str], context: str) -> None:
  size_cols = [f"{algo}_size" for algo in algos]
  require_numeric_columns(
    df,
    ["raw_size", *size_cols],
    context,
    positive={"raw_size"},
    nonnegative=set(size_cols),
  )

def require_performance_data(df: pd.DataFrame, algos: list[str], context: str) -> None:
  time_cols = [f"{algo}_time" for algo in algos]
  speed_cols = [f"{algo}_speed" for algo in algos]
  require_numeric_columns(
    df,
    [*time_cols, *speed_cols],
    context,
    positive=set(speed_cols),
    nonnegative=set(time_cols),
  )
