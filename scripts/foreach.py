#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from multiprocessing import Pool, cpu_count

def parse_list_file(path: str) -> list[str]:
  items: list[str] = []
  if not os.path.exists(path):
    return items
  with open(path, "r", encoding="utf-8") as f:
    for line in f:
      s = line.strip()
      if not s or s.startswith("#"):
        continue
      items.append(s)
  return items

def get_table_columns(dataset_dir: str, dtype: str, table_name: str) -> list[str]:
  int_cols_file = os.path.join(dataset_dir, f"{dtype}_columns", f"{table_name}.txt")
  return parse_list_file(int_cols_file)

def get_tables(dataset_dir: str) -> list[str]:
  files_list = os.path.join(dataset_dir, "tables.txt")
  return parse_list_file(files_list)

def get_all_columns(dataset_dir: str, dtype: str) -> list[tuple[str, str]]:
  tables = get_tables(dataset_dir)
  all_cols: list[tuple[str, str]] = []
  for table in tables:
    cols = get_table_columns(dataset_dir, dtype, table)
    for col in cols:
      all_cols.append((table, col))
  return all_cols

def run_task(cmd: list[str]) -> tuple[bool, list[str], object]:
  try:
    # Run and let output stream to console
    res = subprocess.run(cmd, check=True)
    return (True, cmd, None)
  except subprocess.CalledProcessError as e:
    return (False, cmd, e.returncode)
  except Exception as e:
    return (False, cmd, str(e))

def main():
  parser = argparse.ArgumentParser(description="Parallel application to each column of PublicBI tables.")
  parser.add_argument(
    "dataset",
    type=str,
    choices=["public_bi", "ssb"],
    help="Dataset name.",
  )
  parser.add_argument(
    "target_command",
    type=str,
    nargs="+",
    help="Target command to run on each column dir.",
  )
  parser.add_argument(
    "--type",
    type=str,
    choices=["integer", "float"],
    default="integer",
    help="Data type of columns to process (default: integer).",
  )
  # Additional command-line arguments that are appended after col_dir
  parser.add_argument(
    "-a", "--append",
    type=str,
    nargs="*",
    default=[],
    help="Additional arguments to append to the target command.",
  )
  parser.add_argument(
    "-j", "--jobs",
    type=int,
    default=0,
    help="Number of parallel jobs (default: number of CPUs)",
  )
  args = parser.parse_args()

  dataset: str = args.dataset
  dataset_dir = os.path.join(os.path.dirname(__file__), dataset)
  dtype: str = args.type
  all_columns = get_all_columns(dataset_dir, dtype)
  column_dir_getter = os.path.join(dataset_dir, "dir.sh")
  all_columns_dirs = [
    subprocess.run(
      [column_dir_getter, table_name, column_number],
      stdout=subprocess.PIPE,
      text=True,
      check=True,
    ).stdout.strip()
    for table_name, column_number in all_columns
  ]

  target_command: list[str] = args.target_command
  append_args: list[str] = args.append

  tasks = [target_command + [col_dir] + append_args for col_dir in all_columns_dirs]

  if not tasks:
    print("No (table, column) tasks found.", file=sys.stderr)
    return 1

  jobs = args.jobs if args.jobs > 0 else cpu_count()
  jobs = max(1, jobs)

  print(f"Running {len(tasks)} tasks with {jobs} parallel jobs...", file=sys.stderr)

  failures = []
  with Pool(processes=jobs) as pool:
    for ok, cmd, info in pool.imap_unordered(run_task, tasks):
      if ok:
        print(f"[OK] {' '.join(cmd)}")
      else:
        print(f"[FAIL] {' '.join(cmd)} -> {info}", file=sys.stderr)
        failures.append((' '.join(cmd), info))

  if failures:
    print(f"{len(failures)} task(s) failed. They are:", file=sys.stderr)
    for cmd, info in failures:
      print(f"  - {cmd} -> {info}", file=sys.stderr)
    return 2
  print("All tasks completed successfully.")
  return 0

if __name__ == "__main__":
  sys.exit(main())
