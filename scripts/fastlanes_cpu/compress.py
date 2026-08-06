#!/usr/bin/env python3

import argparse
import os

import pyfastlanes


def parse_args():
  parser = argparse.ArgumentParser(
    description="Convert a CSV column file to FastLanes format."
  )
  parser.add_argument(
    "data_dir",
    type=str,
    help="Path to the input directory containing the CSV column file and schema.",
  )
  parser.add_argument(
    "output_file",
    type=str,
    help="Path to the output FastLanes file.",
  )
  return parser.parse_args()


def main():
  args = parse_args()

  conn = pyfastlanes.connect()

  table_in = args.data_dir
  table_out = args.output_file

  if os.path.exists(table_out):
    os.remove(table_out)

  table = conn.inline_footer().read_csv(table_in)

  table.to_fls(table_out)


if __name__ == "__main__":
  main()
