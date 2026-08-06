#!/usr/bin/env python

import argparse

def main(args):
  filename = args.filename
  head = args.head
  tail = args.tail
  with open(filename, 'rb') as f:
    # decode as 4-byte unsigned integers
    nbytes = 4
    data = f.read()
    assert len(data) % nbytes == 0, f"File size must be a multiple of {nbytes} bytes."
    print("Head:")
    for i in range(0, head * nbytes, nbytes):
      print(int.from_bytes(data[i:i+nbytes], 'little'))
    print("Tail:")
    for i in range(-tail * nbytes, 0, nbytes):
      print(int.from_bytes(data[i:i+nbytes], 'little'))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Preview a text file.")
  parser.add_argument("filename", type=str, help="The path to the text file to preview.")
  parser.add_argument("--head", type=int, default=10, help="Number of lines to preview from the start.")
  parser.add_argument("--tail", type=int, default=10, help="Number of lines to preview from the end.")
  args = parser.parse_args()
  main(args)
