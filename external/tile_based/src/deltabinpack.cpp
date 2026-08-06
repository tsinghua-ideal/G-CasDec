#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>

#include "common.hpp"

using namespace std;

uint deltaBinPack(int *in, int *out, uint *block_offsets, uint num_entries) {
  uint offset = 0;

  uint block_size = 128;
  uint elem_per_thread = 4;
  uint tile_size = block_size * elem_per_thread;

  uint miniblock_count = 4;
  uint total_count = num_entries;
  uint first_val = in[0];

  out[0] = block_size;
  out[1] = miniblock_count;
  out[2] = total_count;
  out[3] = first_val;

  offset += 4;

  for (uint tile_start = 0; tile_start < num_entries; tile_start += tile_size) {
    uint block_index = tile_start / block_size;
    int first_val = in[0];

    out[offset] = first_val;
    offset++;

    if (tile_start == 0) {
      for (int i = 0; i < 512; i++)
        cout << in[i] << " ";
      cout << endl;
    }

    // Compute the deltas
    for (int i = tile_size - 1; i > 0; i--) {
      in[i] = in[i] - in[i - 1];
    }
    in[0] = 0;

    for (uint block_start = 0; block_start < block_size * 4;
         block_start += block_size, block_index += 1) {
      block_offsets[block_index] = offset;

      // For FOR - Find min val
      int min_val = in[0];
      for (uint i = 1; i < block_size; i++) {
        if (in[i] < min_val)
          min_val = in[i];
      }

      for (uint i = 0; i < block_size; i++) {
        in[i] = in[i] - min_val;
      }

      out[offset] = min_val;
      offset++;

      if (tile_start == 0) {
        cout << "MinVal " << min_val << endl;
        for (int i = 0; i < 128; i++)
          cout << in[i] << " ";
        cout << endl;
      }

      // Subtracting min_val ensures that all input vals are >= 0
      // Going forward in and out will both be treated as unsigned integers.
      uint *inp = (uint *)in;
      uint *outp = (uint *)out;

      uint miniblock_size = block_size / miniblock_count;
      auto miniblock_bitwidths = std::make_unique<uint[]>(miniblock_count);
      for (uint i = 0; i < miniblock_count; i++)
        miniblock_bitwidths[i] = 0;

      for (uint miniblock = 0; miniblock < miniblock_count; miniblock++) {
        for (uint i = 0; i < miniblock_size; i++) {
          uint bitwidth =
              uint(ceil(log2(inp[miniblock * miniblock_size + i] + 1)));
          if (bitwidth > miniblock_bitwidths[miniblock])
            miniblock_bitwidths[miniblock] = bitwidth;
        }
        if (tile_start == 0)
          cout << "miniblock_bitwidth " << miniblock_bitwidths[miniblock]
               << endl;
      }

      // Extra for Simple BinPack
      uint max_bitwidth = miniblock_bitwidths[0];
      for (uint i = 1; i < miniblock_count; i++)
        max_bitwidth = max(max_bitwidth, miniblock_bitwidths[i]);
      for (uint i = 0; i < miniblock_count; i++)
        miniblock_bitwidths[i] = max_bitwidth;
      if (tile_start == 0)
        cout << "max_bitwidth " << max_bitwidth << endl;

      outp[offset] = miniblock_bitwidths[0] + (miniblock_bitwidths[1] << 8) +
                     (miniblock_bitwidths[2] << 16) +
                     (miniblock_bitwidths[3] << 24);
      offset++;

      for (uint miniblock = 0; miniblock < miniblock_count; miniblock++) {
        uint bitwidth = miniblock_bitwidths[miniblock];
        uint shift = 0;
        for (uint i = 0; i < miniblock_size; i++) {
          if (shift + bitwidth > 32) {
            if (shift != 32)
              outp[offset] += inp[miniblock * miniblock_size + i] << shift;
            offset++;
            shift = (shift + bitwidth) & (32 - 1);
            outp[offset] =
                inp[miniblock * miniblock_size + i] >> (bitwidth - shift);
          } else {
            outp[offset] += inp[miniblock * miniblock_size + i] << shift;
            shift += bitwidth;
          }
        }
        offset++;
      }

      // Increment the input pointer by block size
      in += block_size;
    }
  }

  block_offsets[num_entries / block_size] = offset;

  return offset;
}

CompressionResult run_deltabinpack(std::span<const uint> raw) {
  size_t len = raw.size();

  int block_size = 128;
  int elem_per_thread = 4;
  int tile_size = block_size * elem_per_thread;
  int adjusted_len = ((len + tile_size - 1) / tile_size) * tile_size;
  uint num_blocks = adjusted_len / block_size;

  auto col = std::make_unique<uint[]>(adjusted_len);
  memcpy(col.get(), raw.data(), len * sizeof(int));

  auto out = std::make_unique<uint[]>(adjusted_len);
  auto offsets = std::make_unique<uint[]>(num_blocks + 1);

  // extend with the last value to make it multiple of 128
  for (int i = len; i < adjusted_len; i++)
    col[i] = raw[len - 1];

  int *coli = reinterpret_cast<int *>(col.get());
  int *outi = reinterpret_cast<int *>(out.get());
  uint arr_byte_size = deltaBinPack(coli, outi, offsets.get(), adjusted_len);
  cout << "Delta BinPack Compression Results:" << endl;
  cout << "Num Elements " << len << endl;
  cout << "Input: ArrSize " << len * 4 << endl;
  cout << "Output: ArrSize " << arr_byte_size << " Offsets " << num_blocks + 1
       << endl;

  return {
      .arr = std::move(out),
      .arr_byte_size = arr_byte_size * 4,
      .offsets = std::move(offsets),
      .num_blocks = num_blocks,
  };
}
