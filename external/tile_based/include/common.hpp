#pragma once

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>

inline int delta(int *&in, int *&out, int num_entries) {
  for (int i = num_entries - 1; i > 0; i--) {
    out[i] = in[i] - in[i - 1];
  }

  out[0] = 0;
  return 0;
}

template <typename T>
inline T *loadColumn(std::string col_path, int num_entries) {
  T *h_col = new T[num_entries];
  std::ifstream colData(col_path.c_str(), std::ios::in | std::ios::binary);
  if (!colData) {
    return NULL;
  }

  colData.read((char *)h_col, num_entries * sizeof(T));
  return h_col;
}

struct CompressionResult {
  std::unique_ptr<uint[]> arr;
  uint arr_byte_size;
  std::unique_ptr<uint[]> offsets;
  uint num_blocks;
};

inline int storeEncodedColumn(const char *ext, std::filesystem::path col_dir,
                              const CompressionResult &comp_res) {
  const auto &[arr, arr_byte_size, offsets, num_blocks] = comp_res;
  auto filename = col_dir / (std::string("data.") + ext);
  std::ofstream colData(filename.c_str(), std::ios::out | std::ios::binary);
  if (!colData) {
    std::cerr << "Unable to write column" << std::endl;
    return -1;
  }

  colData.write((const char *)arr.get(), arr_byte_size);
  colData.close();

  auto offsets_filename = col_dir / (std::string("data.") + ext + "off");
  std::ofstream offsetsData(offsets_filename.c_str(),
                            std::ios::out | std::ios::binary);
  if (!offsetsData) {
    std::cerr << "Unable to write offsets" << std::endl;
    return -1;
  }

  offsetsData.write((const char *)offsets.get(),
                    (num_blocks + 1) * sizeof(int));
  offsetsData.close();

  return 0;
}

struct encoded_column {
  // block_start[i] = byte at which ith block starts
  uint *block_start;
  // raw data
  uint *data;
  // number of bytes of raw data
  int data_size;
};

CompressionResult run_binpack(std::span<const uint> raw);
CompressionResult run_deltabinpack(std::span<const uint> raw);
std::array<CompressionResult, 2> run_rlebinpack(std::span<const uint> raw);
