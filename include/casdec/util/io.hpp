#pragma once

#include <cassert>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <vector>

namespace casdec {

inline std::pair<std::ifstream, size_t>
openSizedFileStream(std::filesystem::path filename) {
  std::ifstream in(filename, std::ios::binary | std::ios::in);
  if (!in) {
    throw std::runtime_error("Error: Could not open output file.");
  }

  // Get number of bytes.
  in.ignore(std::numeric_limits<std::streamsize>::max());
  auto length = in.gcount();
  in.clear();
  in.seekg(0, std::ios_base::beg);

  return {std::move(in), static_cast<size_t>(length)};
}

template <typename T>
inline std::vector<T> readFromFile(std::filesystem::path filename) {
  auto [in, length] = openSizedFileStream(std::move(filename));

  assert(length % sizeof(T) == 0);
  std::vector<T> data(length / sizeof(T));

  in.read(reinterpret_cast<char *>(data.data()), length);
  return data;
}

template <typename T, size_t E>
inline void writeToFile(std::filesystem::path filename, std::span<T, E> data) {
  if (filename.has_parent_path()) {
    std::filesystem::create_directories(filename.parent_path());
  }
  std::ofstream out(filename, std::ios::binary | std::ios::out);
  if (!out) {
    throw std::runtime_error("Error: Could not open output file.");
  }

  out.write(reinterpret_cast<const char *>(data.data()),
            data.size() * sizeof(T));
}

} // namespace casdec
