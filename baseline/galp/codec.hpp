#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace galp {

inline constexpr std::size_t kValuesPerVector = 1024;
inline constexpr std::size_t kLanes = 32;

struct HostColumn {
  std::size_t nValues{};        // Logical input values.
  std::size_t nEncodedValues{}; // Upstream ALP/G-ALP vector-padded values.
  std::size_t nVecs{};
  std::size_t nPackedValues{};
  std::size_t nExceptions{};
  std::size_t compressedSizeBytes{};

  std::vector<uint32_t> packedArray;
  std::vector<uint8_t> bitWidths;
  std::vector<std::size_t> vectorOffsets;
  std::vector<uint32_t> bases;
  std::vector<uint8_t> factorIndices;
  std::vector<uint8_t> fractionIndices;
  std::vector<std::size_t> exceptionsOffsets;
  std::vector<float> exceptions;
  std::vector<uint16_t> positions;
  std::vector<uint16_t> offsetsCounts;
};

std::vector<float> readFloatFile(const std::filesystem::path &path);

HostColumn encodeFloatColumn(std::span<const float> input);

void writeColumn(const HostColumn &column, const std::filesystem::path &outDir);

HostColumn readColumn(const std::filesystem::path &inDir);

std::size_t computeLogicalCompressedSize(const HostColumn &column);

} // namespace galp
