#include "codec.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "alp/alp-bindings.cuh"
#include "casdec/util/io.hpp"
#include "flsgpu/structs.cuh"

namespace galp {
namespace {

template <typename T>
void writeArray(const std::filesystem::path &path, std::span<const T> values) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Could not open output file: " + path.string());
  }
  if (!values.empty()) {
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size_bytes()));
  }
}

template <typename T>
std::vector<T> readArray(const std::filesystem::path &path,
                         std::size_t expectedCount) {
  auto [in, length] = casdec::openSizedFileStream(path);
  if (length != expectedCount * sizeof(T)) {
    throw std::runtime_error("Unexpected byte size for " + path.string());
  }
  std::vector<T> values(expectedCount);
  if (!values.empty()) {
    in.read(reinterpret_cast<char *>(values.data()),
            static_cast<std::streamsize>(length));
  }
  return values;
}

template <typename T>
std::vector<T> copyArray(const T *values, std::size_t count) {
  if (count == 0) {
    return {};
  }
  return std::vector<T>(values, values + count);
}

void writeSizeArray(const std::filesystem::path &path,
                    std::span<const std::size_t> values) {
  std::vector<uint64_t> stable(values.size());
  std::ranges::transform(values, stable.begin(),
                         [](std::size_t v) { return static_cast<uint64_t>(v); });
  writeArray<uint64_t>(path, stable);
}

std::vector<std::size_t> readSizeArray(const std::filesystem::path &path,
                                       std::size_t expectedCount) {
  auto stable = readArray<uint64_t>(path, expectedCount);
  std::vector<std::size_t> values(stable.size());
  std::ranges::transform(stable, values.begin(), [](uint64_t v) {
    if (v > std::numeric_limits<std::size_t>::max()) {
      throw std::runtime_error("Serialized offset does not fit in size_t");
    }
    return static_cast<std::size_t>(v);
  });
  return values;
}

std::vector<float> padInput(std::span<const float> input) {
  if (input.empty()) {
    throw std::runtime_error("G-ALP cannot compress an empty column");
  }

  const std::size_t nVecs =
      (input.size() + kValuesPerVector - 1) / kValuesPerVector;
  std::vector<float> padded(nVecs * kValuesPerVector);
  std::ranges::copy(input, padded.begin());
  std::fill(padded.begin() + static_cast<std::ptrdiff_t>(input.size()),
            padded.end(), input.back());
  return padded;
}

std::size_t getVectorExceptionCount(const HostColumn &column,
                                    std::size_t vecIndex) {
  const std::size_t begin = column.exceptionsOffsets[vecIndex];
  const std::size_t end = vecIndex + 1 < column.exceptionsOffsets.size()
                              ? column.exceptionsOffsets[vecIndex + 1]
                              : column.nExceptions;
  return end - begin;
}

template <typename T>
void requireKeyValue(std::ifstream &in, std::string_view expectedKey,
                     T &value) {
  std::string key;
  if (!(in >> key >> value) || key != expectedKey) {
    throw std::runtime_error("Malformed G-ALP metadata; expected key " +
                             std::string(expectedKey));
  }
}

} // namespace

std::vector<float> readFloatFile(const std::filesystem::path &path) {
  return casdec::readFromFile<float>(path);
}

HostColumn encodeFloatColumn(std::span<const float> input) {
  auto padded = padInput(input);

  auto alpColumn = alp::encode<float>(padded.data(), padded.size());
  auto extendedColumn = alpColumn.create_extended_column();

  HostColumn column;
  column.nValues = input.size();
  column.nEncodedValues = extendedColumn.get_n_values();
  column.nVecs = extendedColumn.get_n_vecs();
  column.nPackedValues = extendedColumn.ffor.bp.n_packed_values;
  column.nExceptions = extendedColumn.n_exceptions;
  column.compressedSizeBytes =
      extendedColumn.compressed_size_bytes_alp_extended;

  column.packedArray =
      copyArray(extendedColumn.ffor.bp.packed_array, column.nPackedValues);
  column.bitWidths = copyArray(extendedColumn.ffor.bp.bit_widths, column.nVecs);
  column.vectorOffsets =
      copyArray(extendedColumn.ffor.bp.vector_offsets, column.nVecs);
  column.bases = copyArray(extendedColumn.ffor.bases, column.nVecs);
  column.factorIndices =
      copyArray(extendedColumn.factor_indices, column.nVecs);
  column.fractionIndices =
      copyArray(extendedColumn.fraction_indices, column.nVecs);
  column.exceptionsOffsets =
      copyArray(extendedColumn.exceptions_offsets, column.nVecs);
  column.exceptions =
      copyArray(extendedColumn.exceptions, column.nExceptions);
  column.positions = copyArray(extendedColumn.positions, column.nExceptions);
  column.offsetsCounts =
      copyArray(extendedColumn.offsets_counts, column.nVecs * kLanes);

  flsgpu::host::free_column(extendedColumn);
  flsgpu::host::free_column(alpColumn);
  return column;
}

void writeColumn(const HostColumn &column, const std::filesystem::path &outDir) {
  std::filesystem::create_directories(outDir);

  {
    std::ofstream metadata(outDir / "metadata.txt");
    if (!metadata) {
      throw std::runtime_error("Could not open G-ALP metadata for writing");
    }
    metadata << "version 2\n";
    metadata << "n_values " << column.nValues << "\n";
    metadata << "n_encoded_values " << column.nEncodedValues << "\n";
    metadata << "n_vecs " << column.nVecs << "\n";
    metadata << "n_packed_values " << column.nPackedValues << "\n";
    metadata << "n_exceptions " << column.nExceptions << "\n";
    metadata << "compressed_size_bytes " << column.compressedSizeBytes << "\n";
  }

  writeArray<uint32_t>(outDir / "packed.u32", column.packedArray);
  writeArray<uint8_t>(outDir / "bit_widths.u8", column.bitWidths);
  writeSizeArray(outDir / "vector_offsets.u64", column.vectorOffsets);
  writeArray<uint32_t>(outDir / "bases.u32", column.bases);
  writeArray<uint8_t>(outDir / "factor_indices.u8", column.factorIndices);
  writeArray<uint8_t>(outDir / "fraction_indices.u8",
                      column.fractionIndices);
  writeSizeArray(outDir / "exceptions_offsets.u64",
                 column.exceptionsOffsets);
  writeArray<float>(outDir / "exceptions.f32", column.exceptions);
  writeArray<uint16_t>(outDir / "positions.u16", column.positions);
  writeArray<uint16_t>(outDir / "offsets_counts.u16", column.offsetsCounts);
}

HostColumn readColumn(const std::filesystem::path &inDir) {
  HostColumn column;
  {
    std::ifstream metadata(inDir / "metadata.txt");
    if (!metadata) {
      throw std::runtime_error("Could not open G-ALP metadata for reading");
    }
    uint64_t version = 0;
    requireKeyValue(metadata, "version", version);
    if (version != 2) {
      throw std::runtime_error("Unsupported G-ALP metadata version");
    }
    requireKeyValue(metadata, "n_values", column.nValues);
    requireKeyValue(metadata, "n_encoded_values", column.nEncodedValues);
    requireKeyValue(metadata, "n_vecs", column.nVecs);
    requireKeyValue(metadata, "n_packed_values", column.nPackedValues);
    requireKeyValue(metadata, "n_exceptions", column.nExceptions);
    requireKeyValue(metadata, "compressed_size_bytes",
                    column.compressedSizeBytes);
  }

  column.packedArray =
      readArray<uint32_t>(inDir / "packed.u32", column.nPackedValues);
  column.bitWidths = readArray<uint8_t>(inDir / "bit_widths.u8", column.nVecs);
  column.vectorOffsets =
      readSizeArray(inDir / "vector_offsets.u64", column.nVecs);
  column.bases = readArray<uint32_t>(inDir / "bases.u32", column.nVecs);
  column.factorIndices =
      readArray<uint8_t>(inDir / "factor_indices.u8", column.nVecs);
  column.fractionIndices =
      readArray<uint8_t>(inDir / "fraction_indices.u8", column.nVecs);
  column.exceptionsOffsets =
      readSizeArray(inDir / "exceptions_offsets.u64", column.nVecs);
  column.exceptions =
      readArray<float>(inDir / "exceptions.f32", column.nExceptions);
  column.positions =
      readArray<uint16_t>(inDir / "positions.u16", column.nExceptions);
  column.offsetsCounts =
      readArray<uint16_t>(inDir / "offsets_counts.u16", column.nVecs * kLanes);

  const auto computedSize = computeLogicalCompressedSize(column);
  if (computedSize != column.compressedSizeBytes) {
    throw std::runtime_error("G-ALP metadata compressed size mismatch");
  }
  return column;
}

std::size_t computeLogicalCompressedSize(const HostColumn &column) {
  std::size_t size = 0;
  for (std::size_t vecIndex = 0; vecIndex < column.nVecs; ++vecIndex) {
    size += static_cast<std::size_t>(column.bitWidths[vecIndex]) * kLanes *
            sizeof(float);
    size += getVectorExceptionCount(column, vecIndex) *
            (sizeof(float) + sizeof(uint16_t));
    size += sizeof(uint8_t);  // bit width
    size += sizeof(uint8_t);  // factor index
    size += sizeof(uint8_t);  // exponent/fraction index
    size += sizeof(uint32_t); // FFOR base
    size += kLanes * sizeof(uint16_t);
  }
  return size;
}

} // namespace galp
