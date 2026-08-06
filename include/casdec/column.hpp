#pragma once

#include <cassert>
#include <cstring>
#include <span>

#include "casdec/util/alloc.hpp"
#include "casdec/util/common.hpp"

namespace casdec::column {

struct Column {
  // Number of bytes per element.
  uint16_t elementSize = CompressionDefaults::kElementSize;
  // Number of elements per batch.
  uint16_t numElementsPerBatch = 1024;
  // Batches in a chunk. Normally 64K values per chunk, so 64. However, this can
  // be different for trailing chunks.
  uint8_t numBatchesPerChunk = CompressionDefaults::kNumBatchesPerChunk;
  // Number of batches in the last chunk.
  uint8_t numBatchesInTrailingChunk = CompressionDefaults::kNumBatchesPerChunk;
  // Number of rows in the last batch.
  uint16_t numRowsInTrailingBatch = Defaults::kBatchSize;
  // Number of chunks.
  uint64_t numChunks = 0;

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t numBatches() const {
    return static_cast<size_t>(numChunks - 1) *
               static_cast<size_t>(numBatchesPerChunk) +
           static_cast<size_t>(numBatchesInTrailingChunk);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr bool
  isBatchOutOfBounds(unsigned chunkId, unsigned batchId) const {
    return chunkId + 1 == numChunks && batchId >= numBatchesInTrailingChunk;
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t paddedNumRows() const {
    return static_cast<size_t>(numElementsPerBatch) * numBatches();
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t numRows() const {
    return static_cast<size_t>(numElementsPerBatch) * (numBatches() - 1) +
           static_cast<size_t>(numRowsInTrailingBatch);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t
  uncompressedSizePerChunk() const {
    return static_cast<size_t>(elementSize) *
           static_cast<size_t>(numElementsPerBatch) *
           static_cast<size_t>(numBatchesPerChunk);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t
  paddedUncompressedSize() const {
    return static_cast<size_t>(elementSize) * paddedNumRows();
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr size_t uncompressedSize() const {
    return static_cast<size_t>(elementSize) * numRows();
  }

  static CASDEC_HOST_DEVICE CASDEC_INLINE Column
  fromHeader(const std::byte *raw) {
    return *reinterpret_cast<const Column *>(raw);
  }

  bool operator==(const Column &) const = default;
};

using OffsetType = uint64_t;

CASDEC_CONSTEXPR_STORAGE static constexpr OffsetType kCompressedDataAlignment =
    GPUTraits::kGlobalMemoryMaxAlignment;

// Format:
//  [0, 16): Column
//  [16, 16 + 8 * numChunks): chunk offsets
struct Decoder {
  static_assert(sizeof(Column) <= sizeof(OffsetType) * 2);

  const std::byte *const raw;

  CASDEC_HOST_DEVICE CASDEC_INLINE Decoder(const std::byte *raw) : raw(raw) {
    assert(reinterpret_cast<size_t>(raw) % alignof(OffsetType) == 0);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE const std::byte *
  getChunk(unsigned chunkId) const {
    auto *offsets = reinterpret_cast<const OffsetType *>(raw) + 2;
    return raw + offsets[chunkId];
  }

#ifdef __CUDA_ARCH__
  static __device__ __forceinline__ const std::byte *
  getCurrentChunk(const std::byte *compressed) {
    unsigned chunkId = blockIdx.y;
    auto columnDecoder = Decoder(compressed);
    return columnDecoder.getChunk(chunkId);
  }
#else
  static const std::byte *getCurrentChunk(const std::byte *) { return nullptr; }
#endif
};

struct Encoder {
  static_assert(sizeof(Column) <= sizeof(OffsetType) * 2);

  const Column column;
  OffsetType currentOffset = 0;
  std::vector<OffsetType> chunkOffsets;
  std::vector<std::byte> data;

  Encoder(Column column) : column(column) {}

  void append(std::span<const std::byte> appended) {
    assert(appended.size() % kCompressedDataAlignment == 0 &&
           "Data size must be a multiple of kCompressedDataAlignment.");
    data.insert(data.end(), appended.begin(), appended.end());
    chunkOffsets.push_back(currentOffset);
    currentOffset += appended.size();
  }

  size_t size() const {
    const OffsetType headerSize =
        sizeof(OffsetType) * (2 + chunkOffsets.size());
    const OffsetType dataOffset = alignTo(headerSize, kCompressedDataAlignment);
    return dataOffset + data.size();
  }

  void encode(std::byte *output) const {
    assert(reinterpret_cast<size_t>(output) % kCompressedDataAlignment == 0);

    const OffsetType headerSize =
        sizeof(OffsetType) * (2 + chunkOffsets.size());
    const OffsetType dataOffset = alignTo(headerSize, kCompressedDataAlignment);

    *reinterpret_cast<Column *>(output) = column;
    auto *offsets = reinterpret_cast<OffsetType *>(output) + 2;

    for (size_t i = 0; i < chunkOffsets.size(); ++i) {
      offsets[i] = chunkOffsets[i] + dataOffset;
    }

    std::memcpy(output + dataOffset, data.data(), data.size());
  }

  AlignedVector<std::byte, kCompressedDataAlignment> encode() const {
    AlignedVector<std::byte, kCompressedDataAlignment> buffer(size());
    encode(buffer.data());
    return buffer;
  }
};

} // namespace casdec::column
