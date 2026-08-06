#pragma once

#include <cassert>
#include <limits>

#include "casdec/layout.hpp"
#include "casdec/plan.hpp"

namespace casdec::chunk {

using Layout = DefaultLayout;

// Child is represented as offset from base pointer. The offset is uint8_t,
// because it seems the metadata are at most 256 bytes.
using NodeOffsetType = uint8_t;

CASDEC_CONSTEXPR_STORAGE static constexpr NodeOffsetType kInvalidNodeOffset = 0;

// Offset of compressed data within a chunk. At most 65536 values per chunk, so
// 32-bit integer is enough.
using OffsetType = unsigned;

// Alignment of metadata.
CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kMetadataAlignment =
    alignof(OffsetType);

// Maximum required alignment for compressed data.
CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kCompressedDataAlignment =
    GPUTraits::kGlobalMemoryMaxAlignment;

// Not wasting much space because we need to align to 128B anyway.
CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kMetadataSize = 384u;

CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kTreeSize = 192u;

// Chunk data codec:
//  [0, 4): Header
//  [4, 128): Nodes
//  [128, 256): Plan
//  [256, end): Compressed data

struct Header {
  // Number of bytes per element.
  uint8_t elementSize;
  // Batches in a chunk. Normally 64K values per chunk, so 64. However, this can
  // be different for embedded chunks such as RLE running values.
  uint8_t rootNumBatches;
  // The root node.
  NodeOffsetType root;
  // Whether plan is present.
  bool withPlan;

  CASDEC_HOST_DEVICE CASDEC_INLINE Header(
      unsigned root, unsigned elementSize = CompressionDefaults::kElementSize,
      unsigned rootNumBatches = CompressionDefaults::kNumBatchesPerChunk)
      : elementSize(elementSize), rootNumBatches(rootNumBatches), root(root),
        withPlan(false) {
    assert(root <= std::numeric_limits<decltype(this->root)>::max() &&
           rootNumBatches <=
               std::numeric_limits<decltype(this->rootNumBatches)>::max() &&
           elementSize <=
               std::numeric_limits<decltype(this->elementSize)>::max());
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
  uncompressedSizePerBatch() const {
    return elementSize * Layout::kBatchSize;
  }
};

static_assert(plan::kPlanSize + kTreeSize <= kMetadataSize);

struct CASDEC_ALIGNAS(kCompressedDataAlignment) Metadata {
  Header header;
  std::byte nodes[kTreeSize - sizeof(Header)];
  plan::Plan plan;

  static CASDEC_HOST_DEVICE CASDEC_INLINE const Metadata *
  fromRaw(const std::byte *raw) {
    return reinterpret_cast<const Metadata *>(raw);
  }
};
static_assert(sizeof(Metadata) == kMetadataSize);

} // namespace casdec::chunk
