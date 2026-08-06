#pragma once

#include "casdec/util/common.hpp"

namespace casdec::plan {

using LevelIndexType = uint8_t;
using BufferIndexType = uint8_t;
using OffsetType = unsigned;

CASDEC_CONSTEXPR_STORAGE static constexpr LevelIndexType kMaxNumLevels = 4;

CASDEC_CONSTEXPR_STORAGE static constexpr BufferIndexType kOutputBufferIndex =
    (1u << 4) - 1u;

CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kOpAtomSize =
    2 * sizeof(OffsetType);

CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kPlanSize = 192u;

struct CASDEC_ALIGNAS(kOpAtomSize) Metadata {
  // Number of bytes per element.
  uint8_t elementSize;
  // Batches in a chunk. Normally 64K values per chunk, so 64. However, this can
  // be different for embedded chunks such as RLE running values.
  uint8_t numBatches;
  // Total number of levels.
  uint8_t numLevels : 4;
  // Total number of temporary buffers.
  uint8_t numBuffers : 4;
  // Number of instructions.
  uint8_t numInstructionAtoms;
  // Skip distance for each level if decompressed values can be reused.
  uint8_t skipDistance[kMaxNumLevels];
  // Break points offsets.
  OffsetType breakPoints[kMaxNumLevels - 1];

  unsigned sharedMemory() const;
  void dump(std::FILE *out, int level = 0) const;
};

CASDEC_CONSTEXPR_STORAGE static constexpr unsigned kMaxInstructionAtoms =
    (kPlanSize - sizeof(Metadata)) / kOpAtomSize;

struct CASDEC_ALIGNAS(kOpAtomSize) Plan : Metadata {
  std::byte instructions[kOpAtomSize * kMaxInstructionAtoms];

  void dump(std::FILE *out, int level = 0) const;
};
static_assert(sizeof(Plan) == kPlanSize);

} // namespace casdec::plan
