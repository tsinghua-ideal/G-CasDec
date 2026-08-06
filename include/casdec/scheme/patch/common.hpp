#pragma once

#include "casdec/layout.hpp"
#include "casdec/scheme/scheme.hpp"
#include "casdec/util/bit.hpp"
#include "casdec/util/common.hpp"

namespace casdec::patch {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;

using PositionType = uint8_t;

// We need at most 5 bits to represent the number of all exceptions in a batch.
inline constexpr unsigned kNumEntriesBits = 5u;
// Which means we can have at most 31 exceptions in a batch.
inline constexpr unsigned kMaxNumEntries = (1u << kNumEntriesBits) - 1u;

struct Span {
  using StorageType = uint16_t;
  static inline constexpr unsigned kStorageBits = bitWidth<StorageType>();

  // The number of bits to represent the count of exceptions held by a lane in a
  // batch.
  static inline constexpr unsigned kCountBits = kNumEntriesBits;
  // Which means that the number of exceptions held by a lane in a batch is at
  // most:
  static inline constexpr unsigned kMaxCount = (1u << kCountBits) - 1u;
  static_assert(kMaxNumEntries <= kMaxCount);

  // The rest bits are used to represent the offset of the positions and
  // exceptions.
  static inline constexpr unsigned kOffsetBits = kStorageBits - kCountBits;
  // Which means that the offset (and the number of exceptions in a chunk) can
  // be at most:
  static inline constexpr unsigned kMaxOffset = (1u << kOffsetBits) - 1u;

  static_assert(
      CompressionDefaults::kNumBatchesPerChunk * kMaxNumEntries <= kMaxOffset,
      "StorageType is not large enough to hold all exceptions in a chunk.");

  StorageType offset : kOffsetBits;
  StorageType count : kCountBits;

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr Span() : offset(0), count(0) {}

  CASDEC_HOST_DEVICE CASDEC_INLINE constexpr Span(unsigned offset,
                                                  unsigned count)
      : offset(offset), count(count) {
    assert(offset <= kMaxOffset);
    assert(count <= kMaxCount);
  }
};
static_assert(sizeof(Span) == sizeof(Span::StorageType));

template <typename Layout>
CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
numSpans(unsigned numBatches) {
  return numBatches * Layout::kNumLanes;
}

template <typename Layout>
inline unsigned numEntriesFromSpans(const Span *spansPtr, unsigned numBatches) {
  unsigned numEntries = 0;
  for (unsigned i = 0; i < numSpans<Layout>(numBatches); ++i) {
    auto span = spansPtr[i];
    if (span.count == 0) {
      continue;
    }
    auto end =
        static_cast<unsigned>(span.offset) + static_cast<unsigned>(span.count);
    if (end > numEntries) {
      numEntries = end;
    }
  }
  return numEntries;
}

template <typename Layout>
struct Parameters {
  const Span *spansPtr;
  const PositionType *positionsPtr;
  const typename Layout::DType *exceptionsPtr;

  CASDEC_HOST_DEVICE CASDEC_INLINE
  Parameters(const Span *spansPtr, const PositionType *positionsPtr,
             const typename Layout::DType *exceptionsPtr, unsigned batchId) {
    static_assert(Layout::kNumIterations <=
                      std::numeric_limits<PositionType>::max() + 1u,
                  "PositionType is not large enough to hold position.");
    this->spansPtr = spansPtr + batchId * Layout::kNumLanes;
    this->positionsPtr = positionsPtr;
    this->exceptionsPtr = exceptionsPtr;
  }
};

} // namespace casdec::patch
