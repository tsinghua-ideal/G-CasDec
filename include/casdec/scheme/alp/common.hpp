#pragma once

#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>

#include "casdec/breakpoints.hpp"
#include "casdec/scheme/scheme.hpp"
#include "casdec/util/bit.hpp"
#include "casdec/util/common.hpp"

namespace casdec::alp {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;

using BreakPointType = BreakPointsType;
using PositionType = uint8_t;
using ExceptionType = float;

static_assert(CompressionDefaults::kNumBatchesPerChunk * Defaults::kBatchSize <=
              std::numeric_limits<BreakPointType>::max());

struct CASDEC_ALIGNAS(sizeof(uint16_t)) Scale {
  uint8_t factorIndex;
  uint8_t fractionIndex;
};
static_assert(sizeof(Scale) == sizeof(uint16_t));

struct Span {
  using StorageType = uint16_t;
  static inline constexpr unsigned kStorageBits = bitWidth<StorageType>();

  // Offset is local to one ALP vector's exception segment. The vector segment
  // itself is located by breakPoints[batchId - 1] / breakPoints[batchId].
  static inline constexpr unsigned kOffsetBits =
      std::bit_width(Defaults::kBatchSize - 1u);
  static inline constexpr unsigned kCountBits = kStorageBits - kOffsetBits;

  static inline constexpr unsigned kMaxOffset = (1u << kOffsetBits) - 1u;
  static inline constexpr unsigned kMaxCount = (1u << kCountBits) - 1u;

  static_assert(Defaults::kBatchSize <= kMaxOffset + 1u);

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

inline constexpr unsigned kFactorCount = 10;
inline constexpr unsigned kFractionCount = 11;
inline constexpr unsigned kMaxExponent = 10;
inline constexpr unsigned kSamplesPerVector = 32;
inline constexpr unsigned kMaxKCombinations = 5;
inline constexpr unsigned kSamplingEarlyExitThreshold = 2;
inline constexpr float kMagicNumber = 12582912.0f;
inline constexpr std::uint32_t kNegativeZero = 0x80000000u;
inline constexpr std::uint32_t kSignBitMask = 0x7fffffffu;
inline constexpr std::uint32_t kExponentialBitsMask = 0x7f800000u;
inline constexpr double kEncodingUpperLimit = 9223372036854774784.0;
inline constexpr double kEncodingLowerLimit = -9223372036854774784.0;

CASDEC_HOST_DEVICE CASDEC_INLINE constexpr int32_t
factorForIndex(uint8_t index) {
  switch (index) {
  case 0:
    return 1;
  case 1:
    return 10;
  case 2:
    return 100;
  case 3:
    return 1000;
  case 4:
    return 10000;
  case 5:
    return 100000;
  case 6:
    return 1000000;
  case 7:
    return 10000000;
  case 8:
    return 100000000;
  case 9:
    return 1000000000;
  default:
    CASDEC_UNREACHABLE("Invalid ALP factor index");
  }
}

CASDEC_HOST_DEVICE CASDEC_INLINE constexpr float
fractionForIndex(uint8_t index) {
  switch (index) {
  case 0:
    return 1.0f;
  case 1:
    return 0.1f;
  case 2:
    return 0.01f;
  case 3:
    return 0.001f;
  case 4:
    return 0.0001f;
  case 5:
    return 0.00001f;
  case 6:
    return 0.000001f;
  case 7:
    return 0.0000001f;
  case 8:
    return 0.00000001f;
  case 9:
    return 0.000000001f;
  case 10:
    return 0.0000000001f;
  default:
    CASDEC_UNREACHABLE("Invalid ALP fraction index");
  }
}

CASDEC_HOST_DEVICE CASDEC_INLINE constexpr float
exponentForIndex(uint8_t index) {
  switch (index) {
  case 0:
    return 1.0f;
  case 1:
    return 10.0f;
  case 2:
    return 100.0f;
  case 3:
    return 1000.0f;
  case 4:
    return 10000.0f;
  case 5:
    return 100000.0f;
  case 6:
    return 1000000.0f;
  case 7:
    return 10000000.0f;
  case 8:
    return 100000000.0f;
  case 9:
    return 1000000000.0f;
  case 10:
    return 10000000000.0f;
  default:
    CASDEC_UNREACHABLE("Invalid ALP exponent index");
  }
}

CASDEC_HOST_DEVICE CASDEC_INLINE int32_t applyFactor(const int32_t value,
                                                     const int32_t factor) {
  auto product = std::bit_cast<std::uint32_t>(value) *
                 std::bit_cast<std::uint32_t>(factor);
  return std::bit_cast<int32_t>(product);
}

CASDEC_HOST_DEVICE CASDEC_INLINE float
decodeValue(const int32_t encodedValue, const uint8_t factorIndex,
            const uint8_t fractionIndex) {
  return static_cast<float>(
             applyFactor(encodedValue, factorForIndex(factorIndex))) *
         fractionForIndex(fractionIndex);
}

template <typename Layout>
struct Parameters {
  const Span *spansPtr;
  const PositionType *positionsPtr;
  const ExceptionType *exceptionsPtr;
  Scale scale;

  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters(const BreakPointType *breakPoints,
                                              const Scale *scales,
                                              const Span *spans,
                                              const PositionType *positions,
                                              const ExceptionType *exceptions,
                                              unsigned batchId) {
    static_assert(Layout::kBatchSize <= Span::kMaxOffset + 1u,
                  "Span offset is not large enough to hold batch entries.");
    static_assert(Layout::kNumIterations <= Span::kMaxCount,
                  "Span count is not large enough to hold lane entries.");
    static_assert(Layout::kNumIterations <=
                      std::numeric_limits<PositionType>::max() + 1u,
                  "PositionType is not large enough to hold position.");
    auto begin =
        batchId == 0 ? 0u : static_cast<unsigned>(breakPoints[batchId - 1]);
    spansPtr = spans + batchId * Layout::kNumLanes;
    // Positions and exceptions are first advanced to the vector's exception
    // segment; Span::offset then selects the lane's local slice.
    positionsPtr = positions + begin;
    exceptionsPtr = exceptions + begin;
    scale = scales[batchId];
  }
};

} // namespace casdec::alp
