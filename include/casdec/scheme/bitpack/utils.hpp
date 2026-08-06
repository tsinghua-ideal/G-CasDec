#pragma once

#include <cassert>
#include <limits>
#include <span>

#include "casdec/util/common.hpp"

#ifndef CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT
// For Public BI integers, this is enough.
#define CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT 28u
#endif // CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT

// For some cases, we need 32.
#define CASDEC_BITPACK_BIT_WIDTH_MAX_FULL 32u

#ifdef CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED
#error CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED already defined
#endif

#define CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED                       \
  CASDEC_BITPACK_BIT_WIDTH_CASE(0)                                             \
  // End of CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED

#ifndef CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

#define CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED                       \
  CASDEC_BITPACK_BIT_WIDTH_CASE(1)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(2)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(3)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(4)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(5)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(6)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(7)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(8)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(9)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(10)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(11)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(12)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(13)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(14)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(15)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(16)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(17)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(18)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(19)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(20)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(21)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(22)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(23)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(24)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(25)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(26)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(27)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(28)                                            \
  // End of CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

#endif // CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

// Demo use case for CASDEC_BITPACK_BIT_WIDTH_CASE
#ifdef CASDEC_BITPACK_BIT_WIDTH_CASE
#error CASDEC_BITPACK_BIT_WIDTH_CASE already defined
#endif
#define CASDEC_BITPACK_BIT_WIDTH_CASE(W)                                       \
  static_assert(W <= CASDEC_BITPACK_BIT_WIDTH_MAX_FULL,                        \
                "Bit width exceeds maximum");
CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED
CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED
#undef CASDEC_BITPACK_BIT_WIDTH_CASE

namespace casdec::bitpack {

using WordType = uint32_t;

// Each 128 B is termed a line. This is because if 1024 values are packed into 1
// bit each, then it takes 128 bytes. So the physical size for bit width w is
// 128 * w bytes. We use the line offsets to index into the input data.
using LineOffsetType = uint16_t;

// Configuration for bit-packing. This is per-batch.
struct Config {
  uint8_t packedWidth : 7;
  bool isSigned : 1;
};

// This also includes the batchId and lineOffset for the batch.
struct BatchConfig {
  Config config;
  uint8_t batchId;
  LineOffsetType lineOffset;
};
static_assert(sizeof(BatchConfig) == sizeof(unsigned));

inline void encodeBatchConfigs(std::span<const Config> configs,
                               BatchConfig *batchConfigs) {
  assert(configs.size() <=
         std::numeric_limits<decltype(BatchConfig::batchId)>::max());
  LineOffsetType lineOffset = 0;
  for (unsigned batchId = 0; batchId < configs.size(); ++batchId) {
    batchConfigs[batchId] = {
        .config = configs[batchId],
        .batchId = static_cast<decltype(BatchConfig::batchId)>(batchId),
        .lineOffset = lineOffset,
    };
    lineOffset += static_cast<LineOffsetType>(configs[batchId].packedWidth);
  }
}

inline LineOffsetType numTotalLines(std::span<const BatchConfig> batchConfigs) {
  if (batchConfigs.empty()) {
    return 0;
  }
  const auto &last = batchConfigs.back();
  return last.lineOffset + last.config.packedWidth;
}

template <typename T>
CASDEC_HOST_DEVICE CASDEC_INLINE constexpr T zigzagEncode(T value) {
  static_assert(std::is_unsigned_v<T>);
  using SignedT = std::make_signed_t<T>;
  return (value << 1) ^ (static_cast<SignedT>(value) >> (sizeof(T) * 8 - 1));
}

template <typename T>
CASDEC_HOST_DEVICE CASDEC_INLINE constexpr T zigzagDecode(T value) {
  static_assert(std::is_unsigned_v<T>);
  using SignedT = std::make_signed_t<T>;
  return (value >> 1) ^ -(static_cast<SignedT>(value) & 1);
}

// Min value that can be bit-packed into the given width.
CASDEC_HOST_DEVICE CASDEC_INLINE constexpr int zigzagMin(unsigned w) {
  if (w == 0) {
    return 0;
  }
  return -(1 << (w - 1));
}

// Max value that can be bit-packed into the given width.
CASDEC_HOST_DEVICE CASDEC_INLINE constexpr int zigzagMax(unsigned w) {
  if (w == 0) {
    return 0;
  }
  return (1 << (w - 1)) - 1;
}

} // namespace casdec::bitpack
