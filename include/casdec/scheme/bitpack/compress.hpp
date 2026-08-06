#pragma once

#include <algorithm>
#include <cassert>
#include <span>

#include "./layout.hpp"

namespace casdec::bitpack::fallback {

struct PackedWidthResult {
  unsigned caseSigned;   // zigzag
  unsigned caseUnsigned; // no zigzag

  Config best() const {
    auto packedWidth = static_cast<decltype(Config::packedWidth)>(
        std::min(caseSigned, caseUnsigned));
    bool isSigned = caseSigned < caseUnsigned;
    return {packedWidth, isSigned};
  }
};

template <typename T, size_t E>
inline PackedWidthResult getPackedWidth(std::span<T, E> input) {
  constexpr unsigned kWidth = sizeof(T) * CHAR_BIT;
  unsigned clzSigned = kWidth, clzUnsigned = kWidth;
  for (const auto value : input) {
    auto encoded = zigzagEncode(value);
    clzSigned =
        std::min(clzSigned, static_cast<unsigned>(std::countl_zero(encoded)));
    clzUnsigned =
        std::min(clzUnsigned, static_cast<unsigned>(std::countl_zero(value)));
  }
  return {.caseSigned = kWidth - clzSigned,
          .caseUnsigned = kWidth - clzUnsigned};
}

template <typename T, size_t E>
inline Config tryCompress(std::span<T, E> input, unsigned maxPackedWidth) {
  auto result = getPackedWidth(input).best();
  if (result.packedWidth > maxPackedWidth) {
    // Invalid sentinel value.
    result.packedWidth = 65u;
  }
  return result;
}

template <typename InputLayout = TransposedLayout<>>
inline bool tryCompressBatched(const typename InputLayout::DType *inputPtr,
                               BatchConfig *batchConfigPtr, unsigned numBatches,
                               unsigned maxPackedWidth) {
  std::vector<Config> configs(numBatches);
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    const auto &config = configs[batchId] =
        tryCompress(std::span(inputPtr + InputLayout::kBatchSize * batchId,
                              static_cast<size_t>(InputLayout::kBatchSize)),
                    maxPackedWidth);
    if (config.packedWidth > maxPackedWidth) {
      // This batch is not worth compressing. Since we do not want to support
      // too large bit widths, we simply give up compressing the whole chunk if
      // any batch is not worth compressing.
      return false;
    }
  }
  bitpack::encodeBatchConfigs(configs, batchConfigPtr);
  return true;
}

template <typename InputLayout = TransposedLayout<>>
inline void compressBatched(const typename InputLayout::DType *inputPtr,
                            WordType *outputBuffer,
                            const BatchConfig *batchConfigPtr,
                            unsigned numBatches) {
  using InputType = typename InputLayout::DType;
  using OutputLayout = bitpack::Layout<0, InputLayout>;
  constexpr unsigned kWordWidth = OutputLayout::kWordWidth;
  const auto input = InputLayout(inputPtr);

#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    const auto &batchConfig = batchConfigPtr[batchId];
    const auto &[w, isSigned] = batchConfig.config;
    if (w == 0) {
      continue;
    }
    const auto output =
        OutputLayout(outputBuffer).atLineOffset(batchConfig.lineOffset);
    for (unsigned lane = 0; lane < InputLayout::kNumLanes; lane++) {
      const InputType mask = ~static_cast<InputType>(0u) >> (kWordWidth - w);
      unsigned wordIndex = 0u;
      unsigned filled = 0u;
      WordType cur = 0u;
      for (unsigned i = 0; i < InputLayout::kNumIterations; i++) {
        InputType src = input.batch(batchId)(lane, i);
        if (isSigned) {
          src = zigzagEncode(src);
        }
        const auto packed = src & mask;
        cur |= packed << filled;
        filled += w;
        if (filled >= kWordWidth) {
          output(lane, wordIndex) = cur;
          const auto overflow = filled - kWordWidth;
          cur = overflow == 0u ? 0u : packed >> (w - overflow);
          filled -= kWordWidth;
          wordIndex++;
        }
      }
    }
  }
}

} // namespace casdec::bitpack::fallback
