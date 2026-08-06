#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "casdec/layout.hpp"
#include "casdec/util/statistics.hpp"

#include "./common.hpp"

namespace casdec::alp::fallback {

namespace detail {

inline constexpr size_t kRdSizeThresholdLimit = 22 * kSamplesPerVector;

inline constexpr size_t bitsIn(size_t bytes) {
  return bytes * std::numeric_limits<unsigned char>::digits;
}

inline constexpr size_t upstreamExceptionBits() {
  // Match G-ALP's scale selection cost model. Its exception positions are u16;
  // CasDec stores lane-local positions more compactly after selection.
  return bitsIn(sizeof(ExceptionType)) + bitsIn(sizeof(uint16_t));
}

inline constexpr size_t upstreamExceptionValueBits() {
  return bitsIn(sizeof(ExceptionType));
}

struct ScaleCombination {
  uint8_t fractionIndex = 0;
  uint8_t factorIndex = 0;

  constexpr bool
  operator==(const ScaleCombination &other) const noexcept = default;
  constexpr bool operator<(const ScaleCombination &other) const noexcept {
    if (fractionIndex != other.fractionIndex) {
      return fractionIndex < other.fractionIndex;
    }
    return factorIndex < other.factorIndex;
  }
};

struct State {
  ScaleCombination scale;
  uint8_t kCombinations = kMaxKCombinations;
  std::vector<ScaleCombination> bestKCombinations;
};

struct CountedScaleCombination {
  ScaleCombination scale;
  unsigned count;
};

inline bool isImpossibleToEncode(const float value) {
  return !std::isfinite(value) || value > kEncodingUpperLimit ||
         value < kEncodingLowerLimit || (value == 0.0f && std::signbit(value));
}

inline int32_t encodeValue(const float value, const uint8_t factorIndex,
                           const uint8_t fractionIndex,
                           const bool safe = true) {
  if (safe && isImpossibleToEncode(value)) {
    return std::numeric_limits<int32_t>::max();
  }
  float encoded =
      value * exponentForIndex(fractionIndex) * fractionForIndex(factorIndex);
  if (safe && isImpossibleToEncode(encoded)) {
    return std::numeric_limits<int32_t>::max();
  }
  encoded = encoded + kMagicNumber - kMagicNumber;
  constexpr float int32MinInclusive = -2147483648.0f;
  constexpr float int32MaxExclusive = 2147483648.0f;
  if (encoded < int32MinInclusive || encoded >= int32MaxExclusive) {
    if (safe) {
      return std::numeric_limits<int32_t>::max();
    }
    throw std::runtime_error("ALP encoded value does not fit int32");
  }
  return static_cast<int32_t>(encoded);
}

inline int32_t encodeValue(const float value, const ScaleCombination scale,
                           const bool safe = true) {
  return encodeValue(value, scale.factorIndex, scale.fractionIndex, safe);
}

inline float decodeValue(const int32_t encodedValue,
                         const ScaleCombination scale) {
  return casdec::alp::decodeValue(encodedValue, scale.factorIndex,
                                  scale.fractionIndex);
}

inline uint8_t countBits(std::uint32_t value) {
  if (value == 0) {
    return 0;
  }
  return static_cast<uint8_t>(std::numeric_limits<std::uint32_t>::digits) -
         static_cast<uint8_t>(std::countl_zero(value));
}

inline uint8_t countBits(const int32_t maxValue, const int32_t minValue) {
  return countBits(static_cast<std::uint32_t>(maxValue) -
                   static_cast<std::uint32_t>(minValue));
}

inline bool compareBestCombinations(const CountedScaleCombination &lhs,
                                    const CountedScaleCombination &rhs) {
  if (lhs.count != rhs.count) {
    return lhs.count > rhs.count;
  }
  if (lhs.scale.fractionIndex != rhs.scale.fractionIndex) {
    return lhs.scale.fractionIndex > rhs.scale.fractionIndex;
  }
  return lhs.scale.factorIndex > rhs.scale.factorIndex;
}

template <typename InputLayout>
inline std::vector<float>
firstLevelSample(const typename InputLayout::DType *inputPtr, size_t numRows) {
  // Match upstream cost model.
  constexpr unsigned kRowGroupVectors = 100;
  constexpr unsigned kRowGroupVectorSamples = 8;
  constexpr unsigned kRowGroupSamplesJump =
      kRowGroupVectors / kRowGroupVectorSamples;
  constexpr auto kRowGroupSize = kRowGroupVectors * InputLayout::kBatchSize;

  const auto input = InputLayout(inputPtr);
  std::vector<float> sample;
  const size_t portionToSample =
      std::min(static_cast<size_t>(kRowGroupSize), numRows);
  const auto availableVectors = static_cast<size_t>(std::ceil(
      static_cast<double>(portionToSample) / InputLayout::kBatchSize));
  size_t dataIdx = 0;
  for (size_t vectorIdx = 0; vectorIdx < availableVectors; ++vectorIdx) {
    const size_t currentVectorSize = std::min(
        numRows - dataIdx, static_cast<size_t>(InputLayout::kBatchSize));

    if (vectorIdx % kRowGroupSamplesJump != 0) {
      dataIdx += currentVectorSize;
      continue;
    }
    const auto increment = std::max(
        1, static_cast<int>(std::ceil(static_cast<double>(currentVectorSize) /
                                      kSamplesPerVector)));
    if (currentVectorSize < kSamplesPerVector && !sample.empty()) {
      dataIdx += currentVectorSize;
      continue;
    }

    const auto inputBatch = input.batch(vectorIdx);
    for (size_t i = 0; i < currentVectorSize; i += increment) {
      sample.push_back(
          std::bit_cast<float>(inputBatch[InputLayout::logicalToPhysical(i)]));
    }
    dataIdx += currentVectorSize;
  }
  return sample;
}

template <typename InputLayout>
inline void findTopKCombinations(const typename InputLayout::DType *inputPtr,
                                 size_t numRows, State &state) {
  const auto sample = firstLevelSample<InputLayout>(inputPtr, numRows);
  if (sample.empty()) {
    throw std::runtime_error("ALP sampling produced no values");
  }

  const auto nVectorsToSample = static_cast<size_t>(
      std::ceil(static_cast<double>(sample.size()) / kSamplesPerVector));
  const auto sampleSize = std::min(sample.size(), size_t(kSamplesPerVector));
  std::map<ScaleCombination, unsigned> globalCombinations;
  size_t sampleOffset = 0;

  size_t bestEstimatedCompressionSize =
      sampleSize * upstreamExceptionBits() +
      sampleSize * upstreamExceptionValueBits();

  for (size_t sampleVector = 0; sampleVector < nVectorsToSample;
       ++sampleVector) {
    ScaleCombination foundScale;
    size_t sampleEstimatedCompressionSize =
        sampleSize * upstreamExceptionBits() +
        sampleSize * upstreamExceptionValueBits();

    for (int fractionIndex = kMaxExponent; fractionIndex >= 0;
         --fractionIndex) {
      const int maxFactorIndex =
          std::min(fractionIndex, static_cast<int>(kFactorCount - 1));
      for (int factorIndex = maxFactorIndex; factorIndex >= 0; --factorIndex) {
        const auto candidate = ScaleCombination{
            .fractionIndex = static_cast<uint8_t>(fractionIndex),
            .factorIndex = static_cast<uint8_t>(factorIndex),
        };
        uint16_t exceptionsCount = 0;
        uint16_t nonExceptionsCount = 0;
        int32_t maxEncodedValue = std::numeric_limits<int32_t>::min();
        int32_t minEncodedValue = std::numeric_limits<int32_t>::max();

        const auto currentSampleSize =
            std::min(sampleSize, sample.size() - sampleOffset);
        for (size_t i = 0; i < currentSampleSize; ++i) {
          const float actualValue = sample[sampleOffset + i];
          const int32_t encodedValue = encodeValue(actualValue, candidate);
          const float decodedValue = decodeValue(encodedValue, candidate);
          if (decodedValue == actualValue) {
            ++nonExceptionsCount;
            maxEncodedValue = std::max(maxEncodedValue, encodedValue);
            minEncodedValue = std::min(minEncodedValue, encodedValue);
          } else {
            ++exceptionsCount;
          }
        }

        if (nonExceptionsCount < 2) {
          continue;
        }

        const auto estimatedBitsPerValue =
            countBits(maxEncodedValue, minEncodedValue);
        size_t estimatedCompressionSize = sampleSize * estimatedBitsPerValue;
        estimatedCompressionSize += exceptionsCount * upstreamExceptionBits();

        if ((estimatedCompressionSize < sampleEstimatedCompressionSize) ||
            (estimatedCompressionSize == sampleEstimatedCompressionSize &&
             foundScale.fractionIndex < fractionIndex) ||
            (estimatedCompressionSize == sampleEstimatedCompressionSize &&
             foundScale.fractionIndex == fractionIndex &&
             foundScale.factorIndex < factorIndex)) {
          sampleEstimatedCompressionSize = estimatedCompressionSize;
          foundScale = ScaleCombination{
              .fractionIndex = static_cast<uint8_t>(fractionIndex),
              .factorIndex = static_cast<uint8_t>(factorIndex),
          };
          bestEstimatedCompressionSize = std::min(
              bestEstimatedCompressionSize, sampleEstimatedCompressionSize);
        }
      }
    }

    ++globalCombinations[foundScale];
    sampleOffset += sampleSize;
  }

  if (bestEstimatedCompressionSize >= kRdSizeThresholdLimit) {
    ++statistics::numAlpRdFallbackNeeded;
    spdlog::warn(
        "ALP-RD fallback was selected by G-ALP sampling "
        "(best estimated size {} >= threshold {}), but CasDec does not "
        "implement ALP-RD; continuing with ALP encoding",
        bestEstimatedCompressionSize, kRdSizeThresholdLimit);
  }

  std::vector<CountedScaleCombination> bestKCombinations;
  bestKCombinations.reserve(globalCombinations.size());
  for (const auto &[scale, count] : globalCombinations) {
    bestKCombinations.push_back({
        .scale = scale,
        .count = count,
    });
  }
  std::ranges::sort(bestKCombinations, compareBestCombinations);
  state.kCombinations = static_cast<uint8_t>(
      std::min<size_t>(state.kCombinations, bestKCombinations.size()));
  state.bestKCombinations.clear();
  for (unsigned i = 0; i < state.kCombinations; ++i) {
    state.bestKCombinations.push_back(bestKCombinations[i].scale);
  }
  if (state.bestKCombinations.empty()) {
    state.bestKCombinations.emplace_back();
    state.kCombinations = 1;
  }
}

template <typename InputLayout>
inline void findBestExponentFactorFromCombinations(InputLayout inputBatch,
                                                   State &state) {
  ScaleCombination foundScale;
  uint64_t bestEstimatedCompressionSize = 0;
  uint8_t worseThresholdCount = 0;
  const int sampleIncrement = std::max(
      1, static_cast<int>(InputLayout::kBatchSize / kSamplesPerVector));

  for (size_t k = 0; k < state.kCombinations; ++k) {
    const auto candidate = state.bestKCombinations[k];
    uint32_t exceptionCount = 0;
    int32_t maxEncodedValue = std::numeric_limits<int32_t>::min();
    int32_t minEncodedValue = std::numeric_limits<int32_t>::max();

    for (size_t sampleIdx = 0; sampleIdx < InputLayout::kBatchSize;
         sampleIdx += sampleIncrement) {
      const auto physicalIndex = InputLayout::logicalToPhysical(sampleIdx);
      const float actualValue = std::bit_cast<float>(inputBatch[physicalIndex]);
      const int32_t encodedValue = encodeValue(actualValue, candidate);
      const float decodedValue = decodeValue(encodedValue, candidate);
      if (decodedValue == actualValue) {
        maxEncodedValue = std::max(maxEncodedValue, encodedValue);
        minEncodedValue = std::min(minEncodedValue, encodedValue);
      } else {
        ++exceptionCount;
      }
    }

    const auto estimatedBitsPerValue =
        countBits(maxEncodedValue, minEncodedValue);
    uint64_t estimatedCompressionSize =
        kSamplesPerVector * estimatedBitsPerValue;
    estimatedCompressionSize += exceptionCount * upstreamExceptionBits();

    if (k == 0) {
      bestEstimatedCompressionSize = estimatedCompressionSize;
      foundScale = candidate;
      continue;
    }
    if (estimatedCompressionSize >= bestEstimatedCompressionSize) {
      ++worseThresholdCount;
      if (worseThresholdCount == kSamplingEarlyExitThreshold) {
        break;
      }
      continue;
    }
    bestEstimatedCompressionSize = estimatedCompressionSize;
    foundScale = candidate;
    worseThresholdCount = 0;
  }

  state.scale = foundScale;
}

template <typename InputLayout>
inline void encodeVector(InputLayout inputBatch, InputLayout outputBatch,
                         Span *spansPtr, std::vector<PositionType> &positions,
                         std::vector<ExceptionType> &exceptions,
                         BreakPointType &breakPoint, Scale &scale,
                         State &state) {
  if (state.kCombinations > 1) {
    findBestExponentFactorFromCombinations<InputLayout>(inputBatch, state);
  } else {
    state.scale = state.bestKCombinations[0];
  }

  std::vector<unsigned> exceptionIndices;
  exceptionIndices.reserve(InputLayout::kBatchSize);
  int32_t nonExceptionValue = 0;
  bool foundNonException = false;

  for (unsigned i = 0; i < InputLayout::kBatchSize; ++i) {
    const auto physicalIndex = InputLayout::logicalToPhysical(i);
    const auto actualBits = inputBatch[physicalIndex];
    const bool isSpecial =
        ((actualBits & kSignBitMask) >= kExponentialBitsMask) ||
        actualBits == kNegativeZero;
    if (isSpecial) {
      outputBatch[physicalIndex] = 0;
      exceptionIndices.push_back(i);
      continue;
    }
    const float value = std::bit_cast<float>(actualBits);
    const auto encoded = encodeValue(value, state.scale);
    outputBatch[physicalIndex] = std::bit_cast<std::uint32_t>(encoded);
    const float decoded = decodeValue(encoded, state.scale);
    if (decoded != value) {
      exceptionIndices.push_back(i);
    } else if (!foundNonException) {
      nonExceptionValue = encoded;
      foundNonException = true;
    }
  }

  const unsigned batchBegin = static_cast<unsigned>(positions.size());
  std::array<unsigned, InputLayout::kNumLanes> laneStarts = {};
  std::array<unsigned, InputLayout::kNumLanes> laneCounts = {};
  for (const auto index : exceptionIndices) {
    auto [lane, i] = InputLayout::laneAndIteratorFromLogical(index);
    const auto physicalIndex = InputLayout::logicalToPhysical(index);
    outputBatch[physicalIndex] =
        std::bit_cast<std::uint32_t>(nonExceptionValue);
    if (laneCounts[lane] == 0) {
      laneStarts[lane] = static_cast<unsigned>(positions.size()) - batchBegin;
    }
    ++laneCounts[lane];
    positions.push_back(static_cast<PositionType>(i));
    exceptions.push_back(std::bit_cast<float>(inputBatch[physicalIndex]));
  }
  for (unsigned lane = 0; lane < InputLayout::kNumLanes; ++lane) {
    spansPtr[lane] = Span(laneStarts[lane], laneCounts[lane]);
  }

  scale.factorIndex = state.scale.factorIndex;
  scale.fractionIndex = state.scale.fractionIndex;
  breakPoint = static_cast<BreakPointType>(exceptions.size());
}

} // namespace detail

using ScaleSelectionState = detail::State;

template <typename InputLayout = TransposedLayout<>>
inline ScaleSelectionState
makeScaleSelectionStateBatched(const typename InputLayout::DType *inputPtr,
                               size_t numRows) {
  ScaleSelectionState state;
  detail::findTopKCombinations<InputLayout>(inputPtr, numRows, state);
  return state;
}

template <typename InputLayout = TransposedLayout<>>
inline void
compressBatched(const typename InputLayout::DType *inputPtr,
                typename InputLayout::DType *outputPtr,
                std::vector<BreakPointType> &breakPoints,
                std::vector<Scale> &scales, std::vector<Span> &spans,
                std::vector<PositionType> &positions,
                std::vector<ExceptionType> &exceptions, unsigned numBatches,
                const ScaleSelectionState *scaleSelectionState) {
  static_assert(std::is_same_v<typename InputLayout::DType, std::uint32_t>);
  static_assert(InputLayout::kNumIterations <= Span::kMaxCount);
  static_assert(InputLayout::kBatchSize <= Span::kMaxOffset + 1u);
  static_assert(InputLayout::kNumIterations <=
                    std::numeric_limits<PositionType>::max() + 1u,
                "PositionType is not large enough to hold position.");

  const auto output = InputLayout(outputPtr);
  breakPoints.resize(numBatches);
  scales.resize(numBatches);
  spans.resize(numSpans<InputLayout>(numBatches));

  ScaleSelectionState state;
  if (scaleSelectionState) {
    state = *scaleSelectionState;
  } else {
    detail::findTopKCombinations<InputLayout>(
        inputPtr, numBatches * InputLayout::kBatchSize, state);
  }

  const auto input = InputLayout(inputPtr);
  for (unsigned batchId = 0; batchId < numBatches; ++batchId) {
    detail::encodeVector<InputLayout>(
        input.batch(batchId), output.batch(batchId),
        spans.data() + batchId * InputLayout::kNumLanes, positions, exceptions,
        breakPoints[batchId], scales[batchId], state);
  }
}

} // namespace casdec::alp::fallback
