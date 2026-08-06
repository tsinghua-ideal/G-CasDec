#pragma once

#include <array>
#include <map>
#include <numeric>
#include <vector>

#include "casdec/layout.hpp"

#include "./common.hpp"

namespace casdec::patch {

namespace fallback {

namespace detail {

template <typename Layout>
struct Range {
  using DType = Layout::DType;
  using SignedDType = std::make_signed_t<DType>;
  std::vector<std::pair<SignedDType, unsigned>> &histogram;
  bool valid = false;
  unsigned lowIndex = std::numeric_limits<unsigned>::max();
  unsigned highIndex = std::numeric_limits<unsigned>::max();
  // This is the estimated storage size for this range, assuming that a
  // bit-packing is applied after this.
  size_t estimatedSize = std::numeric_limits<size_t>::max();
  DType width(unsigned lowIndex, unsigned highIndex) {
    // Return the width of the range. To avoid undefined behavior of integer
    // overflow, we cast to unsigned first. The unsigned arithmetic is
    // always correct, whether low and high are positive or negative.
    return static_cast<DType>(histogram[highIndex].first) -
           static_cast<DType>(histogram[lowIndex].first);
  }
  static size_t estimateSize(unsigned width, unsigned numExceptions) {
    unsigned bitWidth = Layout::kDTypeWidth - std::countl_zero(width);
    return Layout::kSize * bitWidth / Layout::kDTypeWidth +
           sizeof(Span) * numSpans<Layout>(1) +
           (sizeof(PositionType) + sizeof(DType)) * numExceptions;
  }
  void accumulate(unsigned lowIndex, unsigned highIndex,
                  unsigned numExceptions) {
    auto estimatedSize =
        estimateSize(width(lowIndex, highIndex), numExceptions);
    if (!valid) {
      valid = true;
      this->lowIndex = lowIndex;
      this->highIndex = highIndex;
      this->estimatedSize = estimatedSize;
      return;
    }
    if (estimatedSize < this->estimatedSize) {
      this->lowIndex = lowIndex;
      this->highIndex = highIndex;
      this->estimatedSize = estimatedSize;
    }
  }
};

} // namespace detail

template <typename InputLayout = TransposedLayout<>>
inline void compressBatched(
    const typename InputLayout::DType *__restrict__ inputPtr,
    typename InputLayout::DType *__restrict__ outputPtr,
    Span *__restrict__ spansPtr, std::vector<PositionType> &positions,
    std::vector<typename InputLayout::DType> &exceptions, unsigned numBatches) {
  static_assert(InputLayout::kNumIterations <=
                    std::numeric_limits<PositionType>::max() + 1u,
                "PositionType is not large enough to hold position.");
  if (numBatches * kMaxNumEntries > Span::kMaxOffset + 1) {
    throw std::invalid_argument("Too many entries for the given offset limit.");
  }
  using SignedDType = std::make_signed_t<typename InputLayout::DType>;
  const auto input = InputLayout(inputPtr);
  const auto output = InputLayout(outputPtr);
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    std::array<unsigned, InputLayout::kNumLanes> laneStarts = {};
    std::array<unsigned, InputLayout::kNumLanes> laneCounts = {};

    // Get the frequency of each value in this batch.
    std::map<SignedDType, unsigned> freqMap;
    for (unsigned index = 0; index < InputLayout::kBatchSize; index++) {
      auto value = static_cast<SignedDType>(input.batch(batchId)[index]);
      freqMap[value]++;
    }
    // What we are trying to do here is to strip out the border values (in hope
    // that they are not frequent) and put them in the exceptions.
    // There is 1 constraint: We cannot treat too many values as exceptions. At
    // most kMaxNumEntries.
    // Under this constraint, we try to find a range [low, high] such that
    // (high - low) is minimized, so that we can use bitpacking.
    std::vector<std::pair<SignedDType, unsigned>> histogram(freqMap.begin(),
                                                            freqMap.end());
    auto best = detail::Range<InputLayout>(histogram);
    for (unsigned lowIndex = 0, leftCount = 0; lowIndex < histogram.size();
         lowIndex++) {
      const auto &[low, lowFreq] = histogram[lowIndex];
      for (unsigned highIndex = histogram.size(), rightCount = 0;
           highIndex-- > lowIndex;) {
        const auto &[high, highFreq] = histogram[highIndex];
        auto numExceptions = leftCount + rightCount;
        if (numExceptions > kMaxNumEntries) {
          // Cannot afford more exceptions.
          break;
        }
        // We found a valid range.
        best.accumulate(lowIndex, highIndex, numExceptions);
        // Next, add high to the exceptions.
        rightCount += highFreq;
      }
      leftCount += lowFreq;
    }
    assert(best.valid && "Should be able to find a valid range, i.e. when no "
                         "exceptions are used.");
    auto low = histogram[best.lowIndex].first;
    auto high = histogram[best.highIndex].first;
    // Encode the exceptions.
    for (unsigned logicalIndex = 0; logicalIndex < InputLayout::kBatchSize;
         logicalIndex++) {
      auto [lane, i] = InputLayout::laneAndIteratorFromLogical(logicalIndex);
      // The default fill value.
      auto fill = static_cast<typename InputLayout::DType>(
          histogram[std::midpoint(best.lowIndex, best.highIndex)].first);
      auto value = input.batch(batchId)(lane, i);
      auto signedValue = static_cast<SignedDType>(value);
      if (signedValue < low || signedValue > high) {
        // Exception.
        if (laneCounts[lane] == 0) {
          laneStarts[lane] = static_cast<unsigned>(positions.size());
        }
        ++laneCounts[lane];
        // It is guaranteed that the exceptions in a lane are all pushed
        // contiguously, before the exceptions of another lane get appended to
        // the vector.
        positions.push_back(static_cast<PositionType>(i));
        exceptions.push_back(value);
        // Use fill value in output.
        output.batch(batchId)(lane, i) = fill;
      } else {
        // Normal value.
        output.batch(batchId)(lane, i) = value;
        // Update fill value.
        fill = value;
      }
    }
    for (unsigned lane = 0; lane < InputLayout::kNumLanes; ++lane) {
      spansPtr[batchId * InputLayout::kNumLanes + lane] =
          Span(laneStarts[lane], laneCounts[lane]);
    }
  }
  assert(positions.size() == exceptions.size());
}

} // namespace fallback

} // namespace casdec::patch
