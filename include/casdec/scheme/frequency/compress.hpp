#pragma once

#include <unordered_map>
#include <vector>

#include "../breakpoints.hpp"

namespace casdec::frequency::fallback {

template <typename InputLayout = TransposedLayout<>>
inline void
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                typename InputLayout::DType *__restrict__ basePtr,
                typename InputLayout::DType *__restrict__ bitmapPtr,
                typename InputLayout::DType *__restrict__ topPtr,
                BreakPointsType *__restrict__ breakPointsPtr,
                std::vector<typename InputLayout::DType> &exceptions,
                unsigned numBatches) {
  constexpr unsigned kBatchSize = InputLayout::kBatchSize;
  const auto input = InputLayout(inputPtr);
  const auto base = BaseVectorLayout<InputLayout>(basePtr);
  const auto bitmap = InputLayout(bitmapPtr);
  std::vector<EmbeddedSegment<InputLayout>> segments(numBatches);
#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; ++batchId) {
    // Find top.
    std::unordered_map<typename InputLayout::DType, unsigned> occurrences;
    unsigned maxOccurrences = 0;
    unsigned top = 0;
    for (unsigned index = 0; index < kBatchSize; ++index) {
      auto value = input.batch(batchId)[index];
      unsigned count = ++occurrences[value];
      if (count > maxOccurrences) {
        maxOccurrences = count;
        top = value;
      }
    }
    topPtr[batchId] = top;

    // Compress.
    // Note: we have to reorder the data to some extent. Because we want
    // whenever the bitmap is 1, we extract an item from the segment.
    for (unsigned lane = 0; lane < InputLayout::kNumLanes; ++lane) {
      bool initialized = false;
      for (unsigned i = 0; i < InputLayout::kNumIterations; ++i) {
        auto value = input.batch(batchId)(lane, i);
        typename InputLayout::DType bit = value != top;
        bitmap.batch(batchId)(lane, i) = bit;
        if (bit) {
          if (!initialized) {
            // Initialize base.
            base.batch(batchId)(lane) = segments[batchId].size();
            initialized = true;
          }
          segments[batchId].add(value);
        }
      }
      if (!initialized) {
        // No exception in this lane.
        base.batch(batchId)(lane) = 0;
      }
    }
  }
  auto breakPointsEncoder = BreakPointsEncoder<InputLayout>();
  for (unsigned batchId = 0; batchId < segments.size(); ++batchId) {
    auto &segment = segments[batchId];
    breakPointsEncoder.commitSegment(std::move(segment));
    breakPointsEncoder.setPreferredPadding(topPtr[batchId]);
  }
  breakPointsEncoder.finalize();
  breakPointsEncoder.encode(breakPointsPtr, exceptions);
}

} // namespace casdec::frequency::fallback
