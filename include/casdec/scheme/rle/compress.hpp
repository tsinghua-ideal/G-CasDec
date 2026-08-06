#pragma once

#include "../breakpoints.hpp"
#include "../delta/compress.hpp"

namespace casdec::rle::fallback {

template <typename InputLayout = TransposedLayout<>>
inline void
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                typename InputLayout::DType *__restrict__ basePtr,
                typename InputLayout::DType *__restrict__ deltasPtr,
                BreakPointsType *__restrict__ breakPointsPtr,
                std::vector<typename InputLayout::DType> &values,
                unsigned numBatches) {
  constexpr unsigned kBatchSize = InputLayout::kBatchSize;
  const auto input = InputLayout(inputPtr);
  auto tempOutput =
      std::vector<typename InputLayout::DType>(numBatches * kBatchSize);
  std::vector<EmbeddedSegment<InputLayout>> segments(numBatches);
#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; ++batchId) {
    typename InputLayout::DType lastValue = 0;
    for (unsigned index = 0; index < kBatchSize; ++index) {
      unsigned physicalIndex = InputLayout::logicalToPhysical(index);
      auto value = input.batch(batchId)[physicalIndex];
      if (index == 0 || value != lastValue) {
        segments[batchId].add(value);
        lastValue = value;
      }
      tempOutput[batchId * kBatchSize + physicalIndex] =
          segments[batchId].size() - 1;
    }
  }
  auto breakPointsEncoder = BreakPointsEncoder<InputLayout>();
  for (auto &segment : segments) {
    breakPointsEncoder.commitSegment(std::move(segment));
  }
  breakPointsEncoder.finalize();
  breakPointsEncoder.encode(breakPointsPtr, values);
  delta::fallback::compressBatched<InputLayout>(tempOutput.data(), basePtr,
                                                deltasPtr, numBatches);
}

} // namespace casdec::rle::fallback
