#pragma once

#include "casdec/layout.hpp"

namespace casdec::transpose::fallback {

template <typename OutputLayout = TransposedLayout<>>
inline void
compressBatched(const typename OutputLayout::DType *__restrict__ inputPtr,
                typename OutputLayout::DType *__restrict__ outputPtr,
                unsigned numBatches) {
  const auto output = OutputLayout(outputPtr);
#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    for (unsigned lane = 0; lane < OutputLayout::kNumLanes; lane++) {
      for (unsigned i = 0; i < OutputLayout::kNumIterations; i++) {
        output.batch(batchId)(lane, i) =
            inputPtr[batchId * OutputLayout::kBatchSize +
                     OutputLayout::logicalIndex(lane, i)];
      }
    }
  }
}

} // namespace casdec::transpose::fallback
