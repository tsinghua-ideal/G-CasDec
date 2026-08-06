#pragma once

#include "casdec/layout.hpp"

namespace casdec::delta::fallback {

template <typename InputLayout = TransposedLayout<>>
inline void
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                typename InputLayout::DType *__restrict__ basePtr,
                typename InputLayout::DType *__restrict__ deltasPtr,
                unsigned numBatches) {
  const auto input = InputLayout(inputPtr);
  const auto base = BaseVectorLayout<InputLayout>(basePtr);
  const auto deltas = InputLayout(deltasPtr);
#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    for (unsigned lane = 0; lane < InputLayout::kNumLanes; lane++) {
      base.batch(batchId)(lane) = input.batch(batchId)(lane, 0);
      deltas.batch(batchId)(lane, 0) = 0;
      for (unsigned i = 1; i < InputLayout::kNumIterations; i++) {
        deltas.batch(batchId)(lane, i) =
            input.batch(batchId)(lane, i) - input.batch(batchId)(lane, i - 1);
      }
    }
  }
}

} // namespace casdec::delta::fallback
