#pragma once

#include "casdec/layout.hpp"

namespace casdec::ffor::fallback {

template <typename InputLayout = TransposedLayout<>>
inline void
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                typename InputLayout::DType *__restrict__ basePtr,
                typename InputLayout::DType *__restrict__ deltasPtr,
                unsigned numBatches) {
  static_assert(std::is_unsigned_v<typename InputLayout::DType>);
  using SignedDType = std::make_signed_t<typename InputLayout::DType>;
  const auto input = InputLayout(inputPtr);
  const auto deltas = InputLayout(deltasPtr);
#pragma omp parallel for
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    auto reference = static_cast<SignedDType>(input.batch(batchId)[0]);
    for (unsigned index = 1; index < InputLayout::kBatchSize; index++) {
      reference = std::min(
          reference, static_cast<SignedDType>(input.batch(batchId)[index]));
    }
    auto unsignedReference =
        static_cast<typename InputLayout::DType>(reference);
    basePtr[batchId] = unsignedReference;
    for (unsigned index = 0; index < InputLayout::kBatchSize; index++) {
      // Note: underflow is well-defined for unsigned integers in C++
      deltas.batch(batchId)[index] =
          input.batch(batchId)[index] - unsignedReference;
    }
  }
}

} // namespace casdec::ffor::fallback
