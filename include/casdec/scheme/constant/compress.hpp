#pragma once

#include "casdec/layout.hpp"

#include "./common.hpp"

namespace casdec::constant::fallback {

template <typename InputLayout = TransposedLayout<>>
inline bool
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                ConstantValueType *__restrict__ valuePtr, unsigned numBatches) {
  const size_t numValues = InputLayout::kBatchSize * numBatches;
  // It is useful to have constant compression even if numBatches == 0.
  if (numValues == 0) {
    *valuePtr = 0;
    return true;
  }
  auto value = *valuePtr = inputPtr[0];
  for (size_t i = 1; i < numValues; i++) {
    if (inputPtr[i] != value) {
      return false;
    }
  }
  return true;
}

} // namespace casdec::constant::fallback
