#pragma once

#include <bit>

#include "casdec/layout.hpp"

#include "./common.hpp"

namespace casdec::alp {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  unsigned count;
  unsigned index;
  const PositionType *positionsPtr;
  const ExceptionType *exceptionsPtr;
  unsigned nextPosition;
  OutputT nextException;
  int32_t factor;
  float fraction;

  // Possibly diverging.
  __device__ __forceinline__ void readNextException() {
    if (index < count) {
      nextPosition = positionsPtr[index];
      nextException = std::bit_cast<OutputT>(exceptionsPtr[index]);
      ++index;
    } else {
      nextPosition = OutputLayout::kNumIterations;
      nextException = {};
    }
  }

  __device__ __forceinline__ Atom(const Params &params) : index(0) {
    auto span = params.spansPtr[threadIdx.x];
    count = span.count;
    positionsPtr = params.positionsPtr + span.offset;
    exceptionsPtr = params.exceptionsPtr + span.offset;
    factor = factorForIndex(params.scale.factorIndex);
    fraction = fractionForIndex(params.scale.fractionIndex);
    readNextException();
  }

  __device__ __forceinline__ OutputT operator()(unsigned i, InputT value) {
    const auto encoded = std::bit_cast<int32_t>(value);
    const auto decoded =
        static_cast<float>(applyFactor(encoded, factor)) * fraction;
    value = std::bit_cast<OutputT>(decoded);
    if (i == nextPosition) {
      value = nextException;
      readNextException();
    }
    // Make sure that the threads converge.
    __syncwarp();
    return value;
  }
};

} // namespace casdec::alp
