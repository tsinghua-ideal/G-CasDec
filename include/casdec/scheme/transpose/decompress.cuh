#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::transpose {

template <typename Layout>
struct TransposeOutputFunctor {
  using OutputT = typename Layout::DType;

  OutputT *outputPtr;

  __device__ __forceinline__ TransposeOutputFunctor(OutputT *outputPtr)
      : outputPtr(outputPtr) {
    static_assert(std::is_same_v<OutputT, unsigned>,
                  "Only 32-bit element is supported for now.");
    static_assert(Layout::kNumIterations == 32,
                  "Swizzled transpose only supports 32 iterations.");
  }

  __device__ __forceinline__ void operator()(unsigned i,
                                             typename Layout::DType value) {
    auto [lo, hi] = Layout::logicalIndexLoHi(threadIdx.x, i);
    outputPtr[(lo ^ hi) + Layout::kNumIterations * hi] = value;
  }
};

template <typename Layout = TransposedLayout<>>
__device__ __forceinline__ void
decompress(const typename Layout::DType *__restrict__ inputPtr,
           typename Layout::DType *__restrict__ outputPtr) {
  auto input = InputBufferScheme<Layout>(inputPtr);
  auto output = TransposeOutputFunctor<Layout>(outputPtr);
  mainloop::decompress(std::move(input), output);
}

} // namespace casdec::transpose
