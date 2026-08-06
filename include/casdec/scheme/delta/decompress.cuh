#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::delta {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using BaseVectorLayout = BaseVectorLayout<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  OutputT value;

  __device__ __forceinline__ Atom(const Params &params)
      : value(BaseVectorLayout(params.basePtr)(threadIdx.x)) {}

  __device__ __forceinline__ OutputT operator()(unsigned i, InputT delta) {
    value += delta;
    return value;
  }
};

template <typename OutputLayout = TransposedLayout<>>
__device__ __forceinline__ void
decompress(const typename Atom<OutputLayout>::Params &params,
           typename OutputLayout::DType *__restrict__ inoutPtr) {
  mainloop::decompress(Atom<OutputLayout>(params), inoutPtr);
}

template <typename OutputLayout>
__device__ inline void
decompressBatched(const typename Atom<OutputLayout>::Params &params,
                  typename OutputLayout::DType *__restrict__ inoutPtr,
                  unsigned numBatches) {
  mainloop::decompressBatchedFromUniformParams<Atom<OutputLayout>>(
      params, inoutPtr, numBatches);
}

} // namespace casdec::delta
