#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::ffor {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  OutputT reference;

  __device__ __forceinline__ Atom(const Params &params)
      : reference(*params.basePtr) {}

  __device__ __forceinline__ OutputT operator()(unsigned, InputT delta) {
    return reference + delta;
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

} // namespace casdec::ffor
