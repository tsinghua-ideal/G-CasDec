#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::constant {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using OutputT = typename OutputLayout::DType;

  OutputT value;

  __device__ __forceinline__ Atom(const Params &params)
      : value(static_cast<OutputT>(params.value)) {}

  __device__ __forceinline__ OutputT operator()([[maybe_unused]] unsigned i) {
    return value;
  }
};

template <typename OutputLayout = TransposedLayout<>>
__device__ __forceinline__ void
decompress(const typename Atom<OutputLayout>::Params &params,
           typename OutputLayout::DType *__restrict__ outputPtr) {
  mainloop::decompress(Atom<OutputLayout>(params), outputPtr);
}

template <typename OutputLayout>
__device__ inline void
decompressBatched(const typename Atom<OutputLayout>::Params &params,
                  typename OutputLayout::DType *__restrict__ outputPtr,
                  unsigned numBatches) {
  mainloop::decompressBatchedFromConstantParams<Atom<OutputLayout>>(
      params, outputPtr, numBatches);
}

} // namespace casdec::constant
