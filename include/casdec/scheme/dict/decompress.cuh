#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"
#include "./layout.hpp"

namespace casdec::dict {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using ValuesLayout = ValuesLayout<OutputLayout::kDTypeWidth>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  ValuesLayout values;

  __device__ __forceinline__ Atom(const Params &params)
      : values(params.valuesPtr) {}

  __device__ __forceinline__ OutputT operator()([[maybe_unused]] unsigned i,
                                                InputT index) {
    return values(index);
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
  mainloop::decompressBatchedFromConstantParams<Atom<OutputLayout>>(
      params, inoutPtr, numBatches);
}

} // namespace casdec::dict
