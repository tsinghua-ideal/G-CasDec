#pragma once

#include "casdec/layout.hpp"

#include "../mainloop.cuh"
#include "../transpose/layout.hpp"
#include "./common.hpp"

namespace casdec::frequency {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using BaseVectorLayout = BaseVectorLayout<OutputLayout>;
  using DictLayout = transpose::SwizzledLayout<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;
  static_assert(OutputLayout::kDTypeWidth > bit::log2(OutputLayout::kBatchSize),
                "Index type width insufficient for indexing exceptions.");

  InputT index;
  DictLayout exceptions;
  OutputT top;

  __device__ __forceinline__ Atom(const Params &params)
      : index(BaseVectorLayout(params.basePtr)(threadIdx.x)),
        exceptions(params.exceptionsPtr, params.exceptionsOffset),
        top(*params.topPtr) {}

  __device__ __forceinline__ OutputT operator()([[maybe_unused]] unsigned i,
                                                InputT isException) {
    if (isException) {
      return exceptions(index++);
    }
    return top;
  }
};

template <typename OutputLayout = TransposedLayout<>>
__device__ __forceinline__ void
decompress(const typename Atom<OutputLayout>::Params &params,
           typename OutputLayout::DType *__restrict__ inoutPtr) {
  Fragment<OutputLayout> input;
  input.load(inoutPtr);
  auto output = GenericMemoryOutputFunctor<OutputLayout>(inoutPtr);
  mainloop::decompress(Atom<OutputLayout>(params), input, output);
}

} // namespace casdec::frequency
