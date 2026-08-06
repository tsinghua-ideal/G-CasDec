#pragma once

#include "casdec/layout.hpp"

#include "../mainloop.cuh"
#include "../transpose/layout.hpp"
#include "./common.hpp"

namespace casdec::rle {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using BaseVectorLayout = BaseVectorLayout<OutputLayout>;
  using DictLayout = transpose::SwizzledLayout<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;
  static_assert(OutputLayout::kDTypeWidth > bit::log2(OutputLayout::kBatchSize),
                "Index type width insufficient for indexing values.");

  InputT index;
  DictLayout values;
  OutputT value;

  __device__ __forceinline__ Atom(const Params &params)
      : index(BaseVectorLayout(params.basePtr)(threadIdx.x)),
        values(params.valuesPtr, params.valuesOffset), value(values(index)) {}

  __device__ __forceinline__ OutputT operator()([[maybe_unused]] unsigned i,
                                                InputT delta) {
    if (delta) {
      ++index;
      value = values(index);
    }
    return value;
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

} // namespace casdec::rle
