#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#include "./common.hpp"

namespace casdec::uncompressed {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  OutputLayout input;
  __device__ __forceinline__ Atom(const Params &params)
      : input(params.inputPtr) {}

  __device__ __forceinline__ OutputT operator()(unsigned i) {
    return input(threadIdx.x, i);
  }
};

template <typename Layout = TransposedLayout<>>
__device__ __forceinline__ void
decompress(const typename Layout::DType *__restrict__ inputPtr,
           typename Layout::DType *__restrict__ outputPtr) {
  constexpr auto kSize = Layout::kSize;
  auto group = cooperative_groups::this_thread_block();
  cooperative_groups::memcpy_async(group, reinterpret_cast<uint4 *>(outputPtr),
                                   reinterpret_cast<const uint4 *>(inputPtr),
                                   kSize);
  cooperative_groups::wait(group);
}

} // namespace casdec::uncompressed
