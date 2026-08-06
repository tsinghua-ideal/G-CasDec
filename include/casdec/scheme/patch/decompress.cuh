#pragma once

#include "casdec/layout.hpp"

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::patch {

template <typename L>
struct Atom {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using OutputT = typename OutputLayout::DType;
  using InputT = OutputT;

  __device__ __forceinline__ Atom(const Params &) {}

  __device__ __forceinline__ OutputT operator()(unsigned, InputT) {
    CASDEC_UNREACHABLE("Patch cannot be used as an Atom");
  }
};

// To maximize performance, we perform in-shared-memory decompression.
template <typename Layout>
__device__ __forceinline__ void
decompress(const Parameters<Layout> &params,
           typename Layout::DType *__restrict__ inoutPtr) {
  auto *spansPtr = params.spansPtr;
  auto *positionsPtr = params.positionsPtr;
  auto *exceptionsPtr = params.exceptionsPtr;
  auto layout = Layout(inoutPtr);
  auto span = spansPtr[threadIdx.x];
  unsigned count = span.count;
  unsigned offset = span.offset;

  PositionType nextPosition = Layout::kNumIterations;
  typename Layout::DType nextException = {};

#ifdef CASDEC_PATCH_READ_NEXT
#error "CASDEC_PATCH_READ_NEXT is already defined."
#endif

  unsigned index = 0;
#define CASDEC_PATCH_READ_NEXT                                                 \
  if (index < count) {                                                         \
    nextPosition = positionsPtr[offset + index];                               \
    nextException = exceptionsPtr[offset + index];                             \
  } else {                                                                     \
    nextPosition = Layout::kNumIterations;                                     \
    nextException = {};                                                        \
  }

  CASDEC_PATCH_READ_NEXT
  while (index < count) {
    auto position = nextPosition;
    auto exception = nextException;
    ++index;
    CASDEC_PATCH_READ_NEXT
    layout(threadIdx.x, position) = exception;
  }
#undef CASDEC_PATCH_READ_NEXT

  __syncwarp();
}

} // namespace casdec::patch
