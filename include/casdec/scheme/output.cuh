#pragma once

#include <cub/warp/warp_reduce.cuh>
#include <cuda/annotated_ptr>
#include <cuda/std/concepts>

#include "casdec/fragment.cuh"

namespace casdec {

template <typename F, typename Layout>
concept OutputFunctor =
    cuda::std::invocable<F, unsigned, typename Layout::DType>;

struct NopOutputFunctor {
  template <typename Layout>
  __device__ __forceinline__ void operator()(unsigned,
                                             typename Layout::DType) const {
    // Do nothing.
  }
};

// This is for testing and debugging. For performance, use
// GlobalMemoryOutputFunctor.
template <typename Layout>
struct GenericMemoryOutputFunctor {
  Layout output;
  __device__ __forceinline__
  GenericMemoryOutputFunctor(typename Layout::DType *ptr)
      : output(ptr) {}
  __device__ __forceinline__ void operator()(unsigned i,
                                             typename Layout::DType value) {
    output(threadIdx.x, i) = value;
  }
};

template <typename Layout>
struct GlobalMemoryOutputFunctor {
  Fragment<Layout> fragment;
  typename Layout::DType *output;
  __device__ __forceinline__ GlobalMemoryOutputFunctor(std::byte *ptr)
      : output(cuda::associate_access_property(
            reinterpret_cast<typename Layout::DType *>(ptr),
            cuda::access_property::streaming{})) {}
  __device__ __forceinline__ void operator()(unsigned i,
                                             typename Layout::DType value) {
    fragment[i] = value;
  }
  __device__ __forceinline__ void increment() {
    fragment.store(output);
    output += Layout::kBatchSize;
  }
};

template <typename Layout, typename SumT = unsigned long long>
struct AggregateOutputFunctor {
  Fragment<Layout> fragment;
  SumT threadSum;
  __device__ __forceinline__ AggregateOutputFunctor() : threadSum(0) {}
  __device__ __forceinline__ void operator()(unsigned i,
                                             typename Layout::DType value) {
    fragment[i] = value;
  }
  __device__ __forceinline__ void increment() {
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      threadSum += fragment[i];
    }
  }
  __device__ __forceinline__ SumT reduce() {
    using WarpReduce = cub::WarpReduce<SumT>;
    __shared__ typename WarpReduce::TempStorage tempStorage;
    auto sum = WarpReduce(tempStorage).Sum(threadSum);
    __syncwarp();
    return sum;
  }
};

template <typename Layout>
struct FragmentOutputFunctor {
  Fragment<Layout> fragment;
  __device__ __forceinline__ FragmentOutputFunctor() {}
  __device__ __forceinline__ void operator()(unsigned i,
                                             typename Layout::DType value) {
    fragment[i] = value;
  }
};

} // namespace casdec
