#pragma once

#include "./layout.hpp"
#include "casdec/util/warp/exchange.cuh"

namespace casdec {

// Fragment of buffer to be stored in register file.
template <typename L>
struct Fragment {
  using Layout = L;

  typename Layout::DType data[Layout::kNumIterations];

  __device__ __forceinline__ const Layout::DType &operator[](unsigned i) const {
    return data[i];
  }
  __device__ __forceinline__ Layout::DType &operator[](unsigned i) {
    return data[i];
  }

  __device__ __forceinline__ void load(const typename Layout::DType *ptr) {
    auto input = Layout(ptr);
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      (*this)[i] = input(threadIdx.x, i);
    }
  }

  __device__ __forceinline__ void store(typename Layout::DType *ptr) const {
    auto output = Layout(ptr);
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      output(threadIdx.x, i) = (*this)[i];
    }
  }

  __device__ __forceinline__ typename Layout::DType sum() const {
    typename Layout::DType threadSum = 0;
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      threadSum += (*this)[i];
    }
    return threadSum;
  }

  template <unsigned Group>
  __device__ __forceinline__ void
  vectorizedStoreGroup(typename Layout::DType *ptr) const {
    static_assert(std::is_same_v<typename Layout::DType, unsigned>,
                  "Only 32-bit element is supported for now.");
    constexpr unsigned kVectorSize = 4;
    constexpr unsigned kGroups = 8;
    static_assert(kVectorSize * kGroups == Layout::kNumIterations);
#pragma unroll
    for (unsigned i = 0; i < kGroups; ++i) {
      uint4 v;
      unsigned idx = (i ^ Group) * kVectorSize;
      v.x = data[idx + 0];
      v.y = data[idx + 1];
      v.z = data[idx + 2];
      v.w = data[idx + 3];
      *reinterpret_cast<uint4 *>(&ptr[Layout::logicalIndex(threadIdx.x, idx)]) =
          v;
    }
  }

  __device__ __forceinline__ void
  transposeAndStoreVector(typename Layout::DType *ptr) {
    constexpr unsigned kGroups = 8;
#define CASE_GROUP(i)                                                          \
  case i:                                                                      \
    vectorizedStoreGroup<i>(ptr);                                              \
    break;
    switch (threadIdx.x % kGroups) {
      CASE_GROUP(0)
      CASE_GROUP(1)
      CASE_GROUP(2)
      CASE_GROUP(3)
      CASE_GROUP(4)
      CASE_GROUP(5)
      CASE_GROUP(6)
      CASE_GROUP(7)
    }
#undef CASE_GROUP
  }

  __device__ __forceinline__ void
  transposeAndStoreShuffleVector(typename Layout::DType *ptr) {
    constexpr unsigned kVectorSize = 4;
    warp::transposeExchangeShuffle<Layout::DType, Layout::kNumIterations,
                                   kVectorSize>(data, data);

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations / kVectorSize; ++i) {
      unsigned low = kVectorSize * (threadIdx.x / kVectorSize);
      unsigned highLow = i / (Layout::kLogicalTileStridedSize / kVectorSize);
      highLow = BitReverser<bit::log2(Layout::kNumSubTiles)>::reverse(highLow);
      unsigned highHigh =
          threadIdx.x % kVectorSize +
          kVectorSize * (i % (Layout::kLogicalTileStridedSize / kVectorSize));
      unsigned high = highLow + Layout::kNumSubTiles * highHigh;
      auto *addr =
          reinterpret_cast<uint4 *>(ptr + low + Layout::kNumIterations * high);
      *addr = *(reinterpret_cast<const uint4 *>(data) + i);
    }
  }

  __device__ __forceinline__ void
  transposeAndStore(typename Layout::DType *ptr) {
    transposeAndStoreVector(ptr);
  }

  __device__ __forceinline__ void
  transposeAndStoreSwizzled(typename Layout::DType *ptr) {
    static_assert(std::is_same_v<typename Layout::DType, unsigned>,
                  "Only 32-bit element is supported for now.");
    static_assert(Layout::kNumIterations == 32,
                  "Swizzled transpose only supports 32 iterations.");

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      auto [lo, hi] = Layout::logicalIndexLoHi(threadIdx.x, i);
      ptr[(lo ^ hi) + Layout::kNumIterations * hi] = data[i];
    }
  }
};

} // namespace casdec
