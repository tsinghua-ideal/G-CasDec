#pragma once

#include <cuda/std/bitset>

namespace casdec::runtime {

template <unsigned BlockDim, unsigned ItemsPerThread, typename T>
__device__ __forceinline__ void tiledLoadDirect(const T *__restrict__ src,
                                                T (&dst)[ItemsPerThread]) {
#pragma unroll
  for (unsigned i = 0; i < ItemsPerThread; ++i) {
    const unsigned index = i * BlockDim + threadIdx.x;
    dst[i] = src[index];
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread, typename T>
__device__ __forceinline__ void
tiledLoadGuarded(const T *__restrict__ src, T (&dst)[ItemsPerThread],
                 unsigned numTileItems, T defaultValue) {
#pragma unroll
  for (unsigned i = 0; i < ItemsPerThread; ++i) {
    const unsigned index = i * BlockDim + threadIdx.x;
    dst[i] = index < numTileItems ? src[index] : defaultValue;
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread, typename T>
__device__ __forceinline__ void
tiledLoad(const T *__restrict__ src, T (&dst)[ItemsPerThread],
          unsigned numTileItems, T defaultValue) {
  if (numTileItems == BlockDim * ItemsPerThread) {
    tiledLoadDirect<BlockDim, ItemsPerThread>(src, dst);
  } else {
    tiledLoadGuarded<BlockDim, ItemsPerThread>(src, dst, numTileItems,
                                               defaultValue);
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread, typename T, typename F>
[[nodiscard]] __device__ __forceinline__ cuda::std::bitset<ItemsPerThread>
tiledPredDirect(const T (&items)[ItemsPerThread], F &&pred) {
  cuda::std::bitset<ItemsPerThread> result;
#pragma unroll
  for (unsigned i = 0; i < ItemsPerThread; ++i) {
    result[i] = pred(items[i]);
  }
  return result;
}

template <unsigned BlockDim, unsigned ItemsPerThread>
[[nodiscard]] __device__ __forceinline__ cuda::std::bitset<ItemsPerThread>
tiledGuard(unsigned numTileItems) {
  cuda::std::bitset<ItemsPerThread> result;
#pragma unroll
  for (unsigned i = 0; i < ItemsPerThread; ++i) {
    const unsigned index = i * BlockDim + threadIdx.x;
    result[i] = index < numTileItems;
  }
  return result;
}

} // namespace casdec::runtime
