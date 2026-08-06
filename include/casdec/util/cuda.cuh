#pragma once

#include <cooperative_groups/memcpy_async.h>
#include <cuda/barrier>

namespace casdec {

__device__ __forceinline__ bool thread0() { return threadIdx.x == 0; }

// See
// https://github.com/NVIDIA/cccl/tree/main/cub/cub/device/dispatch/dispatch_transform.cuh
// This instruction prefetches 128B cache line into L2 cache.
// Out-of-bounds access is allegedly safe. I have no idea.
__device__ __forceinline__ void prefetch(const std::byte *addr) {
  asm volatile("prefetch.global.L2 [%0];"
               :
               : "l"(__cvta_generic_to_global(addr))
               : "memory");
}
template <unsigned BlockDim>
__device__ __forceinline__ void prefetchTile(const std::byte *addr,
                                             unsigned size) {
  // Cache line size is 128 bytes.
  constexpr unsigned stride = 128u;
  // Prefetch does not stall
#pragma unroll 1
  for (unsigned offset = threadIdx.x * stride; offset < size;
       offset += BlockDim * stride) {
    prefetch(addr + offset);
  }
}

template <typename T>
__device__ __forceinline__ T warpUniform(T val) {
  if constexpr (sizeof(T) == 4) {
    return std::bit_cast<T>(
        __shfl_sync(0xffffffff, std::bit_cast<uint32_t>(val), 0));
  } else if constexpr (sizeof(T) == 8) {
    return std::bit_cast<T>(
        __shfl_sync(0xffffffff, std::bit_cast<uint64_t>(val), 0));
  } else {
    static_assert(std::is_same_v<T, void>, "Unsupported type");
    return T{};
  }
}

__device__ __forceinline__ unsigned getLaneId() {
  unsigned int ret;
  asm("mov.u32 %0, %%laneid;" : "=r"(ret));
  return ret;
}

__device__ __forceinline__ uint32_t castSmemPtrToUint(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

template <typename T>
__device__ __forceinline__ void copyAsync(T *__restrict__ dst,
                                          const T *__restrict__ src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" //
               ::                                            //
               "r"(castSmemPtrToUint(dst)),                  //
               "l"(src),                                     //
               "n"(sizeof(T)));
}

__device__ __forceinline__ void copyAsyncWaitAll() {
  asm volatile("cp.async.wait_all;\n" ::);
}

template <size_t alignment>
__device__ __forceinline__ void alignedIntrinsicCopy(void *dst, const void *src,
                                                     unsigned n) {
  auto group = cooperative_groups::this_thread_block();
  cooperative_groups::memcpy_async(group, dst, src,
                                   cuda::aligned_size_t<alignment>(n));
  cooperative_groups::wait(group);
}

template <size_t alignment, typename T>
__device__ __forceinline__ void
copyAsyncBulk(T *__restrict__ dst, const T *__restrict__ src, unsigned n) {
  auto group = cooperative_groups::this_thread_block();
  cooperative_groups::memcpy_async(group, dst, src,
                                   cuda::aligned_size_t<alignment>(n));
}

__device__ __forceinline__ void copyAsyncBulkWaitAll() {
  auto group = cooperative_groups::this_thread_block();
  cooperative_groups::wait(group);
}

} // namespace casdec
