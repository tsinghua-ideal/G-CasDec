#pragma once

#include <cub/warp/warp_scan.cuh>

template <size_t N>
struct Selection {
  using WordType = unsigned;
  static constexpr size_t kBitsPerWord = sizeof(WordType) * 8;
  static_assert(N == kBitsPerWord, "Only support N == kBitsPerWord");

  WordType bits = 0;
  static __device__ __forceinline__ Selection createAll() {
    return {~WordType(0)};
  }
  static __device__ __forceinline__ Selection createNone() {
    return {WordType(0)};
  }
  static __device__ __forceinline__ Selection createSingle(size_t index) {
    Selection sel;
    sel.set(index);
    return sel;
  }
  __device__ __forceinline__ bool operator[](size_t index) const {
    return (bits >> index) & 1;
  }
  __device__ __forceinline__ void set(size_t index) {
    bits |= (WordType(1) << index);
  }
  __device__ __forceinline__ void reset(size_t index) {
    bits &= ~(WordType(1) << index);
  }
  __device__ __forceinline__ void set(size_t index, bool value) {
    if (value) {
      set(index);
    } else {
      reset(index);
    }
  }
  __device__ __forceinline__ size_t count() const { return __popc(bits); }
  __device__ __forceinline__ Selection &operator&=(const Selection &other) {
    bits &= other.bits;
    return *this;
  }
  __device__ __forceinline__ Selection operator&(const Selection &other) const {
    Selection result = *this;
    result &= other;
    return result;
  }
};

template <size_t N>
__device__ __forceinline__ unsigned
getLaneSelectedOffset(const Selection<N> &selected) {
  // Pop count
  unsigned offset = selected.count();
  // Prefix sum to get starting offset for this lane in the warp.
  using WarpScan = cub::WarpScan<unsigned>;
  __shared__ typename WarpScan::TempStorage tempStorage;
  WarpScan(tempStorage).ExclusiveSum(offset, offset);
  __syncwarp();
  return offset;
}
