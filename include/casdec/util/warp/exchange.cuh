#pragma once

#include "../cuda.cuh"

namespace casdec::warp {

namespace detail {

template <typename T, unsigned Size, unsigned Index = 0>
struct CompileTimeArray : CompileTimeArray<T, Size, Index + 1> {
  T value;
  __device__ CompileTimeArray(const T (&inputItems)[Size],
                              T (&outputItems)[Size])
      : CompileTimeArray<T, Size, Index + 1>(inputItems, outputItems),
        value(inputItems[Index]) {}
  __device__ ~CompileTimeArray() noexcept { this->outputItems[Index] = value; }

  template <unsigned NumEntries>
  __device__ void exchangeForEach(bool isUpperLane) {
    const T sendValue =
        isUpperLane ? CompileTimeArray<T, Size, Index>::value
                    : CompileTimeArray<T, Size, Index + NumEntries>::value;
    const T recvValue = __shfl_xor_sync(0xFFFFFFFF, sendValue, NumEntries);
    (isUpperLane ? CompileTimeArray<T, Size, Index>::value
                 : CompileTimeArray<T, Size, Index + NumEntries>::value) =
        recvValue;

    constexpr unsigned nextIndex =
        Index + 1 + ((Index + 1) % NumEntries == 0) * NumEntries;

    CompileTimeArray<T, Size, nextIndex>::template exchangeForEach<NumEntries>(
        isUpperLane);
  }

  template <unsigned BlockSize, unsigned NumEntries>
  __device__ void recursion(const unsigned laneId) {
    if constexpr (NumEntries < BlockSize) {
      return;
    } else {
      const bool isUpperLane = laneId & NumEntries;
      exchangeForEach<NumEntries>(isUpperLane);
      recursion<BlockSize, NumEntries / 2>(laneId);
    }
  }
};

template <typename T, unsigned Size>
struct CompileTimeArray<T, Size, Size> {
  T (&outputItems)[Size];
  __device__ CompileTimeArray(const T (&)[Size], T (&outputItems)[Size])
      : outputItems(outputItems) {}

  template <unsigned NumEntries>
  __device__ void exchangeForEach([[maybe_unused]] bool isUpperLane) {}
};

} // namespace detail

template <typename T, unsigned FullSize, unsigned BlockSize = 1>
__device__ void transposeExchangeShuffle(const T (&input)[FullSize],
                                         T (&output)[FullSize]) {
  detail::CompileTimeArray<T, FullSize> array{input, output};
  const unsigned laneId = getLaneId();
  array.template recursion<BlockSize, FullSize / 2>(laneId);
}

} // namespace casdec::warp
