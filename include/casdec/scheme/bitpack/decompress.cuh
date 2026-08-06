#pragma once

#include "../mainloop.cuh"
#include "./common.hpp"

namespace casdec::bitpack {

template <typename L, unsigned W, bool Signed>
struct AtomBase {
  using OutputLayout = L;

  using Params = Parameters<OutputLayout>;

  using InputLayout = Layout<W, OutputLayout>;

  static constexpr unsigned kWordWidth = InputLayout::kWordWidth;
  using OutputT = typename OutputLayout::DType;

  static_assert(W <= kWordWidth, "Unsupported bit width");

  static constexpr OutputT makeMask() {
    if constexpr (W == kWordWidth) {
      return ~static_cast<OutputT>(0u);
    } else {
      return (static_cast<OutputT>(1u) << W) - static_cast<OutputT>(1u);
    }
  }
  static constexpr OutputT kMask = makeMask();
};

template <typename L, unsigned W, bool Signed>
struct Atom : AtomBase<L, W, Signed> {
  using B = AtomBase<L, W, Signed>;

  typename B::InputLayout input;
  WordType cur = 0u;

  __device__ __forceinline__ Atom(const WordType *inputPtr) : input(inputPtr) {}

  __device__ __forceinline__ typename B::OutputT operator()(unsigned i) {
    // Position in stream: [W * i, W * (i + 1))
    // [1, 32]. For wordOffset + W > 32, we need to load the next word.
    const unsigned wordOffset =
        (W * i + B::kWordWidth - 1u) % B::kWordWidth + 1u;

    // If we have not crossed word boundary, reuse the previous value.
    // 0u >> 32u yields 0xFFFFFFFF. Do not overflow.
    typename B::OutputT value =
        wordOffset >= B::kWordWidth ? 0u : cur >> wordOffset;
    value &= B::kMask;
    if (wordOffset + W > B::kWordWidth) {
      // We have stepped into a new word. Need to load a new value.
      const unsigned nextWordIndex =
          (W * i + B::kWordWidth - 1u) / B::kWordWidth;
      WordType nxt = input(threadIdx.x, nextWordIndex);
      // Combine the two source words.
      value |= nxt << (B::kWordWidth - wordOffset);
      value &= B::kMask;
      // Update the current word.
      cur = nxt;
    }

    // Store the value.
    return Signed ? zigzagDecode(value) : value;
  }
};

template <typename L, bool Signed>
struct Atom<L, 0u, Signed> : AtomBase<L, 0u, Signed> {
  using B = AtomBase<L, 0u, Signed>;

  __device__ __forceinline__ Atom(const WordType *) {
    assert(!Signed && "Width-0 bitpacking is canonicalized as unsigned.");
  }

  __device__ __forceinline__ typename B::OutputT operator()(unsigned) {
    return {};
  }
};

template <typename L, unsigned W, bool Signed>
struct AtomEager : AtomBase<L, W, Signed> {
  using B = AtomBase<L, W, Signed>;
  WordType words[B::InputLayout::kWords];

  __device__ __forceinline__ AtomEager(const WordType *inputPtr) {
    auto input = typename B::InputLayout(inputPtr);
#pragma unroll
    for (unsigned i = 0; i < B::InputLayout::kWords; ++i) {
      words[i] = input(threadIdx.x, i);
    }
  }

  __device__ __forceinline__ typename B::OutputT operator()(unsigned i) {
    // Position in stream: [W * i, W * (i + 1))
    // [0, 31]. For wordOffset + W >= 32, we need to use the next word.
    const unsigned wordIndex = W * i / B::kWordWidth;
    const unsigned wordOffset = W * i % B::kWordWidth;

    // If we have not crossed word boundary, reuse the previous value.
    typename B::OutputT value = words[wordIndex] >> wordOffset;
    value &= B::kMask;
    if (wordOffset + W >= B::kWordWidth) {
      // We have stepped into a new word. Need to use the next word.
      // Combine the two source words.
      value |= words[wordIndex + 1] << (B::kWordWidth - wordOffset);
      value &= B::kMask;
    }

    // Store the value.
    return Signed ? zigzagDecode(value) : value;
  }
};

// Use the eager implementation only if the overhead is small.
template <typename L, bool Signed>
struct Atom<L, 1u, Signed> : AtomEager<L, 1u, Signed> {
  using AtomEager<L, 1u, Signed>::AtomEager;
};
template <typename L, bool Signed>
struct Atom<L, 2u, Signed> : AtomEager<L, 2u, Signed> {
  using AtomEager<L, 2u, Signed>::AtomEager;
};

template <typename OutputLayout, unsigned W, bool Signed>
__device__ __forceinline__ void
decompress(const WordType *inputPtr,
           typename OutputLayout::DType *__restrict__ outputPtr) {
  mainloop::decompress(Atom<OutputLayout, W, Signed>(inputPtr), outputPtr);
};

template <typename OutputLayout, unsigned W, bool Signed>
__device__ __forceinline__ void
decompressSingle(const WordType *inputPtr,
                 typename OutputLayout::DType *__restrict__ outputPtr) {
  auto output = GenericMemoryOutputFunctor<OutputLayout>(outputPtr);
  mainloop::decompress(Atom<OutputLayout, W, Signed>(inputPtr), output);
}

} // namespace casdec::bitpack
