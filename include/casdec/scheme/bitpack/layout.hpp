#pragma once

#include <functional>

#include <cuda/annotated_ptr>

#include "casdec/layout.hpp"

#include "./utils.hpp"

namespace casdec::bitpack {

namespace detail {

template <
    // The target transposed layout.
    typename L>
struct LayoutBase {
  using UncompressedLayout = L;

  static constexpr unsigned kWordSize = sizeof(WordType);
  static constexpr unsigned kWordWidth = kWordSize * CHAR_BIT;

  static constexpr unsigned kSizePerCompressedBit = L::kBatchSize / CHAR_BIT;
  static constexpr unsigned kWordsPerCompressedBit =
      kSizePerCompressedBit / kWordSize;

  static CASDEC_INLINE constexpr unsigned size(unsigned w) {
    return w * kSizePerCompressedBit;
  }
  static CASDEC_INLINE constexpr unsigned words(unsigned w) {
    return w * kWordsPerCompressedBit;
  }

  static CASDEC_INLINE constexpr unsigned
  simplePhysicalOffset(unsigned lane, unsigned wordIndex) {
    return lane + L::kNumLanes * wordIndex;
  }

  cuda::annotated_ptr<WordType, cuda::access_property::streaming> data;
  CASDEC_HOST_DEVICE
  CASDEC_INLINE explicit LayoutBase(const WordType *data)
      : data(const_cast<WordType *>(data)) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE operator WordType *() const {
    return data.get();
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE WordType &
  operator()(unsigned lane, unsigned wordIndex) const {
    return data[simplePhysicalOffset(lane, wordIndex)];
  }
};

} // namespace detail

// Interleaved by L::kNumLanes.
template <
    // Packed bit width.
    unsigned W = 0,
    // The target transposed layout.
    typename L = TransposedLayout<>>
struct Layout : detail::LayoutBase<L> {
  using Base = detail::LayoutBase<L>;

  static constexpr unsigned kPackedWidth = W;
  static_assert(W > 0);

  static constexpr unsigned kSize = Base::size(W);
  static constexpr unsigned kWords = Base::words(W);

  using Base::Base;
};

template <typename L>
struct Layout<0, L> : detail::LayoutBase<L> {
  using Base = detail::LayoutBase<L>;

  using Base::Base;

  CASDEC_HOST_DEVICE CASDEC_INLINE Layout
  atLineOffset(unsigned lineOffset) const {
    return Layout(this->data.get() + Base::words(lineOffset));
  }
};

template <unsigned W, bool Signed>
struct Dispatcher {
  static constexpr unsigned kPackedWidth = W;
  static constexpr bool kSigned = Signed;
  template <
      // The target transposed layout.
      typename L>
  using CompressedLayout = Layout<W, L>;
};
template <typename F>
CASDEC_HOST_DEVICE CASDEC_INLINE decltype(auto)
dispatch(F &&f, unsigned packedWidth, bool isSigned) {
#ifdef CASDEC_BITPACK_BIT_WIDTH_CASE
#error CASDEC_BITPACK_BIT_WIDTH_CASE already defined
#endif

  if (!isSigned) {
#define CASDEC_BITPACK_BIT_WIDTH_CASE(W)                                       \
  case W:                                                                      \
    return std::invoke(std::forward<F>(f), Dispatcher<W, false>{});            \
    break;

    switch (packedWidth) {
      CASDEC_BITPACK_BIT_WIDTH_RUNTIME_ALWAYS_UNSIGNED
      CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED
    default:
      CASDEC_UNREACHABLE("Invalid packed width");
    }

#undef CASDEC_BITPACK_BIT_WIDTH_CASE
  } else {
#define CASDEC_BITPACK_BIT_WIDTH_CASE(W)                                       \
  case W:                                                                      \
    return std::invoke(std::forward<F>(f), Dispatcher<W, true>{});             \
    break;

    switch (packedWidth) {
      // Exclude 0 here, because it is always unsigned. This saves a branch.
      CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED
    default:
      CASDEC_UNREACHABLE("Invalid packed width");
    }

#undef CASDEC_BITPACK_BIT_WIDTH_CASE
  }
}

} // namespace casdec::bitpack
