#pragma once

#include "casdec/scheme/scheme.hpp"

#include "./layout.hpp"

namespace casdec::bitpack {

inline constexpr SchemeKind kSchemeKind = SchemeKind::Input;

template <typename UncompressedLayout>
struct Parameters {
  using CompressedLayout = Layout<0, UncompressedLayout>;

  unsigned maxPackedWidth;
  unsigned packedWidth;
  bool isSigned;
  const WordType *inputPtr;

  // The simple constructor, for constant bitwidth.
  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters(unsigned constPackedWidth,
                                              bool isSigned,
                                              const WordType *inputPtr,
                                              unsigned batchId)
      : maxPackedWidth(constPackedWidth), packedWidth(constPackedWidth),
        isSigned(isSigned), inputPtr(CompressedLayout(inputPtr).atLineOffset(
                                constPackedWidth * batchId)) {}

  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters(unsigned maxPackedWidth,
                                              const BatchConfig *batchConfigPtr,
                                              BatchConfig prefetched,
                                              const WordType *inputPtr,
                                              unsigned batchId)
      : maxPackedWidth(maxPackedWidth) {
    if (prefetched.batchId != batchId) {
      // Slow path: need to look up from batchConfigPtr, which involves global
      // memory load.
      prefetched = batchConfigPtr[batchId];
    }
    this->packedWidth = prefetched.config.packedWidth;
    this->isSigned = prefetched.config.isSigned;
    this->inputPtr =
        CompressedLayout(inputPtr).atLineOffset(prefetched.lineOffset);
  }

  template <bool AtMostOneBit = false, typename F>
  CASDEC_HOST_DEVICE CASDEC_INLINE decltype(auto) dispatch(F &&f) const {
    if constexpr (AtMostOneBit) {
      assert(maxPackedWidth <= 1 &&
             "This fusion should only be used for <=1-bit bitpacking.");
      assert(packedWidth <= 1 &&
             "This fusion should only dispatch 0- or 1-bit bitpacking.");
      assert(!isSigned &&
             "RLE/Frequency bitpacking fast path assumes unsigned bits.");
      if (packedWidth == 1) {
        return std::invoke(std::forward<F>(f), Dispatcher<1, false>{});
      }
      return std::invoke(std::forward<F>(f), Dispatcher<0, false>{});
    } else {
      return bitpack::dispatch(std::forward<F>(f), packedWidth, isSigned);
    }
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE const std::byte *data() const {
    return reinterpret_cast<const std::byte *>(inputPtr);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE void setData(const std::byte *data) {
    inputPtr = reinterpret_cast<const WordType *>(data);
  }
  // For prefetching. Do not use this directly.
  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned stride() const {
    return CompressedLayout::size(maxPackedWidth);
  }
};

} // namespace casdec::bitpack
