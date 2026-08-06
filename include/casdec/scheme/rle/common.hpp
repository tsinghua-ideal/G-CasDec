#pragma once

#include "casdec/layout.hpp"
#include "casdec/scheme/scheme.hpp"

namespace casdec::rle {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateEmbedding;

template <typename Layout>
struct Parameters {
  const typename Layout::DType *basePtr;
  const typename Layout::DType *valuesPtr;
  unsigned valuesOffset;

  static constexpr unsigned kStrideBytes = BaseVectorLayout<>::kSize;
  static constexpr unsigned kStride = kStrideBytes / Layout::kDTypeSize;
  CASDEC_HOST_DEVICE CASDEC_INLINE
  Parameters(const typename Layout::DType *basePtr, unsigned batchId,
             const typename Layout::DType *valuesPtr, unsigned valuesOffset)
      : basePtr(basePtr + kStride * batchId), valuesPtr(valuesPtr),
        valuesOffset(valuesOffset) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE const std::byte *data() const {
    return reinterpret_cast<const std::byte *>(basePtr);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE void setData(const std::byte *data) {
    basePtr = reinterpret_cast<decltype(basePtr)>(data);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned stride() const {
    return kStrideBytes;
  }
};

} // namespace casdec::rle
