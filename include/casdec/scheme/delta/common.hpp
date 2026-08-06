#pragma once

#include "casdec/layout.hpp"
#include "casdec/scheme/scheme.hpp"

namespace casdec::delta {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;

template <typename Layout>
struct Parameters {
  const typename Layout::DType *basePtr;

  static constexpr unsigned kStrideBytes = BaseVectorLayout<>::kSize;
  static constexpr unsigned kStride = kStrideBytes / Layout::kDTypeSize;
  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters batch(unsigned batchId) const {
    return {basePtr + kStride * batchId};
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE const std::byte *data() const {
    return reinterpret_cast<const std::byte *>(basePtr);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE void setData(const std::byte *data) {
    basePtr = reinterpret_cast<decltype(basePtr)>(data);
  }
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned stride() {
    return kStrideBytes;
  }
};

} // namespace casdec::delta
