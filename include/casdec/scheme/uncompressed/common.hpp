#pragma once

#include "casdec/layout.hpp"
#include "casdec/scheme/scheme.hpp"

namespace casdec::uncompressed {

inline constexpr SchemeKind kSchemeKind = SchemeKind::Input;

template <typename Layout>
struct Parameters {
  const typename Layout::DType *CASDEC_RESTRICT inputPtr;

  static constexpr unsigned kStrideBytes = Layout::kSize;
  static constexpr unsigned kStride = Layout::kBatchSize;
  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters batch(unsigned batchId) const {
    return {inputPtr + kStride * batchId};
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE const std::byte *data() const {
    return reinterpret_cast<const std::byte *>(inputPtr);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE void setData(const std::byte *data) {
    inputPtr = reinterpret_cast<decltype(inputPtr)>(data);
  }
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned stride() {
    return kStrideBytes;
  }
};

} // namespace casdec::uncompressed
