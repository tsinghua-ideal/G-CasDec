#pragma once

#include "casdec/layout.hpp"

namespace casdec::dict {

template <
    // Value bit width.
    unsigned T>
struct ValuesLayout {
  using DType = UInt<T>;

  DType *data;
  CASDEC_HOST_DEVICE
  CASDEC_INLINE explicit ValuesLayout(const DType *data)
      : data(const_cast<DType *>(data)) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE operator DType *() const { return data; }
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator()(unsigned index) const {
    return data[index];
  }
};

} // namespace casdec::dict
