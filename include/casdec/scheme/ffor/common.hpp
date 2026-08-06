#pragma once

#include "casdec/layout.hpp"
#include "casdec/scheme/scheme.hpp"

namespace casdec::ffor {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;

template <typename Layout>
struct Parameters {
  const typename Layout::DType *basePtr;

  CASDEC_HOST_DEVICE CASDEC_INLINE Parameters batch(unsigned batchId) const {
    return {basePtr + batchId};
  }
};

} // namespace casdec::ffor
