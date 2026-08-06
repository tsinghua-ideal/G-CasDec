#pragma once

#include "casdec/scheme/scheme.hpp"

namespace casdec::dict {

inline constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;

// This is somewhat arbitrary, and can be tuned later. The point is to avoid
// pathological cases where the dictionary gets too large.
inline constexpr unsigned kMaxNumEntries = 65536u;

template <typename Layout>
struct Parameters {
  const typename Layout::DType *valuesPtr;
};

} // namespace casdec::dict
