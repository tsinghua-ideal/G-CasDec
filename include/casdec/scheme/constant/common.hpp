#pragma once

#include "casdec/scheme/scheme.hpp"
#include "casdec/util/common.hpp"

namespace casdec::constant {

inline constexpr SchemeKind kSchemeKind = SchemeKind::Input;

using ConstantValueType = uint32_t;

template <typename Layout>
struct Parameters {
  ConstantValueType value;
};

} // namespace casdec::constant
