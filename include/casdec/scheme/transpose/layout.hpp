#pragma once

#include "casdec/layout.hpp"

namespace casdec::transpose {

namespace impl {

template <typename L>
consteval auto getUntransposeTable() {
  std::array<uint16_t, L::kBatchSize> table{};
  for (unsigned index = 0; index < L::kBatchSize; ++index) {
    table[index] = L::logicalToPhysical(index);
  }
  return table;
}

} // namespace impl

CASDEC_CONSTEXPR_STORAGE static constexpr decltype(auto) kUntransposeTable32 =
    impl::getUntransposeTable<TransposedLayout<32>>();

// This layout is a view: user of this layout passes in an index into the
// untransposed data, and it accesses the transposed data.
template <typename Derived, typename L>
struct UntransposedLayoutBase {
  using DType = L::DType;

  DType *data;
  // The initial offset.
  unsigned offset;

  CASDEC_HOST_DEVICE
  CASDEC_INLINE explicit UntransposedLayoutBase(const DType *data,
                                                unsigned offset)
      : data(const_cast<DType *>(data)), offset(offset) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned getPhysical(unsigned index) const {
    return Derived::logicalToPhysical(index + offset);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator()(unsigned index) const {
    return data[getPhysical(index)];
  }
};

template <typename L>
struct UntransposedLayout;

template <>
struct UntransposedLayout<TransposedLayout<32>>
    : UntransposedLayoutBase<UntransposedLayout<TransposedLayout<32>>,
                             TransposedLayout<32>> {
  using Base = UntransposedLayoutBase<UntransposedLayout<TransposedLayout<32>>,
                                      TransposedLayout<32>>;
  using Base::Base;
  static CASDEC_HOST_DEVICE CASDEC_INLINE unsigned
  logicalToPhysical(unsigned index) {
    // return kUntransposeTable32[index];
    return TransposedLayout<32>::logicalToPhysical(index);
  }
};

// This layout is a view: user of this layout passes in a logical index, and we
// access the swizzled data.
template <typename L>
struct SwizzledLayout {
  using DType = L::DType;

  DType *data;
  // The initial offset.
  unsigned offset;

  CASDEC_HOST_DEVICE
  CASDEC_INLINE explicit SwizzledLayout(const DType *data, unsigned offset)
      : data(const_cast<DType *>(data)), offset(offset) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator()(unsigned index) const {
    index += offset;
    unsigned hi = index / L::kNumIterations;
    return data[index ^ hi];
  }
};

} // namespace casdec::transpose
