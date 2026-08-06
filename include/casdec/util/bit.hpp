#pragma once

#include <bit>

#include "./common.hpp"

namespace casdec {

namespace detail {

template <unsigned T>
struct UIntImpl {};
template <>
struct UIntImpl<8u> {
  using Type = uint8_t;
};
template <>
struct UIntImpl<16u> {
  using Type = uint16_t;
};
template <>
struct UIntImpl<32u> {
  using Type = uint32_t;
};
template <>
struct UIntImpl<64u> {
  using Type = uint64_t;
};

} // namespace detail

template <unsigned T>
using UInt = typename detail::UIntImpl<T>::Type;
template <typename T>
consteval unsigned bitWidth() {
  return sizeof(T) * 8u;
}

static_assert(std::is_same_v<UInt<32>, uint32_t>);

namespace bit {

consteval bool isPowerOfTwo(unsigned x) { return x && !(x & (x - 1u)); }

consteval unsigned nextPowerOfTwo(unsigned x) { return std::bit_ceil(x); }

consteval unsigned log2(unsigned x) { return std::countr_zero(x); }

consteval unsigned exp2(unsigned x) { return 1u << x; }

namespace detail {

template <unsigned L, typename Derived>
struct ReverseBase {
  using TableType = std::array<unsigned, exp2(L)>;
};

} // namespace detail

// Reverse the bits of a number.
// For example, 0b1010 -> 0b0101.
// This yields the unified transposed layout as in FastLanes.
// E.g., for L = 3: 0, 4, 2, 6, 1, 5, 3, 7.
template <
    // Bit width.
    unsigned L>
struct Reverse : detail::ReverseBase<L, Reverse<L>> {
  using Base = detail::ReverseBase<L, Reverse<L>>;
  static constexpr typename Base::TableType kTable =
      ([]<size_t... Is>(std::index_sequence<Is...>) {
        return typename Base::TableType{
            (Reverse<L - 1>::kTable[Is] << 1u)...,
            ((Reverse<L - 1>::kTable[Is] << 1u) | 1u)...,
        };
      })(std::make_index_sequence<exp2(L - 1)>{});
};

template <>
struct Reverse<1> : detail::ReverseBase<1, Reverse<1>> {
  using Base = detail::ReverseBase<1, Reverse<1>>;
  static constexpr TableType kTable = {0, 1};
};

} // namespace bit

CASDEC_CONSTEXPR_STORAGE static constexpr decltype(auto) kReverseTable1 =
    bit::Reverse<1>::kTable;
CASDEC_CONSTEXPR_STORAGE static constexpr decltype(auto) kReverseTable2 =
    bit::Reverse<2>::kTable;
CASDEC_CONSTEXPR_STORAGE static constexpr decltype(auto) kReverseTable3 =
    bit::Reverse<3>::kTable;
template <unsigned L>
CASDEC_INLINE constexpr const typename bit::Reverse<L>::TableType &
getBitReverseTable() {
  if constexpr (L == 1) {
    return kReverseTable1;
  } else if constexpr (L == 2) {
    return kReverseTable2;
  } else if constexpr (L == 3) {
    return kReverseTable3;
  } else {
    static_assert(L == 0, "Unsupported bit reverse");
  }
}

template <unsigned L>
struct BitReverser {};

template <>
struct BitReverser<1> {
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
  reverse(unsigned x) {
    return x & 0b1u;
  }
};

template <>
struct BitReverser<2> {
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
  reverse(unsigned x) {
    x = x & 0b11u;
    return ((x & 0b1u) << 1u) | ((x & 0b10u) >> 1u);
  }
};

template <>
struct BitReverser<3> {
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
  reverse(unsigned x) {
    x = x & 0b111u;
    return ((x & 0b1u) << 2u) | (x & 0b10u) | ((x & 0b100u) >> 2u);
  }
};

} // namespace casdec
