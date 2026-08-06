#include "casdec/util/bit.hpp"

#include <gtest/gtest.h>

TEST(test_util_bit, bit_reverse) {
  constexpr auto reverseTable = casdec::bit::Reverse<3>::kTable;
  static_assert(reverseTable[0] == 0);
  static_assert(reverseTable[1] == 4);
  static_assert(reverseTable[2] == 2);
  static_assert(reverseTable[3] == 6);
  static_assert(reverseTable[4] == 1);
  static_assert(reverseTable[5] == 5);
  static_assert(reverseTable[6] == 3);
  static_assert(reverseTable[7] == 7);

  using Reverser = casdec::BitReverser<3>;
  for (unsigned i = 0; i < 8; ++i) {
    EXPECT_EQ(reverseTable[i], Reverser::reverse(i));
  }
}

TEST(test_util_bit, delinearize) {
  constexpr auto delinearized = casdec::delinearize<3, 4, 5>(43);
  constexpr auto expected = decltype(delinearized){1, 2, 3};
  static_assert(delinearized == expected);
}

TEST(test_util_bit, linearize) {
  constexpr auto linearized = casdec::linearize<3, 4, 5>({1, 2, 3});
  constexpr auto expected = 43u;
  static_assert(linearized == expected);
}
