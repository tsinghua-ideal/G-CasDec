#pragma once

#include <random>
#include <ranges>

#include "casdec/scheme/bitpack/layout.hpp"

namespace casdec::datagen {

using CheckSumType = unsigned;

template <typename T>
inline CheckSumType iota(std::span<T> range) {
  CheckSumType sum = 0;
  for (size_t i = 0; i < range.size(); ++i) {
    sum += range[i] = i;
  }
  return sum;
}

template <typename T>
inline CheckSumType bitpack(std::span<T> range, unsigned packedWidth,
                            bool isSigned, std::mt19937_64 &rng) {
  CheckSumType sum = 0;
  int min = isSigned ? casdec::bitpack::zigzagMin(packedWidth) : 0;
  int max = isSigned ? casdec::bitpack::zigzagMax(packedWidth)
                     : packedWidth == 0 ? 0 : (1 << packedWidth) - 1;
  std::uniform_int_distribution<int> dist(min, max);
  for (size_t i = 0; i < range.size(); ++i) {
    sum += range[i] = dist(rng);
  }
  return sum;
}

template <std::integral T>
inline CheckSumType delta(std::span<T> range, unsigned packedWidth,
                          std::mt19937_64 &rng) {
  CheckSumType sum = 0;
  int min = casdec::bitpack::zigzagMin(packedWidth);
  int max = casdec::bitpack::zigzagMax(packedWidth);
  std::uniform_int_distribution<T> dist(min, max);
  int prev = std::numeric_limits<T>::max() / 2;
  for (size_t i = 0; i < range.size(); ++i) {
    sum += range[i] = prev = prev + dist(rng);
  }
  return sum;
}

template <typename T>
inline CheckSumType rle(std::span<T> range, unsigned length,
                        std::mt19937_64 &rng) {
  CheckSumType sum = 0;
  std::uniform_int_distribution<unsigned> distRunningLength(
      length / 2, length + length / 2);
  std::uniform_int_distribution<T> distValue(std::numeric_limits<T>::min(),
                                             std::numeric_limits<T>::max());
  size_t i = 0;
  while (i < range.size()) {
    unsigned runningLength = distRunningLength(rng);
    int value = distValue(rng);
    for (size_t j = 0; j < runningLength && i < range.size(); ++j, ++i) {
      sum += range[i] = value;
    }
  }
  return sum;
}

} // namespace casdec::datagen
