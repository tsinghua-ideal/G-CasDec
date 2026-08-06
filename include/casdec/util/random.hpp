#pragma once

#include <memory>
#include <random>

#include "casdec/util/bit.hpp"

namespace casdec {

template <typename T, size_t Alignment = alignof(T)>
std::unique_ptr<T[]> makeRandomIntArray(size_t size, uint64_t seed = 42) {
  std::mt19937_64 rng{seed};
  std::uniform_int_distribution<casdec::UInt<sizeof(T) * 8u>> dist;
  std::unique_ptr<T[]> array{new (std::align_val_t{Alignment}) T[size]};
  for (size_t i = 0; i < size; i++) {
    array[i] = std::bit_cast<T>(dist(rng));
  }
  return array;
}

} // namespace casdec
