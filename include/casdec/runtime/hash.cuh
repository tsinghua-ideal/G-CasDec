#pragma once

#include <cub/util_allocator.cuh>
#include <cuda/std/bitset>

#include "casdec/util/cuda.hpp"

namespace casdec::runtime {

// For now, we assume the hashing is perfect.
template <typename K, typename V>
struct HashTable {
  struct Entry {
    K key;
    V value;
    // TODO: Can a valid entry have zero key?
    __device__ __forceinline__ bool hasValue() const { return key != K{}; }
  };

  Entry *entries;

  CASDEC_HOST_DEVICE CASDEC_INLINE HashTable(Entry *entries)
      : entries(entries) {}

  __device__ __forceinline__ void insert(K key, V value,
                                         K keysMin = K{}) const {
    auto hash = key - keysMin;
    auto &entry = entries[hash];
    entry.key = key;
    entry.value = value;
  }

  template <unsigned BlockDim, unsigned ItemsPerThread>
  __device__ __forceinline__ void
  tiledInsert1(const cuda::std::bitset<ItemsPerThread> &selected,
               const K (&keys)[ItemsPerThread], K keysMin = K{}) const {
#pragma unroll
    for (unsigned i = 0; i < ItemsPerThread; ++i) {
      if (selected[i]) {
        insert(keys[i], V{}, keysMin);
      }
    }
  }

  template <unsigned BlockDim, unsigned ItemsPerThread>
  __device__ __forceinline__ void
  tiledInsert2(const cuda::std::bitset<ItemsPerThread> &selected,
               const K (&keys)[ItemsPerThread],
               const V (&values)[ItemsPerThread], K keysMin = K{}) const {
#pragma unroll
    for (unsigned i = 0; i < ItemsPerThread; ++i) {
      if (selected[i]) {
        insert(keys[i], values[i], keysMin);
      }
    }
  }

  __device__ __forceinline__ const Entry &lookup(K key, K keysMin = K{}) const {
    auto hash = key - keysMin;
    const auto &entry = entries[hash];
    return entry;
  }
};

} // namespace casdec::runtime
