#pragma once

#include <utility>

#include "casdec/util/cuda.hpp"

#ifdef __CUDACC__
#include <cub/util_allocator.cuh>
#endif

namespace casdec::runtime {

class Allocator;

class Storage {
  void *allocator;
  void *storage;
  size_t capacity;

  bool isValid() const noexcept { return capacity > 0; }

  void reset() noexcept;

public:
  Storage() : allocator(nullptr), storage(nullptr), capacity(0) {}
  Storage(Allocator &allocator, size_t capacity, cudaStream_t stream);

  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
  Storage(Storage &&other) noexcept
      : allocator(std::exchange(other.allocator, nullptr)),
        storage(std::exchange(other.storage, nullptr)),
        capacity(std::exchange(other.capacity, 0)) {}
  Storage &operator=(Storage &&other) noexcept {
    if (this != &other) {
      reset();
      allocator = std::exchange(other.allocator, nullptr);
      storage = std::exchange(other.storage, nullptr);
      capacity = std::exchange(other.capacity, 0);
    }
    return *this;
  }

  ~Storage() noexcept { reset(); }

  void *get() const noexcept { return storage; }

  void zero(cudaStream_t stream) const {
    if (isValid()) {
      CASDEC_CHECK_CUDA(cudaMemsetAsync(storage, 0, capacity, stream));
    }
  }

#ifdef __CUDACC__
  cub::CachingDeviceAllocator &getAllocator() {
    return *static_cast<cub::CachingDeviceAllocator *>(allocator);
  }
#endif
};

// This wraps cub::CachingDeviceAllocator to make it usable in .cpp files.
class Allocator {
  void *allocator;

  void reset() noexcept;

public:
  Allocator(bool skipCleanup = true);
  Allocator(const Allocator &) = delete;
  Allocator &operator=(const Allocator &) = delete;
  Allocator(Allocator &&other) noexcept {
    allocator = std::exchange(other.allocator, nullptr);
  }
  Allocator &operator=(Allocator &&other) noexcept {
    if (this != &other) {
      reset();
      allocator = std::exchange(other.allocator, nullptr);
    }
    return *this;
  }
  ~Allocator() noexcept { reset(); }

#ifdef __CUDACC__
  cub::CachingDeviceAllocator &get() {
    return *static_cast<cub::CachingDeviceAllocator *>(allocator);
  }
#endif
};

} // namespace casdec::runtime
