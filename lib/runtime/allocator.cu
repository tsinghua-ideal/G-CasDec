#include "casdec/runtime/allocator.hpp"

namespace casdec::runtime {

void Storage::reset() noexcept {
  if (isValid()) {
    CASDEC_CHECK_CUDA(getAllocator().DeviceFree(storage));
    allocator = nullptr;
    storage = nullptr;
    capacity = 0;
  }
}

Storage::Storage(Allocator &allocator, size_t capacity, cudaStream_t stream)
    : allocator(&allocator.get()), capacity(capacity) {
  if (capacity == 0) {
    this->allocator = nullptr;
    storage = nullptr;
  }
  CASDEC_CHECK_CUDA(getAllocator().DeviceAllocate(&storage, capacity, stream));
}

void Allocator::reset() noexcept {
  if (allocator != nullptr) {
    delete static_cast<cub::CachingDeviceAllocator *>(allocator);
    allocator = nullptr;
  }
}

Allocator::Allocator(bool skipCleanup)
    : allocator(new cub::CachingDeviceAllocator(skipCleanup)) {}

} // namespace casdec::runtime
