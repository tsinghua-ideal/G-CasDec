#pragma once

#include <cassert>
#include <cstring>
#include <limits>
#include <span>

#include <cuda_runtime.h>

#include <spdlog/spdlog.h>

#include "./alloc.hpp"
#include "./common.hpp"

#define CASDEC_CHECK_CUDA(call)                                                \
  do {                                                                         \
    cudaError_t status = call;                                                 \
    if (status != cudaSuccess) {                                               \
      spdlog::error("CUDA error at {}:{}: {}", __FILE__, __LINE__,             \
                    cudaGetErrorString(status));                               \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace casdec {

inline constexpr size_t kDynamicBuffer = std::numeric_limits<size_t>::max();

template <typename T, size_t _kCount = kDynamicBuffer>
class Buffer {
  static constexpr size_t kCount = _kCount;
  static_assert(kCount > 0, "Buffer size must be positive.");

  size_t count;

  T *dataHost;
  T *dataDevice;

  enum Source {
    kNeither = 0b00,
    kHost = 0b01,
    kDevice = 0b10,
    kBoth = 0b11,
  } source = kNeither;
  static_assert((kHost | kDevice) == kBoth);

  bool onHost() const { return source & kHost; }
  bool onDevice() const { return source & kDevice; }

  void copyHostToDevice() {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(cudaMemcpy(dataDevice, dataHost, sizeof(T) * count,
                                 cudaMemcpyHostToDevice));
  }

  void copyDeviceToHost() {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(cudaMemcpy(dataHost, dataDevice, sizeof(T) * count,
                                 cudaMemcpyDeviceToHost));
  }

  template <typename QualT>
  auto toSpan(QualT *data) {
    if constexpr (isDynamic) {
      return std::span<QualT>(data, count);
    } else {
      return std::span<QualT, kCount>(data, count);
    }
  }

public:
  static constexpr bool isDynamic = kCount == kDynamicBuffer;

  Buffer() {
    if constexpr (isDynamic) {
      count = 0;
      dataHost = nullptr;
      dataDevice = nullptr;
      source = kBoth;
    } else {
      count = kCount;
      CASDEC_CHECK_CUDA(cudaMallocHost(&dataHost, sizeof(T) * kCount));
      CASDEC_CHECK_CUDA(cudaMalloc(&dataDevice, sizeof(T) * kCount));
      source = kNeither;
    }
  }

  bool empty() const { return count == 0; }

  Buffer(size_t count) : count(count) {
    if (count == 0) {
      dataHost = nullptr;
      dataDevice = nullptr;
      source = kBoth;
    } else {
      static_assert(isDynamic);
      CASDEC_CHECK_CUDA(cudaMallocHost(&dataHost, sizeof(T) * count));
      CASDEC_CHECK_CUDA(cudaMalloc(&dataDevice, sizeof(T) * count));
      source = kNeither;
    }
  }

  // TODO: Take the external buffer and manage it.
  Buffer(AlignedVector<T, GPUTraits::kGlobalMemoryMaxAlignment> &&buffer)
    requires(isDynamic)
      : Buffer(buffer.size()) {
    copyFromHost(buffer.data());
  }

  template <typename A>
  Buffer(const std::vector<T, A> &buffer)
    requires(isDynamic)
      : Buffer(buffer.size()) {
    copyFromHost(buffer.data());
  }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  Buffer(Buffer &&other) noexcept
    requires(isDynamic)
  {
    count = other.count;
    dataHost = other.dataHost;
    dataDevice = other.dataDevice;
    source = other.source;
    other.count = 0;
    other.dataHost = nullptr;
    other.dataDevice = nullptr;
    other.source = kBoth;
  }
  Buffer(Buffer &&other) noexcept
    requires(!isDynamic)
  = delete;
  Buffer &operator=(Buffer &&other) noexcept
    requires(isDynamic)
  {
    if (this != &other) {
      std::swap(count, other.count);
      std::swap(dataHost, other.dataHost);
      std::swap(dataDevice, other.dataDevice);
      std::swap(source, other.source);
    }
    return *this;
  }
  Buffer &operator=(Buffer &&other) noexcept
    requires(!isDynamic)
  = delete;

  ~Buffer() noexcept {
    if (empty()) {
      return;
    }
    CASDEC_CHECK_CUDA(cudaFreeHost(dataHost));
    CASDEC_CHECK_CUDA(cudaFree(dataDevice));
  }

  size_t size() const { return count; }
  size_t sizeBytes() const { return sizeof(T) * count; }

  const T *readHost() {
    if (onHost()) {
    } else if (onDevice()) {
      copyDeviceToHost();
      source = kBoth;
    } else {
      assert(false && "No valid data can be read.");
    }
    return dataHost;
  }
  auto readHostSpan() { return toSpan(readHost()); }

  T *writeHost() {
    source = kHost;
    return dataHost;
  }
  auto writeHostSpan() { return toSpan(writeHost()); }

  T *readWriteHost() {
    readHost();
    return writeHost();
  }
  auto readWriteHostSpan() { return toSpan(readWriteHost()); }

  const T *readDevice() {
    if (onDevice()) {
    } else if (onHost()) {
      copyHostToDevice();
      source = kBoth;
    } else {
      assert(false && "No valid data can be read.");
    }
    return dataDevice;
  }
  auto readDeviceSpan() { return toSpan(readDevice()); }

  T *writeDevice() {
    source = kDevice;
    return dataDevice;
  }
  auto writeDeviceSpan() { return toSpan(writeDevice()); }

  T *readWriteDevice() {
    readDevice();
    return writeDevice();
  }
  auto readWriteDeviceSpan() { return toSpan(readWriteDevice()); }

  void sync() {
    switch (source) {
    case kNeither:
      break;
    case kHost:
      copyHostToDevice();
      source = kBoth;
      break;
    case kDevice:
      copyDeviceToHost();
      source = kBoth;
      break;
    case kBoth:
      break;
    }
  };

  void copyToHost(T *dst) {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(
        cudaMemcpy(dst, readHost(), sizeof(T) * count, cudaMemcpyHostToHost));
  }

  void copyFromHost(const T *src) {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(
        cudaMemcpy(writeHost(), src, sizeof(T) * count, cudaMemcpyHostToHost));
  }

  void copyToDevice(T *dst) {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(cudaMemcpy(dst, readDevice(), sizeof(T) * count,
                                 cudaMemcpyDeviceToDevice));
  }

  void copyFromDevice(const T *src) {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(cudaMemcpy(writeDevice(), src, sizeof(T) * count,
                                 cudaMemcpyDeviceToDevice));
  }

  void zero() {
    if (empty())
      return;
    std::memset(dataHost, 0, sizeof(T) * count);
    CASDEC_CHECK_CUDA(cudaMemset(dataDevice, 0, sizeof(T) * count));
    source = kBoth;
  }

  // Exposed for experiments.
  void unsafeCopyHostToDeviceAsync(cudaStream_t stream) {
    if (empty())
      return;
    CASDEC_CHECK_CUDA(cudaMemcpyAsync(dataDevice, dataHost, sizeof(T) * count,
                                      cudaMemcpyHostToDevice, stream));
  }
};

template <typename T>
void setKernelSharedMemoryCarveoutMax(T *kernel) {
  // This can help improve occupancy by utilizing more shared memory. Also, the
  // impact of reduced L1 cache is minimal because we are streaming most of the
  // time.
  CASDEC_CHECK_CUDA(cudaFuncSetAttribute(
      kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared));
}

} // namespace casdec
