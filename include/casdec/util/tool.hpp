#pragma once

#include "./cuda.hpp"
#include "./io.hpp"

namespace casdec {

template <typename T = std::byte>
inline casdec::Buffer<T> readBufferFromFile(std::filesystem::path filename) {
  auto [in, length] = openSizedFileStream(std::move(filename));

  // Read data.
  casdec::Buffer<T> buffer(length / sizeof(T));
  in.read(reinterpret_cast<char *>(buffer.writeHost()), length);
  return buffer;
}

inline std::pair<casdec::Buffer<std::byte>, size_t>
replicateBuffer(casdec::Buffer<std::byte> &buffer, unsigned numCopies,
                cudaStream_t stream = nullptr) {
  if (buffer.empty()) {
    return {casdec::Buffer<std::byte>{}, 0};
  }
  auto originalSize = buffer.size();
  // GPU page size is typically 2MB.
  constexpr size_t kAlignment = 2 * 1024 * 1024;
  auto alignedSize = casdec::alignTo(originalSize, kAlignment);

  casdec::Buffer<std::byte> replicatedBuffer(alignedSize * numCopies);
  for (unsigned i = 0; i < numCopies; ++i) {
    CASDEC_CHECK_CUDA(cudaMemcpyAsync(
        replicatedBuffer.writeDevice() + i * alignedSize, buffer.readDevice(),
        originalSize, cudaMemcpyDeviceToDevice, stream));
  }
  return {std::move(replicatedBuffer), alignedSize};
}

} // namespace casdec
