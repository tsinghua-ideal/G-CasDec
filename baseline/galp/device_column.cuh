#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

#include "alp/constants.hpp"
#include "casdec/util/cuda.hpp"
#include "codec.hpp"
#include "flsgpu/consts.cuh"
#include "flsgpu/structs.cuh"
#include "flsgpu/utils.cuh"

namespace galp {

struct DeviceColumnStrides {
  std::size_t packedArrayStride{};
  std::size_t bitWidthsStride{};
  std::size_t vectorOffsetsStride{};
  std::size_t basesStride{};
  std::size_t factorsStride{};
  std::size_t fractionsStride{};
  std::size_t factorIndicesStride{};
  std::size_t fractionIndicesStride{};
  std::size_t exceptionsOffsetsStride{};
  std::size_t exceptionsStride{};
  std::size_t positionsStride{};
  std::size_t offsetsCountsStride{};
};

struct ReplicatedDeviceColumnView {
  flsgpu::device::ALPExtendedColumn<float> column;
  DeviceColumnStrides strides;
};

namespace detail {

template <typename T>
T *devicePointer(casdec::Buffer<T> &buffer) {
  return const_cast<T *>(buffer.readDevice());
}

template <typename T>
struct ReplicatedDeviceBuffer {
  casdec::Buffer<T> buffer;
  std::size_t stride{};
};

template <typename T>
ReplicatedDeviceBuffer<T>
replicateDeviceBuffer(casdec::Buffer<T> buffer, std::size_t numCopies,
                      cudaStream_t stream, std::size_t extraElements = 0) {
  if (numCopies == 0) {
    throw std::runtime_error("Cannot replicate a G-ALP buffer zero times");
  }

  const auto valueCount = buffer.size();
  const auto stride = valueCount + extraElements;
  if (numCopies == 1 && extraElements == 0) {
    return {std::move(buffer), stride};
  }

  casdec::Buffer<T> replicated(stride * numCopies);
  auto *dst = replicated.writeDevice();
  if (!buffer.empty()) {
    const auto *src = buffer.readDevice();
    for (std::size_t i = 0; i < numCopies; ++i) {
      CASDEC_CHECK_CUDA(cudaMemcpyAsync(dst + i * stride, src,
                                        buffer.sizeBytes(),
                                        cudaMemcpyDeviceToDevice, stream));
    }
  }
  if (stream) {
    CASDEC_CHECK_CUDA(cudaStreamSynchronize(stream));
  } else {
    CASDEC_CHECK_CUDA(cudaDeviceSynchronize());
  }
  return {std::move(replicated), stride};
}

template <typename T, typename Allocator>
ReplicatedDeviceBuffer<T>
replicateHostVector(const std::vector<T, Allocator> &values,
                    std::size_t numCopies, cudaStream_t stream,
                    std::size_t extraElements = 0) {
  return replicateDeviceBuffer(casdec::Buffer<T>(values), numCopies, stream,
                               extraElements);
}

template <typename T, std::size_t N>
ReplicatedDeviceBuffer<T>
replicateHostArray(const T (&values)[N], std::size_t numCopies,
                   cudaStream_t stream) {
  return replicateHostVector(std::vector<T>(values, values + N), numCopies,
                             stream);
}

} // namespace detail

class DeviceColumn {
  casdec::Buffer<uint32_t> packedArray;
  casdec::Buffer<uint8_t> bitWidths;
  casdec::Buffer<std::size_t> vectorOffsets;
  casdec::Buffer<uint32_t> bases;
  casdec::Buffer<int32_t> factors;
  casdec::Buffer<float> fractions;
  casdec::Buffer<uint8_t> factorIndices;
  casdec::Buffer<uint8_t> fractionIndices;
  casdec::Buffer<std::size_t> exceptionsOffsets;
  casdec::Buffer<float> exceptions;
  casdec::Buffer<uint16_t> positions;
  casdec::Buffer<uint16_t> offsetsCounts;

  ReplicatedDeviceColumnView view_;

public:
  explicit DeviceColumn(const HostColumn &column, std::size_t numCopies = 1,
                        cudaStream_t stream = nullptr) {
    constexpr std::size_t kPackedExtraElements =
        sizeof(uint32_t) * kLanes * 4;
    constexpr std::size_t kExceptionExtraElements = consts::MAX_UNPACK_N_VECS;

    auto packedArrayReplicated = detail::replicateHostVector(
        column.packedArray, numCopies, stream, kPackedExtraElements);
    auto bitWidthsReplicated =
        detail::replicateHostVector(column.bitWidths, numCopies, stream);
    auto vectorOffsetsReplicated =
        detail::replicateHostVector(column.vectorOffsets, numCopies, stream);
    auto basesReplicated =
        detail::replicateHostVector(column.bases, numCopies, stream);
    auto factorsReplicated = detail::replicateHostArray(
        alp::Constants<float>::FACT_ARR, numCopies, stream);
    auto fractionsReplicated = detail::replicateHostArray(
        alp::Constants<float>::FRAC_ARR, numCopies, stream);
    auto factorIndicesReplicated =
        detail::replicateHostVector(column.factorIndices, numCopies, stream);
    auto fractionIndicesReplicated =
        detail::replicateHostVector(column.fractionIndices, numCopies, stream);
    auto exceptionsOffsetsReplicated = detail::replicateHostVector(
        column.exceptionsOffsets, numCopies, stream);
    auto exceptionsReplicated = detail::replicateHostVector(
        column.exceptions, numCopies, stream, kExceptionExtraElements);
    auto positionsReplicated = detail::replicateHostVector(
        column.positions, numCopies, stream, kExceptionExtraElements);
    auto offsetsCountsReplicated =
        detail::replicateHostVector(column.offsetsCounts, numCopies, stream);

    packedArray = std::move(packedArrayReplicated.buffer);
    bitWidths = std::move(bitWidthsReplicated.buffer);
    vectorOffsets = std::move(vectorOffsetsReplicated.buffer);
    bases = std::move(basesReplicated.buffer);
    factors = std::move(factorsReplicated.buffer);
    fractions = std::move(fractionsReplicated.buffer);
    factorIndices = std::move(factorIndicesReplicated.buffer);
    fractionIndices = std::move(fractionIndicesReplicated.buffer);
    exceptionsOffsets = std::move(exceptionsOffsetsReplicated.buffer);
    exceptions = std::move(exceptionsReplicated.buffer);
    positions = std::move(positionsReplicated.buffer);
    offsetsCounts = std::move(offsetsCountsReplicated.buffer);

    view_ = ReplicatedDeviceColumnView{
        {
            column.nEncodedValues,
            {
                column.nEncodedValues,
                {
                    column.nEncodedValues,
                    column.nVecs,
                    detail::devicePointer(packedArray),
                    detail::devicePointer(bitWidths),
                    detail::devicePointer(vectorOffsets),
                },
                detail::devicePointer(bases),
            },
            detail::devicePointer(factors),
            detail::devicePointer(fractions),
            detail::devicePointer(factorIndices),
            detail::devicePointer(fractionIndices),
            column.nExceptions,
            detail::devicePointer(exceptionsOffsets),
            detail::devicePointer(exceptions),
            detail::devicePointer(positions),
            detail::devicePointer(offsetsCounts),
        },
        {
            packedArrayReplicated.stride,
            bitWidthsReplicated.stride,
            vectorOffsetsReplicated.stride,
            basesReplicated.stride,
            factorsReplicated.stride,
            fractionsReplicated.stride,
            factorIndicesReplicated.stride,
            fractionIndicesReplicated.stride,
            exceptionsOffsetsReplicated.stride,
            exceptionsReplicated.stride,
            positionsReplicated.stride,
            offsetsCountsReplicated.stride,
        },
    };
  }

  ReplicatedDeviceColumnView view() const { return view_; }
};

} // namespace galp
