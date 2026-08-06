#pragma once

#include <cstddef>

#include <cub/block/block_reduce.cuh>

#include "device-utils.cuh"
#include "device_column.cuh"
#include "flsgpu/alp.cuh"
#include "flsgpu/flsgpu-api.cuh"

namespace galp::kernels {

template <typename T, unsigned UNPACK_N_VECTORS>
using ALPExtendedDecompressor = typename flsgpu::device::ALPDecompressor<
    T, UNPACK_N_VECTORS,
    flsgpu::device::BitUnpackerStatefulBranchless<
        T, UNPACK_N_VECTORS, 1,
        flsgpu::device::ALPFunctor<T, UNPACK_N_VECTORS>>,
    flsgpu::device::PrefetchAllALPExceptionPatcher<T, UNPACK_N_VECTORS, 1>,
    flsgpu::device::ALPExtendedColumn<T>>;

inline unsigned getNumBlocks(std::size_t nVecs) {
  constexpr unsigned kUnpackNVectors = 1;
  constexpr unsigned kVectorsPerBlock =
      ThreadblockMapping<float>::N_CONCURRENT_VECTORS_PER_BLOCK *
      kUnpackNVectors;
  return static_cast<unsigned>((nVecs + kVectorsPerBlock - 1) /
                               kVectorsPerBlock);
}

inline constexpr unsigned getNumThreadsPerBlock() {
  return ThreadblockMapping<float>::N_THREADS_PER_BLOCK;
}

namespace device {

__device__ __forceinline__ void
offset_column(flsgpu::device::ALPExtendedColumn<float> &column,
              const DeviceColumnStrides &strides,
              const std::size_t replicaIndex) {
  column.ffor.bp.packed_array += replicaIndex * strides.packedArrayStride;
  column.ffor.bp.bit_widths += replicaIndex * strides.bitWidthsStride;
  column.ffor.bp.vector_offsets += replicaIndex * strides.vectorOffsetsStride;
  column.ffor.bases += replicaIndex * strides.basesStride;
  column.factors += replicaIndex * strides.factorsStride;
  column.fractions += replicaIndex * strides.fractionsStride;
  column.factor_indices += replicaIndex * strides.factorIndicesStride;
  column.fraction_indices += replicaIndex * strides.fractionIndicesStride;
  column.exceptions_offsets += replicaIndex * strides.exceptionsOffsetsStride;
  column.exceptions += replicaIndex * strides.exceptionsStride;
  column.positions += replicaIndex * strides.positionsStride;
  column.offsets_counts += replicaIndex * strides.offsetsCountsStride;
}

template <typename T, int UNPACK_N_VECTORS, int UNPACK_N_VALUES,
          typename DecompressorT>
__global__ void decompress_column(const ReplicatedDeviceColumnView replicated,
                                  T *out, const std::size_t outputStride) {
  constexpr uint32_t N_VALUES = UNPACK_N_VALUES * UNPACK_N_VECTORS;
  auto column = replicated.column;
  offset_column(column, replicated.strides, blockIdx.y);
  out += static_cast<std::size_t>(blockIdx.y) * outputStride;

  const auto mapping = VectorToWarpMapping<T, UNPACK_N_VECTORS>();
  const lane_t lane = mapping.get_lane();
  const int32_t vector_index = mapping.get_vector_index();
  if (static_cast<std::size_t>(vector_index) >= column.ffor.bp.n_vecs) {
    return;
  }

  T registers[N_VALUES];
  out += vector_index * consts::VALUES_PER_VECTOR;

  auto iterator = DecompressorT(column, vector_index, lane);

  for (si_t i = 0; i < mapping.N_VALUES_IN_LANE; i += UNPACK_N_VALUES) {
    iterator.unpack_next_into(registers);

    write_registers_to_global<T, UNPACK_N_VECTORS, UNPACK_N_VALUES,
                              mapping.N_LANES>(lane, i, registers, out);
  }
}

template <typename T, int UNPACK_N_VECTORS, int UNPACK_N_VALUES,
          typename DecompressorT>
__global__ void aggregate_column(const ReplicatedDeviceColumnView replicated,
                                 T *out, const std::size_t outputStride,
                                 const std::size_t logicalNValues) {
  constexpr uint32_t N_VALUES = UNPACK_N_VALUES * UNPACK_N_VECTORS;
  auto column = replicated.column;
  offset_column(column, replicated.strides, blockIdx.y);
  out += static_cast<std::size_t>(blockIdx.y) * outputStride;

  const auto mapping = VectorToWarpMapping<T, UNPACK_N_VECTORS>();
  const lane_t lane = mapping.get_lane();
  const int32_t vector_index = mapping.get_vector_index();

  T threadSum = 0.0f;
  if (static_cast<std::size_t>(vector_index) < column.ffor.bp.n_vecs) {
    T registers[N_VALUES];
    auto iterator = DecompressorT(column, vector_index, lane);

    for (si_t i = 0; i < mapping.N_VALUES_IN_LANE; i += UNPACK_N_VALUES) {
      iterator.unpack_next_into(registers);

#pragma unroll
      for (int v = 0; v < UNPACK_N_VECTORS; ++v) {
#pragma unroll
        for (int w = 0; w < UNPACK_N_VALUES; ++w) {
          const std::size_t globalIndex =
              (static_cast<std::size_t>(vector_index) + v) *
                  consts::VALUES_PER_VECTOR +
              lane + (i + w) * mapping.N_LANES;
          if (globalIndex < logicalNValues) {
            threadSum += registers[w + v * UNPACK_N_VALUES];
          }
        }
      }
    }
  }

  using BlockReduce = cub::BlockReduce<T, getNumThreadsPerBlock()>;
  __shared__ typename BlockReduce::TempStorage tempStorage;
  const T blockSum = BlockReduce(tempStorage).Sum(threadSum);
  if (threadIdx.x == 0) {
    atomicAdd(out, blockSum);
  }
}

} // namespace device
} // namespace galp::kernels
