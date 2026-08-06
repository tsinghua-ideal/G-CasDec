#include "casdec/casdec.hpp"
#include "casdec/column.hpp"
#include "casdec/runtime/vm.cuh"

#ifndef CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME
#define CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME decompressKernel
#endif

#ifndef CASDEC_GET_COLUMN_LAUNCH_PLAN_NAME
#define CASDEC_GET_COLUMN_LAUNCH_PLAN_NAME getColumnLaunchPlan
#endif

#ifndef CASDEC_DECOMPRESS_COLUMN_FUNCTION_NAME
#define CASDEC_DECOMPRESS_COLUMN_FUNCTION_NAME decompress
#endif

namespace casdec {

__global__ void
#ifdef NDEBUG
// Maximize performance in release builds.
// __maxnreg__(80)
#endif
CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME(
    __grid_constant__ const column::Column column,
    const std::byte *__restrict__ compressed, size_t compressedSize,
    std::byte *__restrict__ decompressed, size_t decompressedSize,
    unsigned numBatchesPerThreadBlock) {
  extern __align__(GPUTraits::kSharedMemoryMaxAlignment)
      __shared__ std::byte scratchpadBuffer[];

  // For different repetitions.
  compressed += compressedSize * blockIdx.z;
  decompressed += decompressedSize * blockIdx.z;

  const unsigned chunkId = blockIdx.y;
  assert(column.elementSize == 4);
  using Layout = TransposedLayout<32>;

  unsigned batchIdBegin = blockIdx.x * numBatchesPerThreadBlock;
  if (column.isBatchOutOfBounds(chunkId, batchIdBegin)) {
    return;
  }

  auto program =
      runtime::loadProgram<Layout>(column::Decoder::getCurrentChunk(compressed),
                                   batchIdBegin, scratchpadBuffer);
  unsigned batchIdEnd =
      program.computeBatchIdEnd(batchIdBegin, numBatchesPerThreadBlock);
  auto it = runtime::BatchIdIterator(batchIdBegin, batchIdEnd);

  auto writer = GlobalMemoryOutputFunctor<Layout>(
      decompressed + column.uncompressedSizePerChunk() * chunkId +
      Layout::kSize * batchIdBegin);

  auto vm = runtime::VirtualMachine(program, std::move(writer));

  for (; it; vm->increment(), it.increment(program)) {
    vm();
  }
}

plan::LaunchPlan
CASDEC_GET_COLUMN_LAUNCH_PLAN_NAME(const plan::ColumnPlan &columnPlan,
                                   unsigned numRepetitions) {
  return columnPlan.getLaunchPlan(
      (const void *)CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME,
      numRepetitions);
}

void CASDEC_DECOMPRESS_COLUMN_FUNCTION_NAME(
    const plan::ColumnPlan &columnPlan, const plan::LaunchPlan &launchPlan,
    const std::byte *compressed, size_t compressedSize,
    std::byte *decompressed, size_t decompressedSize, cudaStream_t stream) {
  assert(compressedSize % GPUTraits::kGlobalMemoryMaxAlignment == 0);
  assert(decompressedSize == columnPlan.column.paddedUncompressedSize());
  auto gridDim = launchPlan.gridDim(columnPlan.column);
  auto blockDim = launchPlan.blockDim();
  CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME<<<gridDim, blockDim,
                                         columnPlan.sharedMemory, stream>>>(
      columnPlan.column, compressed, compressedSize, decompressed,
      decompressedSize, launchPlan.numBatchesPerThreadBlock);
}

} // namespace casdec

#undef CASDEC_DECOMPRESS_COLUMN_KERNEL_NAME
#undef CASDEC_GET_COLUMN_LAUNCH_PLAN_NAME
#undef CASDEC_DECOMPRESS_COLUMN_FUNCTION_NAME
