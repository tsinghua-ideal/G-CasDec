#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/runtime/vm.cuh"

#include "./aggregate.hpp"

#ifndef CASDEC_AGGREGATE_KERNEL_NAME
#define CASDEC_AGGREGATE_KERNEL_NAME aggregateKernel
#endif

#ifndef CASDEC_GET_AGGREGATE_LAUNCH_PLAN_NAME
#define CASDEC_GET_AGGREGATE_LAUNCH_PLAN_NAME getAggregateLaunchPlan
#endif

#ifndef CASDEC_AGGREGATE_FUNCTION_NAME
#define CASDEC_AGGREGATE_FUNCTION_NAME aggregate
#endif

#ifndef CASDEC_AGGREGATE_SUM_TYPE
#define CASDEC_AGGREGATE_SUM_TYPE unsigned long long
#endif

__global__ void
#ifdef NDEBUG
// Maximize performance in release builds.
// __maxnreg__(80)
#endif
CASDEC_AGGREGATE_KERNEL_NAME(
    __grid_constant__ const casdec::column::Column column,
    const std::byte *__restrict__ compressed, size_t compressedSize,
    unsigned long long *__restrict__ result,
    unsigned numBatchesPerThreadBlock) {
  extern __align__(casdec::GPUTraits::kSharedMemoryMaxAlignment)
      __shared__ std::byte scratchpadBuffer[];

  // For different repetitions.
  compressed += compressedSize * blockIdx.z;

  const unsigned chunkId = blockIdx.y;
  assert(column.elementSize == 4);

  // TODO: support more data types.
  using Layout = casdec::TransposedLayout<32>;

  unsigned batchIdBegin = blockIdx.x * numBatchesPerThreadBlock;
  if (column.isBatchOutOfBounds(chunkId, batchIdBegin)) {
    return;
  }

  // Aggregate.
  auto program = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressed), batchIdBegin,
      scratchpadBuffer);
  unsigned batchIdEnd =
      program.computeBatchIdEnd(batchIdBegin, numBatchesPerThreadBlock);
  auto it = casdec::runtime::BatchIdIterator(batchIdBegin, batchIdEnd);

  // TODO: if we are out-of-bounds, filter the values.
  auto writer =
      casdec::AggregateOutputFunctor<Layout, CASDEC_AGGREGATE_SUM_TYPE>();

  auto vm = casdec::runtime::VirtualMachine(program, std::move(writer));

  for (; it; vm->increment(), it.increment(program)) {
    vm();
  }

  auto sum = vm->reduce();

  if (casdec::thread0()) {
    atomicAdd(result, static_cast<unsigned long long>(sum));
  }
}

casdec::plan::LaunchPlan CASDEC_GET_AGGREGATE_LAUNCH_PLAN_NAME(
    const casdec::plan::ColumnPlan &columnPlan, unsigned numRepetitions) {
  return columnPlan.getLaunchPlan((const void *)CASDEC_AGGREGATE_KERNEL_NAME,
                                  numRepetitions);
}

void CASDEC_AGGREGATE_FUNCTION_NAME(const casdec::plan::ColumnPlan &plan,
                                    const casdec::plan::LaunchPlan &launchPlan,
                                    const std::byte *compressed,
                                    size_t compressedSize,
                                    unsigned long long *result,
                                    cudaStream_t stream) {
  auto gridDim = launchPlan.gridDim(plan.column);
  auto blockDim = launchPlan.blockDim();
  CASDEC_AGGREGATE_KERNEL_NAME<<<gridDim, blockDim, plan.sharedMemory,
                                 stream>>>(plan.column, compressed,
                                           compressedSize, result,
                                           launchPlan.numBatchesPerThreadBlock);
}

#undef CASDEC_AGGREGATE_KERNEL_NAME
#undef CASDEC_GET_AGGREGATE_LAUNCH_PLAN_NAME
#undef CASDEC_AGGREGATE_FUNCTION_NAME
#undef CASDEC_AGGREGATE_SUM_TYPE
