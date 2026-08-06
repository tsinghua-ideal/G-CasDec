#include <numeric>

#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "casdec/chunk.hpp"
#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/printer.hpp"

namespace casdec::plan {

namespace {

unsigned maxGPUParallelism(const void *kernelFunc, size_t dynamicSMemSize) {
  int maxBlocksPerSM;
  CASDEC_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &maxBlocksPerSM, kernelFunc, kLaunchBoundsBlockDim, dynamicSMemSize));
  int currentDevice;
  CASDEC_CHECK_CUDA(cudaGetDevice(&currentDevice));
  int numSMs;
  CASDEC_CHECK_CUDA(cudaDeviceGetAttribute(
      &numSMs, cudaDevAttrMultiProcessorCount, currentDevice));
  return maxBlocksPerSM * numSMs;
}

unsigned getNumBatchesPerThreadBlock(const column::Column &column,
                                     unsigned parallelism,
                                     unsigned numRepetitions) {
  unsigned numBatchesPerThreadBlock;

  const size_t numChunks = column.numChunks * numRepetitions;

  if (parallelism > numChunks) {
    // Prefer recomputation because otherwise SMs may be underutilized.
    numBatchesPerThreadBlock =
        column.numBatchesPerChunk * numChunks / parallelism;
    if (numBatchesPerThreadBlock == 0) {
      // Definitely underutilized. But at least one batch per thread block.
      numBatchesPerThreadBlock = 1;
    } else {
      // Round down to the nearest factor of numBatchesPerChunk.
      while (column.numBatchesPerChunk % numBatchesPerThreadBlock != 0) {
        --numBatchesPerThreadBlock;
      }
    }
  } else {
    // SMs are fully utilized. So each thread block can handle a full chunk.
    numBatchesPerThreadBlock = column.numBatchesPerChunk;
  }

  spdlog::info("getNumBatchesPerThreadBlock: parallelism={}, numChunks={}, "
               "numRepetitions={}, numBatchesPerThreadBlock={}",
               parallelism, column.numChunks, numRepetitions,
               numBatchesPerThreadBlock);

  return numBatchesPerThreadBlock;
}

LaunchPlan getLaunchPlanByKernel(const column::Column &column,
                                 const void *kernelFunc, unsigned sharedMemory,
                                 unsigned numRepetitions) {
  size_t parallelism = maxGPUParallelism(kernelFunc, sharedMemory);

  unsigned numBatchesPerThreadBlock =
      getNumBatchesPerThreadBlock(column, parallelism, numRepetitions);

  return {
      .numRepetitions = numRepetitions,
      .numBatchesPerThreadBlock = numBatchesPerThreadBlock,
  };
}

} // namespace

LaunchPlan ColumnPlan::getLaunchPlan(const void *kernelFunc,
                                     unsigned numRepetitions) const {
  return getLaunchPlanByKernel(column, kernelFunc, sharedMemory,
                               numRepetitions);
}

void ColumnPlan::dump(std::FILE *out, int level) const {
  indentedPrintLn(out, level, "ColumnPlan(sharedMemory={})", sharedMemory);
}

ColumnPlan getColumnPlan(const std::byte *rawColumn) {
  auto column = column::Column::fromHeader(rawColumn);
  auto decoder = column::Decoder(rawColumn);
  unsigned sharedMemory = 0;
  for (const auto &plan : getChunksPlans(column, decoder)) {
    sharedMemory = std::max(sharedMemory, plan.sharedMemory());
  }
  return {
      .column = column,
      .sharedMemory = sharedMemory,
  };
}

unsigned MultiColumnPlan::totalSharedMemory() const {
  return std::accumulate(sharedMemory.begin(), sharedMemory.end(), 0u);
}

LaunchPlan MultiColumnPlan::getLaunchPlan(const void *kernelFunc,
                                          unsigned numRepetitions) const {
  return getLaunchPlanByKernel(column, kernelFunc, totalSharedMemory(),
                               numRepetitions);
}

MultiColumnPlan
getMultiColumnPlan(std::span<const std::byte *const> rawColumns) {
  assert(!rawColumns.empty() && "At least one column is required");
  MultiColumnPlan columnPlan;
  {
    auto firstColumnPlan = getColumnPlan(rawColumns[0]);
    columnPlan.column = firstColumnPlan.column;
    columnPlan.sharedMemory.push_back(firstColumnPlan.sharedMemory);
  }
  for (const std::byte *rawColumn : rawColumns.subspan(1)) {
    auto nextColumnPlan = getColumnPlan(rawColumn);
    assert(columnPlan.column == nextColumnPlan.column &&
           "All columns must have the same layout, so that we can co-iterate "
           "over them");
    columnPlan.sharedMemory.push_back(nextColumnPlan.sharedMemory);
  }
  spdlog::info("getMultiColumnPlan: sharedMemory=[{}]",
               fmt::join(columnPlan.sharedMemory, ", "));
  return columnPlan;
}

void LaunchPlan::dump(std::FILE *out, int level) const {
  indentedPrintLn(out, level,
                  "LaunchPlan(numRepetitions={}, numBatchesPerThreadBlock={})",
                  numRepetitions, numBatchesPerThreadBlock);
}

} // namespace casdec::plan
