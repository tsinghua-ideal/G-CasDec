#pragma once

#include <ranges>
#include <span>

#include "casdec/chunk.hpp"
#include "casdec/column.hpp"
#include "casdec/layout.hpp"
#include "casdec/plan.hpp"

namespace casdec::plan {

inline auto getChunksPlans(const column::Column &column,
                           const column::Decoder &decoder) {
  return std::views::iota(0u, column.numChunks) |
         std::views::transform([&decoder](unsigned chunkId) -> const Plan & {
           auto *chunk = decoder.getChunk(chunkId);
           return chunk::Metadata::fromRaw(chunk)->plan;
         });
}

struct LaunchPlan;

struct ColumnPlan {
  column::Column column;
  unsigned sharedMemory;

  LaunchPlan getLaunchPlan(const void *kernelFunc,
                           unsigned numRepetitions) const;
  void dump(std::FILE *out, int level = 0) const;
};

ColumnPlan getColumnPlan(const std::byte *rawColumn);

struct MultiColumnPlan {
  // Currently, we require that all columns have equal element size (and thus
  // equal layouts). TODO: relax this?
  column::Column column;
  // Shared memory required for each column.
  std::vector<unsigned> sharedMemory;

  unsigned totalSharedMemory() const;
  LaunchPlan getLaunchPlan(const void *kernelFunc,
                           unsigned numRepetitions) const;
  void dump(std::FILE *out, int level = 0) const;
};

MultiColumnPlan
getMultiColumnPlan(std::span<const std::byte *const> rawColumns);

inline constexpr unsigned kLaunchBoundsBlockDim = 32;

// 32 registers for 1 column, plus some overhead.
inline constexpr unsigned kMaxNRegPer4BColumn = 48;

struct LaunchPlan {
  unsigned numRepetitions;
  unsigned numBatchesPerThreadBlock;

#ifdef __CUDACC__
  dim3 gridDim(const column::Column &column) const {
    assert(column.numBatchesPerChunk % numBatchesPerThreadBlock == 0);
    return dim3(column.numBatchesPerChunk / numBatchesPerThreadBlock,
                column.numChunks, numRepetitions);
  }
  static constexpr dim3 blockDim() { return dim3(kLaunchBoundsBlockDim); }
#endif

  void dump(std::FILE *out, int level = 0) const;
};

inline unsigned
getNumRepetitionsFromDesiredNumBatches(const column::Column &column,
                                       unsigned desiredNumBatches) {
  assert(desiredNumBatches > 0);
  unsigned numBatches = column.numChunks * column.numBatchesPerChunk;
  auto numRepetitions = (desiredNumBatches + numBatches - 1) / numBatches;
  // However, since each repetition uses at least 2 MB of memory due to
  // alignment, we cannot afford too many repetitions. Assume that we use up to
  // 8 GB. That will be 4096 repetitions.
  numRepetitions = std::min(numRepetitions, 4096u);
  return numRepetitions;
}

} // namespace casdec::plan
