#pragma once

#include "casdec/breakpoints.hpp"
#include "casdec/chunk.hpp"
#include "casdec/plan.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/util/cuda.cuh"

#include "./cache.hpp"

namespace casdec::runtime {

struct BatchIdIterator {
  unsigned batchId;
  unsigned batchIdEnd;

  __device__ __forceinline__ BatchIdIterator(unsigned batchId,
                                             unsigned batchIdEnd)
      // Hint to the compiler that batchIdEnd is warp-uniform.
      : batchId(batchId), batchIdEnd(warpUniform(batchIdEnd)) {}

  template <bool WarpCopyAsyncWait = false, typename... Programs>
  __device__ __forceinline__ BatchIdIterator &
  increment(const Programs &...programs) {
    ++batchId;
    if (*this) {
      if (thread0()) {
        (programs.updateUnsafe(*this), ...);
        if constexpr (!WarpCopyAsyncWait) {
          copyAsyncWaitAll();
        }
      }
      if constexpr (WarpCopyAsyncWait) {
        copyAsyncWaitAll();
      }
    }
    __syncwarp();
    return *this;
  }

  __device__ __forceinline__ explicit operator bool() const {
    return batchId < batchIdEnd;
  }
};

template <typename Layout>
class LoadedProgram {
  const std::byte *raw;
  std::byte *scratchpad;

  friend struct BatchIdIterator;

  template <typename T = std::byte>
  __device__ __forceinline__ const T *fromRaw(plan::OffsetType offset) const {
    assert(reinterpret_cast<size_t>(raw + offset) % alignof(T) == 0);
    return reinterpret_cast<const T *>(raw + offset);
  }

  template <typename T>
  __device__ __forceinline__ T *fromScratchpad(plan::OffsetType offset) const {
    assert(reinterpret_cast<size_t>(scratchpad + offset) % alignof(T) == 0);
    return std::launder(reinterpret_cast<T *>(scratchpad + offset));
  }

  __device__ __forceinline__ VMCache *cache() const {
    return fromScratchpad<VMCache>(0);
  }

  __device__ __forceinline__ BreakPoints
  getLevelBreakPoints(plan::LevelIndexType level) const {
    assert(level + 1 < getNumLevels());
    return BreakPoints(fromRaw<BreakPointsType>(getPlan()->breakPoints[level]));
  }

  __device__ __forceinline__ plan::LevelIndexType getNumLevels() const {
    auto numLevels = getPlan()->numLevels;
    CASDEC_ASSUME(numLevels > 0 && numLevels <= plan::kMaxNumLevels);
    return numLevels;
  }

  // The decision tree can be partitioned into several chains. Each chain is
  // called a level. Each level only requires a segment of the result of the
  // deeper level.
  // For example, although there are 1024 values in a batch, level 0 may only
  // use 42 values from the batch of level 1. So 1 batch in level 1 can be
  // reused for multiple batches in level 0.
  // The bytecode instructions are organized in the following order:
  // |<-- chain level 2 -->|<-- chain level 1 -->|<-- chain level 0 -->|
  // So if we want to reuse the result of level 1 and 2, we need to jump to the
  // start of instructions for level 0. If we want to reuse the result of level
  // 2, we need to jump to the start of instructions for level 1 and 0.
  __device__ __forceinline__ unsigned
  getSkipDistance(plan::LevelIndexType updateRequired) const {
    return getPlan()->skipDistance[updateRequired];
  }

  // This MUST be called by thread 0 only.
  template <bool IsFirstBatch>
  __device__ __forceinline__ void updateCacheForBatch(unsigned batchId) const {
    // Compute from the breakpoints:
    // batchId, embeddedSegmentOffset, skipDistance
    cache()->batchId[0] = batchId;
    unsigned numLevels = getNumLevels();
    unsigned level = 0;
    for (; level + 1 < numLevels; ++level) {
      // segmentBeginPrev        segmentEndPrev=segmentBegin        segmentEnd
      //         |-------- batchId - 1 --------|-------- batchId --------|
      auto breakPoints = getLevelBreakPoints(level);
      unsigned segmentBegin;
      if constexpr (IsFirstBatch) {
        // Prefetch breakpoints for all batches.
        prefetchTile<1>(reinterpret_cast<const std::byte *>(breakPoints.get()),
                        getPlan()->numBatches *
                            static_cast<unsigned>(sizeof(BreakPointsType)));
        // Initialize.
        segmentBegin = breakPoints.embeddedSegmentBegin(batchId);
      } else {
        // The begin of this batch is the end of the last batch.
        segmentBegin = cache()->embeddedSegmentEnd[level];
      }
      // Load the breakpoint for the next batch.
      // unsigned segmentEnd = breakPoints.embeddedSegmentEnd(batchId);
      // Read the previous segmentBegin.
      unsigned segmentBeginPrev = cache()->embeddedSegmentBegin[level];
      // Get the batchId of the embedded segment.
      unsigned embeddedBatchId = segmentBegin / Layout::kBatchSize;
      // Also we need the previous embedded batch id to determine if we need to
      // update deeper levels.
      unsigned embeddedBatchIdPrev = segmentBeginPrev / Layout::kBatchSize;
      // Set the new segmentBegin.
      cache()->embeddedSegmentBegin[level] = segmentBegin;
      // Set the new segmentEnd.
      // cache()->embeddedSegmentEnd[level] = segmentEnd;
      copyAsync(&cache()->embeddedSegmentEnd[level], &breakPoints.at(batchId));
      if (IsFirstBatch || embeddedBatchId != embeddedBatchIdPrev) {
        // They are not in the same upper-level batch, so we need to update.
        cache()->batchId[level + 1] = embeddedBatchId;
        batchId = embeddedBatchId;
      } else {
        // Following levels need not be updated.
        break;
      }
    }
    cache()->skipDistance = getSkipDistance(level);
  }

  // You have to check the validity of the iterator before calling this.
  // Also, you must call with exactly one thread in the thread block, and
  // synchronize after calling.
  __device__ __forceinline__ void
  updateUnsafe(const BatchIdIterator &it) const {
    updateCacheForBatch</*IsFirstBatch=*/false>(it.batchId);
  }

public:
  // For overwrite.
  __device__ __forceinline__ LoadedProgram()
      : raw(nullptr), scratchpad(nullptr) {}

  __device__ __forceinline__ LoadedProgram(
      const std::byte *raw, // The raw data. In global memory.
      [[maybe_unused]] const plan::Plan *plan, // Cached plan in shared memory.
      unsigned batchIdBegin,                   // Starting batch id.
      std::byte *scratchpad                    // Scratchpad in shared memory.
  ) {
    reload(raw, scratchpad);
    assert(plan == getPlan() &&
           "We require the plan to be located before the scratchpad.");
    if (thread0()) {
      updateCacheForBatch</*IsFirstBatch=*/true>(batchIdBegin);
      copyAsyncWaitAll();
    }
    __syncwarp();
  }

  __device__ __forceinline__ void reload(const std::byte *raw,
                                         std::byte *scratchpad) {
    this->raw =
        CASDEC_ASSUME_ALIGNED(raw, GPUTraits::kGlobalMemoryMaxAlignment);
    this->scratchpad =
        CASDEC_ASSUME_ALIGNED(scratchpad, GPUTraits::kSharedMemoryMaxAlignment);
  }

  __device__ __forceinline__ const std::byte *getRaw() const { return raw; }

  __device__ __forceinline__ const plan::Plan *getPlan() const {
    return std::launder(
        reinterpret_cast<const plan::Plan *>(scratchpad - plan::kPlanSize));
  }

  __device__ __forceinline__ const std::byte *getInstructions() const {
    return getPlan()->instructions;
  }

  __device__ __forceinline__ typename Layout::DType *
  getBuffer(plan::BufferIndexType index) const {
    return fromScratchpad<typename Layout::DType>(sizeof(VMCache) +
                                                  Layout::kSize * index);
  }

  __device__ __forceinline__ unsigned getBatchIdBegin() const {
    return cache()->batchIdBegin;
  }

  __device__ __forceinline__ unsigned
  getLevelBatchId(plan::LevelIndexType level) const {
    return cache()->batchId[level];
  }

  __device__ __forceinline__ unsigned
  getEmbeddedSegmentOffset(plan::LevelIndexType level) const {
    assert(level + 1 < getNumLevels());
    return cache()->embeddedSegmentBegin[level] % Layout::kBatchSize;
  }

  __device__ __forceinline__ plan::OffsetType getSkipDistance() const {
    return cache()->skipDistance;
  }

  __device__ __forceinline__ unsigned
  computeBatchIdEnd(unsigned batchIdBegin,
                    unsigned numBatchesPerThreadBlock) const {
    return std::min(batchIdBegin + numBatchesPerThreadBlock,
                    static_cast<unsigned>(getPlan()->numBatches));
  }
};

template <typename Layout>
__device__ __forceinline__ LoadedProgram<Layout>
loadProgram(const std::byte *raw, unsigned batchIdBegin,
            std::byte *scratchpad) {
  // Copy the metadata to shared memory.
  // TODO: we do not use offsetof(chunk::Metadata, plan) because chunk::Metadata
  // is not a standard-layout type. We need to revisit this after we remove the
  // tree from the metadata.
  alignedIntrinsicCopy<GPUTraits::kSharedMemoryMaxAlignment>(
      scratchpad, raw + chunk::kTreeSize, plan::kPlanSize);
  auto *plan = std::launder(reinterpret_cast<const plan::Plan *>(scratchpad));
  // Note: have to align with reloadProgram below.
  return LoadedProgram<Layout>(raw, plan, batchIdBegin,
                               scratchpad + plan::kPlanSize);
}

template <typename Layout>
__device__ __forceinline__ LoadedProgram<Layout>
reloadProgram(const std::byte *raw, std::byte *scratchpad) {
  LoadedProgram<Layout> program;
  // Note: have to align with loadProgram above.
  program.reload(raw, scratchpad + plan::kPlanSize);
  return program;
}

} // namespace casdec::runtime
