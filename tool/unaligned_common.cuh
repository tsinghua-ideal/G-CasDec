#pragma once

#include <cassert>
#include <span>
#include <stdexcept>

#include "casdec/chunk.hpp"
#include "casdec/column.hpp"
#include "casdec/layout.hpp"
#include "casdec/scheme/bitpack/layout.hpp"
#include "casdec/scheme/bitpack/utils.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/util/cuda.hpp"

using Layout = casdec::TransposedLayout<32>;
using DType = Layout::DType;

inline void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename T>
CASDEC_HOST_DEVICE CASDEC_INLINE const T &
nodeAs(const std::byte *chunk, casdec::chunk::NodeOffsetType offset) {
  assert(offset != casdec::chunk::kInvalidNodeOffset);
  return *std::launder(reinterpret_cast<const T *>(chunk + offset));
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::chunk::NodeHeader &
nodeHeader(const std::byte *chunk, casdec::chunk::NodeOffsetType offset) {
  return nodeAs<casdec::chunk::NodeHeader>(chunk, offset);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::metadata::RLE &
rootRLE(const std::byte *chunk) {
  const auto &header = casdec::chunk::Metadata::fromRaw(chunk)->header;
  return nodeAs<casdec::metadata::RLE>(chunk, header.root);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::metadata::BitPacking &
rootDeltas(const std::byte *chunk, const casdec::metadata::RLE &rle) {
  return nodeAs<casdec::metadata::BitPacking>(chunk, rle.child);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::metadata::FFOR &
runningValuesFFOR(const std::byte *chunk, const casdec::metadata::RLE &rle) {
  return nodeAs<casdec::metadata::FFOR>(chunk, rle.embeddedChild);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::metadata::BitPacking &
runningValuesDeltas(const std::byte *chunk,
                    const casdec::metadata::FFOR &ffor) {
  return nodeAs<casdec::metadata::BitPacking>(chunk, ffor.child);
}

inline void assertSupportedChunk(const std::byte *chunk) {
  const auto &header = casdec::chunk::Metadata::fromRaw(chunk)->header;
  require(header.elementSize == sizeof(DType),
          "ours_unaligned only supports 32-bit integer chunks");

  const auto &rle = nodeAs<casdec::metadata::RLE>(chunk, header.root);
  require(static_cast<casdec::SchemeTag>(rle.type) == casdec::SchemeTag::RLE,
          "ours_unaligned requires an RLE root");
  require(rle.parent == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires the RLE node to be the root");

  const auto &rootBp = rootDeltas(chunk, rle);
  require(static_cast<casdec::SchemeTag>(rootBp.type) ==
              casdec::SchemeTag::BitPacking,
          "ours_unaligned requires RLE deltas to be BitPacking");
  require(rootBp.child == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires terminal RLE delta BitPacking");
  require(rootBp.embeddedChild == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires terminal RLE delta BitPacking");
  require(rootBp.numBatches == rle.numBatches,
          "ours_unaligned requires one RLE delta batch per RLE batch");
  require(rootBp.maxPackedWidth <= 1,
          "ours_unaligned assumes RLE deltas are 0/1 bit-packed");

  const auto &ffor = runningValuesFFOR(chunk, rle);
  require(static_cast<casdec::SchemeTag>(ffor.type) == casdec::SchemeTag::FFOR,
          "ours_unaligned requires RLE values to be FFOR-compressed");
  require(ffor.embeddedChild == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires a simple FFOR value child");

  const auto &valueBp = runningValuesDeltas(chunk, ffor);
  require(static_cast<casdec::SchemeTag>(valueBp.type) ==
              casdec::SchemeTag::BitPacking,
          "ours_unaligned requires FFOR deltas to be BitPacking");
  require(valueBp.child == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires terminal FFOR delta BitPacking");
  require(valueBp.embeddedChild == casdec::chunk::kInvalidNodeOffset,
          "ours_unaligned requires terminal FFOR delta BitPacking");
  require(valueBp.numBatches == ffor.numBatches,
          "ours_unaligned requires one value BitPacking batch per FFOR batch");

  const auto breakPoints = reinterpret_cast<const casdec::BreakPointsType *>(
      chunk + rle.breakPoints);
  for (unsigned batchId = 0; batchId < rle.numBatches; ++batchId) {
    const unsigned begin = batchId == 0 ? 0 : breakPoints[batchId - 1];
    const unsigned end = breakPoints[batchId];
    require(begin <= end, "ours_unaligned requires monotonic RLE breakpoints");
    require(end - begin > 0,
            "ours_unaligned requires non-empty RLE value segments");
    require(end - begin <= Layout::kBatchSize,
            "ours_unaligned supports at most 1024 RLE values per batch");
  }

  const unsigned numValueBatches =
      (breakPoints[rle.numBatches - 1] + Layout::kBatchSize - 1) /
      Layout::kBatchSize;
  require(numValueBatches == ffor.numBatches,
          "ours_unaligned value batch count does not match RLE breakpoints");
}

inline void assertSupportedColumn(std::span<const std::byte> compressed) {
  const auto column = casdec::column::Column::fromHeader(compressed.data());
  require(column.elementSize == sizeof(DType),
          "ours_unaligned only supports 32-bit integer columns");

  const auto decoder = casdec::column::Decoder(compressed.data());
  for (unsigned chunkId = 0; chunkId < column.numChunks; ++chunkId) {
    assertSupportedChunk(decoder.getChunk(chunkId));
  }
}

CASDEC_HOST_DEVICE CASDEC_INLINE const casdec::BreakPointsType *
breakPoints(const std::byte *chunk, const casdec::metadata::RLE &rle) {
  return reinterpret_cast<const casdec::BreakPointsType *>(chunk +
                                                           rle.breakPoints);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const DType *
baseVector(const std::byte *chunk, const casdec::metadata::RLE &rle) {
  return reinterpret_cast<const DType *>(chunk + rle.baseVectorOffset);
}

CASDEC_HOST_DEVICE CASDEC_INLINE const DType *
baseValues(const std::byte *chunk, const casdec::metadata::FFOR &ffor) {
  return reinterpret_cast<const DType *>(chunk + ffor.baseOffset);
}

__device__ __forceinline__ DType decodeBitPackedValue(
    const std::byte *chunk, const casdec::metadata::BitPacking &node,
    unsigned batchId, unsigned logicalIndex) {
  assert(batchId < node.numBatches);
  assert(logicalIndex < Layout::kBatchSize);

  const auto *configs = reinterpret_cast<const casdec::bitpack::BatchConfig *>(
      chunk + node.batchConfigOffset);
  const auto config = configs[batchId];
  const unsigned width = config.config.packedWidth;
  assert(width <= 32);
  if (width == 0) {
    assert(!config.config.isSigned);
    return 0;
  }

  const auto *input = reinterpret_cast<const casdec::bitpack::WordType *>(
      chunk + node.packedDataOffset);
  const auto *batchInput =
      input + casdec::bitpack::Layout<0, Layout>::words(config.lineOffset);

  const unsigned physicalIndex = Layout::logicalToPhysical(logicalIndex);
  const unsigned lane = physicalIndex % Layout::kNumLanes;
  const unsigned i = physicalIndex / Layout::kNumLanes;

  const unsigned bitOffset = width * i;
  const unsigned wordIndex =
      bitOffset / casdec::bitpack::Layout<0, Layout>::kWordWidth;
  const unsigned wordOffset =
      bitOffset % casdec::bitpack::Layout<0, Layout>::kWordWidth;

  DType value =
      batchInput[casdec::bitpack::Layout<0, Layout>::simplePhysicalOffset(
          lane, wordIndex)] >>
      wordOffset;
  if (wordOffset + width > casdec::bitpack::Layout<0, Layout>::kWordWidth) {
    value |=
        batchInput[casdec::bitpack::Layout<0, Layout>::simplePhysicalOffset(
            lane, wordIndex + 1)]
        << (casdec::bitpack::Layout<0, Layout>::kWordWidth - wordOffset);
  }
  if (width < casdec::bitpack::Layout<0, Layout>::kWordWidth) {
    value &= (static_cast<DType>(1u) << width) - static_cast<DType>(1u);
  }
  if (config.config.isSigned) {
    value = casdec::bitpack::zigzagDecode(value);
  }
  return value;
}

__device__ __forceinline__ DType decodeRunningValue(
    const std::byte *chunk, const casdec::metadata::FFOR &ffor,
    const casdec::metadata::BitPacking &valueDeltas, unsigned absoluteIndex) {
  const unsigned batchId = absoluteIndex / Layout::kBatchSize;
  const unsigned localIndex = absoluteIndex % Layout::kBatchSize;
  const DType delta =
      decodeBitPackedValue(chunk, valueDeltas, batchId, localIndex);
  return baseValues(chunk, ffor)[batchId] + delta;
}

__device__ __forceinline__ void
loadRunningValuesSegment(const std::byte *chunk,
                         const casdec::metadata::RLE &rle,
                         const casdec::metadata::FFOR &ffor,
                         const casdec::metadata::BitPacking &valueDeltas,
                         unsigned batchId, DType *values) {
  const auto *points = breakPoints(chunk, rle);
  const unsigned segmentBegin = batchId == 0 ? 0 : points[batchId - 1];
  const unsigned segmentEnd = points[batchId];
  const unsigned segmentSize = segmentEnd - segmentBegin;
  assert(segmentSize > 0);
  assert(segmentSize <= Layout::kBatchSize);

  for (unsigned i = threadIdx.x; i < segmentSize; i += blockDim.x) {
    values[i] = decodeRunningValue(chunk, ffor, valueDeltas, segmentBegin + i);
  }
  __syncwarp();
}

template <typename F>
__device__ __forceinline__ void
decompressBatch(const std::byte *chunk, const casdec::metadata::RLE &rle,
                const casdec::metadata::BitPacking &rootDeltas, DType *values,
                unsigned batchId, F &&emit) {
  DType index =
      baseVector(chunk, rle)[batchId * Layout::kNumLanes + threadIdx.x];

#pragma unroll
  for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
    const unsigned logicalIndex = Layout::logicalIndex(threadIdx.x, i);
    const DType delta =
        decodeBitPackedValue(chunk, rootDeltas, batchId, logicalIndex);
    if (delta) {
      ++index;
    }
    emit(i, values[index]);
  }
  __syncwarp();
}

CASDEC_HOST_DEVICE CASDEC_INLINE bool
isBatchValid(const casdec::column::Column &column, unsigned chunkId,
             unsigned batchId) {
  return chunkId + 1 != column.numChunks ||
         batchId < column.numBatchesInTrailingChunk;
}
