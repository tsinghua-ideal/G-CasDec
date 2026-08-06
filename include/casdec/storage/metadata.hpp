#pragma once

#include <algorithm>
#include <span>

#include "casdec/scheme/all.hpp"
#include "casdec/scheme/alp/common.hpp"
#include "casdec/scheme/bitpack/layout.hpp"
#include "casdec/scheme/constant/common.hpp"
#include "casdec/scheme/patch/common.hpp"

#include "./chunk.hpp"

namespace casdec {

namespace metadata {

#define CASDEC_SCHEME_ITEM(name) struct name;
CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

namespace detail {

template <SchemeTag Tag>
struct TagToType;

#define CASDEC_SCHEME_ITEM(name)                                               \
  template <>                                                                  \
  struct TagToType<SchemeTag::name> {                                          \
    using Type = name;                                                         \
  };
CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

} // namespace detail

template <typename Derived, typename Params>
using Visitor = chunk::Visitor<Derived, detail::TagToType, Params>;

// ALP float-to-fixed normalization with exceptions.
// Decision tree node:
//   ALP(fixedPointNode)
// Compressed data per chunk:
//   scales: numBatches alp::Scale values
//   break points: numBatches cumulative exception counts
//   spans: numBatches * numLanes lane-local exception spans
//   positions: numEntries lane-local iteration ids
//   exceptions: numEntries original float32 values
//   (fixedPointNode)
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) ALP : chunk::NodeBase<ALP> {
  static constexpr SchemeTag kType = SchemeTag::ALP;
  using Super = chunk::NodeBase<ALP>;

  chunk::OffsetType scalesOffset;
  chunk::OffsetType breakPointsOffset;
  chunk::OffsetType spansOffset;
  chunk::OffsetType positionsOffset;
  chunk::OffsetType exceptionsOffset;

  ALP(unsigned numBatches, chunk::NodeOffsetType parent,
      chunk::NodeOffsetType child, chunk::OffsetType scalesOffset,
      chunk::OffsetType breakPointsOffset, chunk::OffsetType spansOffset,
      chunk::OffsetType positionsOffset, chunk::OffsetType exceptionsOffset)
      : Super(numBatches, parent, child), scalesOffset(scalesOffset),
        breakPointsOffset(breakPointsOffset), spansOffset(spansOffset),
        positionsOffset(positionsOffset), exceptionsOffset(exceptionsOffset) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = ALP;
    std::vector<alp::Scale> scales;
    std::vector<alp::BreakPointType> breakPoints;
    std::vector<alp::Span> spans;
    std::vector<alp::PositionType> positions;
    std::vector<alp::ExceptionType> exceptions;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, std::span<const alp::Scale> scales,
         std::span<const alp::BreakPointType> breakPoints,
         std::span<const alp::Span> spans,
         std::span<const alp::PositionType> positions,
         std::span<const alp::ExceptionType> exceptions)
        : NodeImpl(numBatches, std::move(parent)),
          scales(scales.begin(), scales.end()),
          breakPoints(breakPoints.begin(), breakPoints.end()),
          spans(spans.begin(), spans.end()),
          positions(positions.begin(), positions.end()),
          exceptions(exceptions.begin(), exceptions.end()) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto scales = materializer.addUnalignedCompressed(this->scales);
      auto breakPoints = materializer.addUnalignedCompressed(this->breakPoints);
      auto spans = materializer.addUnalignedCompressed(this->spans);
      auto positions = materializer.addUnalignedCompressed(this->positions);
      // TODO: exceptions do have alignment requirements.
      auto exceptions = materializer.addUnalignedCompressed(this->exceptions);
      materializer.addNode(*this, numBatches, parent, child, scales,
                           breakPoints, spans, positions, exceptions);
    }
  };
};

// Bit-packed transposed data.
// Decision tree node:
//   BitPacking()
// Compressed data per chunk:
//   batch config: sizeof(bitpack::BatchConfig) per batch
//   packed data: compressedSizePerBatch() per batch
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) BitPacking
    : chunk::NodeBase<BitPacking> {
  static constexpr SchemeTag kType = SchemeTag::BitPacking;
  using Super = chunk::NodeBase<BitPacking>;

  using CompressedLayout = bitpack::Layout<0, TransposedLayout<>>;

  unsigned maxPackedWidth;
  chunk::OffsetType batchConfigOffset;
  bitpack::BatchConfig prefetched;
  chunk::OffsetType packedDataOffset;

  BitPacking(unsigned numBatches, chunk::NodeOffsetType parent,
             unsigned maxPackedWidth, chunk::OffsetType batchConfigOffset,
             bitpack::BatchConfig prefetched,
             chunk::OffsetType packedDataOffset)
      : Super(numBatches, parent, chunk::kInvalidNodeOffset),
        maxPackedWidth(maxPackedWidth), batchConfigOffset(batchConfigOffset),
        prefetched(prefetched), packedDataOffset(packedDataOffset) {}

  static constexpr unsigned compressedWords(bitpack::LineOffsetType numLines) {
    return CompressedLayout::words(numLines);
  }

  static constexpr unsigned compressedSize(bitpack::LineOffsetType numLines) {
    return CompressedLayout::size(numLines);
  }

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = BitPacking;
    unsigned maxPackedWidth;
    std::vector<bitpack::BatchConfig> batchConfig;
    bitpack::BatchConfig prefetched;
    std::vector<bitpack::WordType> packedData;

    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const bitpack::BatchConfig *batchConfig,
         const bitpack::WordType *packedData)
        : NodeImpl(numBatches, std::move(parent)), maxPackedWidth(0),
          batchConfig(batchConfig, batchConfig + numBatches) {
      if (!this->batchConfig.empty()) {
        auto it = std::ranges::max_element(
            this->batchConfig, {},
            [](const bitpack::BatchConfig &c) { return c.config.packedWidth; });
        maxPackedWidth = it->config.packedWidth;
        prefetched = this->batchConfig[0];
      }
      auto numWords =
          compressedWords(bitpack::numTotalLines(this->batchConfig));
      if (numWords != 0) {
        this->packedData.assign(packedData, packedData + numWords);
      }
    }
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto batchConfig = materializer.addUnalignedCompressed(this->batchConfig);
      auto packedData = materializer.addCompressed(this->packedData);
      materializer.addNode(*this, numBatches, parent, maxPackedWidth,
                           batchConfig, prefetched, packedData);
    }
  };
};

// Repeated constant data.
// Decision tree node:
//   Constant()
// Compressed data per chunk:
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Constant
    : chunk::NodeBase<Constant> {
  static constexpr SchemeTag kType = SchemeTag::Constant;
  using Super = chunk::NodeBase<Constant>;

  // The constant value.
  constant::ConstantValueType value;

  Constant(unsigned numBatches, chunk::NodeOffsetType parent,
           constant::ConstantValueType value)
      : Super(numBatches, parent, chunk::kInvalidNodeOffset), value(value) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Constant;
    constant::ConstantValueType value;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, constant::ConstantValueType value)
        : NodeImpl(numBatches, std::move(parent)), value(value) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      materializer.addNode(*this, numBatches, parent, value);
    }
  };
};

// Delta-encoded transposed data.
// Decision tree node:
//   Delta(deltasNode)
// Compressed data per chunk:
//   base vector: kBaseSizePerBatch per batch
//   (deltasNode)
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Delta
    : chunk::NodeBase<Delta> {
  static constexpr SchemeTag kType = SchemeTag::Delta;
  using Super = chunk::NodeBase<Delta>;

  chunk::OffsetType baseVectorOffset;

  Delta(unsigned numBatches, chunk::NodeOffsetType parent,
        chunk::NodeOffsetType child, chunk::OffsetType baseVectorOffset)
      : Super(numBatches, parent, child), baseVectorOffset(baseVectorOffset) {}

  // Independent of bitWidth.
  static constexpr unsigned kBaseSizePerBatch = BaseVectorLayout<>::kSize;

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Delta;
    std::vector<std::byte> baseVector;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const std::byte *baseVector)
        : NodeImpl(numBatches, std::move(parent)),
          baseVector(baseVector, baseVector + kBaseSizePerBatch * numBatches) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto baseVector = materializer.addCompressed(this->baseVector);
      materializer.addNode(*this, numBatches, parent, child, baseVector);
    }
  };
};

// Dictionary encoding.
// Decision tree node:
//   Dict(indicesNode)
// Compressed data per chunk:
//   dict values: length
//   (indicesNode)
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Dict : chunk::NodeBase<Dict> {
  static constexpr SchemeTag kType = SchemeTag::Dict;
  using Super = chunk::NodeBase<Dict>;

  chunk::OffsetType valuesOffset;
  unsigned length;

  Dict(unsigned numBatches, chunk::NodeOffsetType parent,
       chunk::NodeOffsetType child, chunk::OffsetType valuesOffset,
       unsigned length)
      : Super(numBatches, parent, child), valuesOffset(valuesOffset),
        length(length) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Dict;
    std::vector<std::byte> values;
    unsigned length;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const std::byte *values, unsigned length)
        : NodeImpl(numBatches, std::move(parent)),
          values(values, values + length * encoder.elementSize),
          length(length) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto values = materializer.addUnalignedCompressed(this->values);
      materializer.addNode(*this, numBatches, parent, child, values, length);
    }
  };
};

// FastLanes Frame-of-Reference.
// Decision tree node:
//   FFOR(deltasNode)
// Compressed data per chunk:
//   base value: elementSize per batch
//   (deltasNode)
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) FFOR : chunk::NodeBase<FFOR> {
  static constexpr SchemeTag kType = SchemeTag::FFOR;
  using Super = chunk::NodeBase<FFOR>;

  chunk::OffsetType baseOffset;

  FFOR(unsigned numBatches, chunk::NodeOffsetType parent,
       chunk::NodeOffsetType child, chunk::OffsetType baseOffset)
      : Super(numBatches, parent, child), baseOffset(baseOffset) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = FFOR;
    std::vector<std::byte> base;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const std::byte *base)
        : NodeImpl(numBatches, std::move(parent)),
          base(base, base + encoder.elementSize * numBatches) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto base = materializer.addUnalignedCompressed(this->base);
      materializer.addNode(*this, numBatches, parent, child, base);
    }
  };
};

// FastLanes-like Frequency.
// Decision tree node:
//   Frequency(bitmapNode, valuesNode)
// Compressed data per chunk:
//   base vector: kBaseSizePerBatch per batch
//   top values: elementSize per batch
//   dict break points: numBatches integers
//   (bitmapNode)
//   (valuesNode): embedded, may contain fewer batches
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Frequency
    : chunk::EmbeddingNodeBase<Frequency> {
  static constexpr SchemeTag kType = SchemeTag::Frequency;
  using Super = chunk::EmbeddingNodeBase<Frequency>;

  chunk::OffsetType baseVectorOffset;
  chunk::OffsetType topValuesOffset;

  Frequency(unsigned numBatches, chunk::NodeOffsetType parent,
            chunk::NodeOffsetType child, chunk::NodeOffsetType embeddedChild,
            chunk::OffsetType breakPoints, chunk::OffsetType baseVectorOffset,
            chunk::OffsetType topValuesOffset)
      : Super(numBatches, parent, child, embeddedChild, breakPoints),
        baseVectorOffset(baseVectorOffset), topValuesOffset(topValuesOffset) {}

  // Independent of bitWidth.
  static constexpr unsigned kBaseSizePerBatch = BaseVectorLayout<>::kSize;

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Frequency;
    std::vector<BreakPointsType> breakPoints;
    std::vector<std::byte> baseVector;
    std::vector<std::byte> topValues;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const BreakPointsType *breakPoints,
         const std::byte *baseVector, const std::byte *topValues)
        : NodeImpl(numBatches, std::move(parent)),
          breakPoints(breakPoints, breakPoints + numBatches),
          baseVector(baseVector, baseVector + kBaseSizePerBatch * numBatches),
          topValues(topValues, topValues + encoder.elementSize * numBatches) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto embeddedChild = materializer.getEmbeddedChild(this);
      auto breakPoints = materializer.addUnalignedCompressed(this->breakPoints);
      auto baseVector = materializer.addCompressed(this->baseVector);
      auto topValues = materializer.addUnalignedCompressed(this->topValues);
      materializer.addNode(*this, numBatches, parent, child, embeddedChild,
                           breakPoints, baseVector, topValues);
    }
  };
};

// Patching.
// Decision tree node:
//   Patch(normalizedNode)
// Compressed data per chunk:
//   spans: numBatches * lanes packed offset/count integers
//   positions: numEntries lane-local iteration ids
//   exceptions: numEntries values
//   (normalizedNode)
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Patch
    : chunk::NodeBase<Patch> {
  static constexpr SchemeTag kType = SchemeTag::Patch;
  using Super = chunk::NodeBase<Patch>;

  chunk::OffsetType spansOffset;
  chunk::OffsetType positionsOffset;
  chunk::OffsetType exceptionsOffset;

  Patch(unsigned numBatches, chunk::NodeOffsetType parent,
        chunk::NodeOffsetType child, chunk::OffsetType spansOffset,
        chunk::OffsetType positionsOffset, chunk::OffsetType exceptionsOffset)
      : Super(numBatches, parent, child), spansOffset(spansOffset),
        positionsOffset(positionsOffset), exceptionsOffset(exceptionsOffset) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Patch;
    std::vector<patch::Span> spans;
    std::vector<patch::PositionType> positions;
    std::vector<std::byte> exceptions;
    Node(const chunk::Encoder &encoder, unsigned numBatches, NodeLink &&parent,
         const patch::Span *spansPtr, const patch::PositionType *positionsPtr,
         const std::byte *exceptionsPtr)
        : NodeImpl(numBatches, std::move(parent)),
          spans(spansPtr,
                spansPtr + patch::numSpans<TransposedLayout<>>(numBatches)) {
      // TODO: Change here if we use other layouts.
      auto numEntries =
          patch::numEntriesFromSpans<TransposedLayout<>>(spansPtr, numBatches);
      if (numEntries > 0) {
        positions.assign(positionsPtr, positionsPtr + numEntries);
        exceptions.assign(exceptionsPtr,
                          exceptionsPtr + numEntries * encoder.elementSize);
      }
    }
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto spans = materializer.addUnalignedCompressed(this->spans);
      auto positions = materializer.addUnalignedCompressed(this->positions);
      // TODO: exceptions do have alignment requirements.
      auto exceptions = materializer.addUnalignedCompressed(this->exceptions);
      materializer.addNode(*this, numBatches, parent, child, spans, positions,
                           exceptions);
    }
  };
};

// FastLanes RLE. Equivalent to Delta + Dict.
// Decision tree node:
//   RLE(deltasNode, valuesNode)
// Compressed data per chunk:
//   base vector: kBaseSizePerBatch per batch
//   dict break points: numBatches integers
//   (deltasNode)
//   (valuesNode): embedded, may contain fewer batches
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) RLE
    : chunk::EmbeddingNodeBase<RLE> {
  static constexpr SchemeTag kType = SchemeTag::RLE;
  using Super = chunk::EmbeddingNodeBase<RLE>;

  chunk::OffsetType baseVectorOffset;

  RLE(unsigned numBatches, chunk::NodeOffsetType parent,
      chunk::NodeOffsetType child, chunk::NodeOffsetType embeddedChild,
      chunk::OffsetType breakPoints, chunk::OffsetType baseVectorOffset)
      : Super(numBatches, parent, child, embeddedChild, breakPoints),
        baseVectorOffset(baseVectorOffset) {}

  // Independent of bitWidth.
  static constexpr unsigned kBaseSizePerBatch = BaseVectorLayout<>::kSize;

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = RLE;
    std::vector<BreakPointsType> breakPoints;
    std::vector<std::byte> baseVector;
    Node([[maybe_unused]] const chunk::Encoder &encoder, unsigned numBatches,
         NodeLink &&parent, const BreakPointsType *breakPoints,
         const std::byte *baseVector)
        : NodeImpl(numBatches, std::move(parent)),
          breakPoints(breakPoints, breakPoints + numBatches),
          baseVector(baseVector, baseVector + kBaseSizePerBatch * numBatches) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto child = materializer.getChild(this);
      auto embeddedChild = materializer.getEmbeddedChild(this);
      auto breakPoints = materializer.addUnalignedCompressed(this->breakPoints);
      auto baseVector = materializer.addCompressed(this->baseVector);
      materializer.addNode(*this, numBatches, parent, child, embeddedChild,
                           breakPoints, baseVector);
    }
  };
};

// Transpose is an implicit node and does not have its own metadata.
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Transpose
    : chunk::NodeBase<Transpose> {
  static constexpr SchemeTag kType = SchemeTag::Transpose;
};

// Raw data in TransposedLayout.
// Decision tree node:
//   Uncompressed()
// Compressed data per chunk:
//   raw data: chunk.uncompressedSizePerBatch() per batch
// Uncompressed data per batch:
//   chunk.uncompressedSizePerBatch()
struct CASDEC_ALIGNAS(chunk::kMetadataAlignment) Uncompressed
    : chunk::NodeBase<Uncompressed> {
  static constexpr SchemeTag kType = SchemeTag::Uncompressed;
  using Super = chunk::NodeBase<Uncompressed>;

  chunk::OffsetType rawDataOffset;

  Uncompressed(unsigned numBatches, chunk::NodeOffsetType parent,
               chunk::OffsetType rawDataOffset)
      : Super(numBatches, parent, chunk::kInvalidNodeOffset),
        rawDataOffset(rawDataOffset) {}

  struct Node final : chunk::Encoder::NodeImpl<Node> {
    using Base = Uncompressed;
    std::vector<std::byte> rawData;
    Node(const chunk::Encoder &encoder, unsigned numBatches, NodeLink &&parent,
         const std::byte *rawData)
        : NodeImpl(numBatches, std::move(parent)),
          rawData(rawData,
                  rawData + encoder.uncompressedSizePerBatch() * numBatches) {}
    void
    materialize(chunk::Encoder::Materializer &materializer) const override {
      auto parent = materializer.getParent(this);
      auto rawData = materializer.addCompressed(this->rawData);
      materializer.addNode(*this, numBatches, parent, rawData);
    }
  };
};

} // namespace metadata

} // namespace casdec
