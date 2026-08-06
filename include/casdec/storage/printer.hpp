#pragma once

#include "casdec/column.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/util/printer.hpp"

namespace casdec {

namespace metadata {

struct Printer : metadata::Visitor<Printer, std::string_view>, IndentedPrinter {
  using Super = metadata::Visitor<Printer, std::string_view>;

  static constexpr unsigned kPreviewSize = 16;

  Printer(const std::byte *raw, std::FILE *out, unsigned level = 0)
      : Super(raw), IndentedPrinter(out, level) {}

  void print(const chunk::NodeHeader &node, std::string_view name = "root") {
    // Pass the label in.
    Super::visit(node, name);
  }

  void preview(std::string_view name, const std::byte *data, unsigned size) {
    printIndentation();
    printPlain("{}(size={}):", name, size);
    constexpr char kHex[] = "0123456789abcdef";
    for (unsigned i = 0; i < std::min(size, kPreviewSize); ++i) {
      printPlain(" {}{}", kHex[std::to_integer<unsigned>(data[i] >> 4)],
                 kHex[std::to_integer<unsigned>(data[i] & std::byte{0xf})]);
    }
    if (size > kPreviewSize) {
      printPlain(" ...");
    }
    println();
  }

  void visit(const metadata::ALP &cur, std::string_view name) {
    println("{}: ALP(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    auto breakPoints = reinterpret_cast<const alp::BreakPointType *>(
        extract(cur.breakPointsOffset));
    auto numEntries = static_cast<unsigned>(breakPoints[cur.numBatches - 1]);
    preview("scales", extract(cur.scalesOffset),
            sizeof(alp::Scale) * cur.numBatches);
    preview("breakPoints", extract(cur.breakPointsOffset),
            sizeof(alp::BreakPointType) * cur.numBatches);
    preview("spans", extract(cur.spansOffset),
            sizeof(alp::Span) * alp::numSpans<TransposedLayout<>>(
                                    cur.numBatches));
    preview("positions", extract(cur.positionsOffset),
            sizeof(alp::PositionType) * numEntries);
    preview("exceptions", extract(cur.exceptionsOffset),
            sizeof(alp::ExceptionType) * numEntries);
    print(child(cur), "fixed");
  }

  void visit(const metadata::BitPacking &cur, std::string_view name) {
    println("{}: BitPacking(numBatches={}, maxPackedWidth={})", name,
            static_cast<unsigned>(cur.numBatches),
            static_cast<unsigned>(cur.maxPackedWidth));
    auto _ = indent();
    preview("batchConfig", extract(cur.batchConfigOffset),
            sizeof(bitpack::BatchConfig) * cur.numBatches);
    auto batchConfig = std::span(reinterpret_cast<const bitpack::BatchConfig *>(
                                     extract(cur.batchConfigOffset)),
                                 cur.numBatches);
    auto numLines = bitpack::numTotalLines(batchConfig);
    preview("input", extract(cur.packedDataOffset),
            cur.compressedSize(numLines));
  }

  void visit(const metadata::Constant &cur, std::string_view name) {
    println("{}: Constant(numBatches={}, value={})", name,
            static_cast<unsigned>(cur.numBatches), cur.value);
  }

  void visit(const metadata::Delta &cur, std::string_view name) {
    println("{}: Delta(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    preview("base", extract(cur.baseVectorOffset),
            cur.kBaseSizePerBatch * cur.numBatches);
    print(child(cur), "deltas");
  }

  void visit(const metadata::Dict &cur, std::string_view name) {
    println("{}: Dict(numBatches={}, length={})", name,
            static_cast<unsigned>(cur.numBatches), cur.length);
    auto _ = indent();
    preview("values", extract(cur.valuesOffset), elementSize() * cur.length);
    print(child(cur), "indices");
  }

  void visit(const metadata::FFOR &cur, std::string_view name) {
    println("{}: FFOR(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    preview("base", extract(cur.baseOffset), elementSize() * cur.numBatches);
    print(child(cur), "deltas");
  }

  void visit(const metadata::Frequency &cur, std::string_view name) {
    println("{}: Frequency(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    auto breakPoints = this->breakPoints(cur);
    preview("breakPoints",
            reinterpret_cast<const std::byte *>(breakPoints.get()),
            cur.breakPointsSizePerChunkUnaligned(cur.numBatches));
    preview("base", extract(cur.baseVectorOffset),
            metadata::Frequency::kBaseSizePerBatch * cur.numBatches);
    preview("top", extract(cur.topValuesOffset),
            elementSize() * cur.numBatches);
    print(child(cur), "bitmap");
    print(embeddedChild(cur), "exceptions");
  }

  void visit(const metadata::Patch &cur, std::string_view name) {
    println("{}: Patch(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    auto *spansPtr =
        reinterpret_cast<const patch::Span *>(extract(cur.spansOffset));
    // TODO: Change here if we use other layouts.
    auto numEntries = patch::numEntriesFromSpans<TransposedLayout<>>(
        spansPtr, cur.numBatches);
    preview("spans", extract(cur.spansOffset),
            sizeof(patch::Span) *
                patch::numSpans<TransposedLayout<>>(cur.numBatches));
    preview("positions", extract(cur.positionsOffset),
            sizeof(patch::PositionType) * numEntries);
    preview("exceptions", extract(cur.exceptionsOffset),
            elementSize() * numEntries);
    print(child(cur), "normalized");
  }

  void visit(const metadata::RLE &cur, std::string_view name) {
    println("{}: RLE(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    auto breakPoints = this->breakPoints(cur);
    preview("breakPoints",
            reinterpret_cast<const std::byte *>(breakPoints.get()),
            cur.breakPointsSizePerChunkUnaligned(cur.numBatches));
    preview("base", extract(cur.baseVectorOffset),
            metadata::RLE::kBaseSizePerBatch * cur.numBatches);
    print(child(cur), "deltas");
    print(embeddedChild(cur), "values");
  }

  void visit(const metadata::Transpose &, std::string_view) {
    CASDEC_UNREACHABLE("Transpose does not have its own metadata");
  }

  void visit(const metadata::Uncompressed &cur, std::string_view name) {
    println("{}: Uncompressed(numBatches={})", name,
            static_cast<unsigned>(cur.numBatches));
    auto _ = indent();
    preview("input", extract(cur.rawDataOffset),
            chunkHeader().uncompressedSizePerBatch() * cur.numBatches);
  }

  void printAll() {
    print(root());
    if (chunkHeader().withPlan) {
      chunkMetadata().plan.dump(out, level);
    }
  }
};

} // namespace metadata

namespace column {

struct Printer : Decoder, IndentedPrinter {
  using Super = Decoder;

  const Column column;
  const size_t size;

  Printer(std::span<const std::byte> raw, std::FILE *out, int level = 0)
      : Super(raw.data()), IndentedPrinter(out, level),
        column(Column::fromHeader(raw.data())), size(raw.size()) {}

  void print(size_t maxChunks = std::numeric_limits<size_t>::max()) {
    println("Column(size={})", size);
    for (unsigned i = 0; i < std::min(column.numChunks, maxChunks); ++i) {
      auto *chunk = getChunk(i);
      auto chunkBegin = chunk - raw;
      auto chunkEnd = i + 1 < column.numChunks ? (getChunk(i + 1) - raw) : size;
      auto chunkSize = chunkEnd - chunkBegin;
      println("Chunk(index={}, size={}, begin={}, end={})", i, chunkSize,
              chunkBegin, chunkEnd);
      auto _ = indent();
      auto printer = metadata::Printer(chunk, out, level);
      printer.printAll();
    }
    if (column.numChunks > maxChunks) {
      println("... ({} chunks more)", column.numChunks - maxChunks);
    }
  }
};

} // namespace column

} // namespace casdec
