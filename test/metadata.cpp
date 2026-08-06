#include "casdec/storage/metadata.hpp"
#include "casdec/util/random.hpp"

#include <gtest/gtest.h>

TEST(test_metadata, codec) {
  constexpr unsigned kElementSize = casdec::CompressionDefaults::kElementSize;
  constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);

  auto baseSize = casdec::metadata::Delta::kBaseSizePerBatch * kNumBatches;
  auto base = casdec::makeRandomIntArray<std::byte>(baseSize);
  auto *delta = encoder.createNode<casdec::metadata::Delta>(
      kNumBatches, encoder.root(), base.get());

  auto deltasSize = encoder.uncompressedSizePerBatch() * kNumBatches;
  auto deltas = casdec::makeRandomIntArray<std::byte>(deltasSize);
  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, delta->getNormalLink(), deltas.get());

  auto raw = encoder.encodeWithPlan();

  struct Decoder : casdec::metadata::Visitor<Decoder, std::monostate> {
    using Super = casdec::metadata::Visitor<Decoder, std::monostate>;

    std::vector<const std::byte *> results;

    Decoder(const std::byte *raw) : Super(raw) {}

    using Super::visit;

    void visit(const casdec::metadata::ALP &cur, std::monostate) {
      results.push_back(extract(cur.scalesOffset));
      results.push_back(extract(cur.breakPointsOffset));
      results.push_back(extract(cur.spansOffset));
      results.push_back(extract(cur.positionsOffset));
      results.push_back(extract(cur.exceptionsOffset));
      visit(child(cur), std::monostate{});
    }

    void visit(const casdec::metadata::BitPacking &cur, std::monostate) {
      results.push_back(extract(cur.batchConfigOffset));
      results.push_back(extract(cur.packedDataOffset));
    }

    void visit([[maybe_unused]] const casdec::metadata::Constant &cur,
               std::monostate) {
      // Constant has no data to extract.
    }

    void visit(const casdec::metadata::Delta &cur, std::monostate) {
      results.push_back(extract(cur.baseVectorOffset));
      visit(child(cur), std::monostate{});
    }

    void visit(const casdec::metadata::Dict &cur, std::monostate) {
      results.push_back(extract(cur.valuesOffset));
      visit(child(cur), std::monostate{});
    }

    void visit(const casdec::metadata::FFOR &cur, std::monostate) {
      results.push_back(extract(cur.baseOffset));
      visit(child(cur), std::monostate{});
    }

    void visit(const casdec::metadata::Frequency &cur, std::monostate) {
      results.push_back(extract(cur.baseVectorOffset));
      results.push_back(extract(cur.topValuesOffset));
      results.push_back(
          reinterpret_cast<const std::byte *>(breakPoints(cur).get()));
      visit(child(cur), std::monostate{});
      visit(embeddedChild(cur), std::monostate{});
    }

    void visit(const casdec::metadata::Patch &cur, std::monostate) {
      results.push_back(extract(cur.spansOffset));
      results.push_back(extract(cur.positionsOffset));
      results.push_back(extract(cur.exceptionsOffset));
      visit(child(cur), std::monostate{});
    }

    void visit(const casdec::metadata::RLE &cur, std::monostate) {
      results.push_back(extract(cur.baseVectorOffset));
      results.push_back(
          reinterpret_cast<const std::byte *>(breakPoints(cur).get()));
      visit(child(cur), std::monostate{});
      visit(embeddedChild(cur), std::monostate{});
    }

    void visit(const casdec::metadata::Transpose &, std::monostate) {
      CASDEC_UNREACHABLE("Transpose does not have its own metadata");
    }

    void visit(const casdec::metadata::Uncompressed &cur, std::monostate) {
      results.push_back(extract(cur.rawDataOffset));
    }
  };

  auto decoder = Decoder(raw.data());
  decoder.visit(decoder.root(), std::monostate{});
  auto *newBase = decoder.results[0];
  auto *newDeltas = decoder.results[1];
  for (unsigned batchId = 0; batchId < kNumBatches; ++batchId) {
    for (unsigned i = 0; i < baseSize; ++i) {
      ASSERT_EQ(base[i], newBase[i]);
    }
    for (unsigned i = 0; i < deltasSize; ++i) {
      ASSERT_EQ(deltas[i], newDeltas[i]);
    }
  }
}
