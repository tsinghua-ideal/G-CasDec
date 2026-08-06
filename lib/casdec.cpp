#include <algorithm>
#include <array>
#include <limits>
#include <optional>

#include <spdlog/spdlog.h>

#include "casdec/casdec.hpp"
#include "casdec/column.hpp"
#include "casdec/plan/compile.hpp"
#include "casdec/scheme/alp/compress.hpp"
#include "casdec/scheme/bitpack/compress.hpp"
#include "casdec/scheme/constant/compress.hpp"
#include "casdec/scheme/delta/compress.hpp"
#include "casdec/scheme/dict/compress.hpp"
#include "casdec/scheme/ffor/compress.hpp"
#include "casdec/scheme/frequency/compress.hpp"
#include "casdec/scheme/patch/compress.hpp"
#include "casdec/scheme/rle/compress.hpp"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/util/statistics.hpp"

namespace casdec {

namespace fallback {

namespace {

struct CompressionConfig {
  // The largest bit width that this compression path may emit.
  unsigned maxBitPackingWidth;
  // The ALP scale selection state, if applicable.
  std::optional<alp::fallback::ScaleSelectionState> alpScaleSelectionState;
};

struct CompressCascadingContinuation {
  // Configuration for compression.
  const CompressionConfig *config;
  // All the predecessors.
  chunk::Encoder encoder;
  // The rest batches.
  unsigned numBatches;
  // The link to the parent node.
  chunk::Encoder::Link parent;
  // The rest to be compressed.
  CompressionResultType uncompressed;

  static CompressCascadingContinuation terminal(const CompressionConfig *config,
                                                chunk::Encoder &&encoder) {
    return {
        config, std::move(encoder), {}, chunk::Encoder::Link::empty(), {},
    };
  }

  static CompressCascadingContinuation
  intermediate(const CompressionConfig *config, chunk::Encoder &&encoder,
               unsigned numBatches, chunk::Encoder::Link &&parent,
               CompressionResultType &&uncompressed) {
    return {
        config,
        std::move(encoder),
        numBatches,
        std::move(parent),
        std::move(uncompressed),
    };
  }

  // Whether the continuation is valid.
  explicit operator bool() const { return parent.isEmpty(); }
};

CompressCascadingContinuation
doCompressChunkUncompressed(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  encoder.createNode<metadata::Uncompressed>(numBatches, std::move(parent),
                                             uncompressed.data());
  return CompressCascadingContinuation::terminal(config, std::move(encoder));
}

std::optional<CompressCascadingContinuation>
compressChunkUncompressed(CompressCascadingContinuation cont) {
  return doCompressChunkUncompressed(std::move(cont));
}

std::optional<std::vector<bitpack::BatchConfig>>
tryCompressChunkBitPacking(const CompressCascadingContinuation &cont) {
  const auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto batchConfigs = std::vector<bitpack::BatchConfig>(numBatches);
  auto success = bitpack::fallback::tryCompressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      batchConfigs.data(), numBatches, config->maxBitPackingWidth);
  if (!success) {
    return std::nullopt;
  }
  return batchConfigs;
}

CompressCascadingContinuation
doCompressChunkBitPacking(CompressCascadingContinuation cont,
                          const bitpack::BatchConfig *batchConfigsPtr) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto batchConfigs = std::span(batchConfigsPtr, numBatches);
  std::vector<bitpack::WordType> compressed(
      bitpack::Layout<0, Layout>::words(bitpack::numTotalLines(batchConfigs)));
  bitpack::fallback::compressBatched(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      compressed.data(), batchConfigsPtr, numBatches);
  encoder.createNode<metadata::BitPacking>(numBatches, std::move(parent),
                                           batchConfigsPtr, compressed.data());
  return CompressCascadingContinuation::terminal(config, std::move(encoder));
}

// This performs bit-packing compression asserting that it is worthwhile.
std::optional<CompressCascadingContinuation>
compressChunkBitPacking(CompressCascadingContinuation cont) {
  auto compRes = tryCompressChunkBitPacking(cont);
  if (!compRes) {
    spdlog::error(
        "compressChunkBitPacking called when bit-packing is not worthwhile");
    return std::nullopt;
  }
  const auto &batchConfigs = *compRes;
  return doCompressChunkBitPacking(std::move(cont), batchConfigs.data());
}

std::pair<bool, constant::ConstantValueType>
tryCompressChunkConstant(const CompressCascadingContinuation &cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  constant::ConstantValueType constantValue = 0;
  bool success = constant::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      &constantValue, numBatches);
  return {success, constantValue};
}

CompressCascadingContinuation
doCompressChunkConstant(CompressCascadingContinuation cont,
                        constant::ConstantValueType constantValue) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  encoder.createNode<metadata::Constant>(numBatches, std::move(parent),
                                         constantValue);
  return CompressCascadingContinuation::terminal(config, std::move(encoder));
}

// This performs constant compression asserting that the whole chunk is
// constant.
std::optional<CompressCascadingContinuation>
compressChunkConstant(CompressCascadingContinuation cont) {
  auto [success, constantValue] = tryCompressChunkConstant(cont);
  if (!success) {
    spdlog::error("compressChunkConstant called when constant compression is "
                  "not applicable");
    return std::nullopt;
  }
  return doCompressChunkConstant(std::move(cont), constantValue);
}

// This is the last level of the cascade. Choose among BitPacking, Constant and
// Uncompressed.
std::optional<CompressCascadingContinuation>
tryCompressChunkTerminal(const std::set<SchemeTag> *pool,
                         CompressCascadingContinuation cont) {
  // First, try constant. That is the best.
  if (!pool || pool->contains(SchemeTag::Constant)) {
    auto [canConstant, constantValue] = tryCompressChunkConstant(cont);
    if (canConstant) {
      return doCompressChunkConstant(std::move(cont), constantValue);
    }
  }

  // Otherwise, try bit-packing.
  if (!pool || pool->contains(SchemeTag::BitPacking)) {
    auto compRes = tryCompressChunkBitPacking(cont);
    if (compRes) {
      const auto &batchConfigs = *compRes;
      return doCompressChunkBitPacking(std::move(cont), batchConfigs.data());
    }
  }

  // We can only use uncompressed.
  if (!pool || pool->contains(SchemeTag::Uncompressed)) {
    return doCompressChunkUncompressed(std::move(cont));
  }

  return std::nullopt;
}

CompressCascadingContinuation
doCompressChunkTerminal(const std::set<SchemeTag> *pool,
                        CompressCascadingContinuation cont) {
  if (auto result = tryCompressChunkTerminal(pool, std::move(cont))) {
    return std::move(*result);
  }
  throw std::runtime_error(
      "No applicable terminal compression scheme found in the given pool");
}

std::optional<CompressCascadingContinuation>
compressChunkALP(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  assert(encoder.elementSize == 4);
  if (!parent.isSentinel()) {
    throw std::runtime_error("ALP compression is only valid at the root");
  }
  using Layout = TransposedLayout<>;

  auto fixedPoint = CompressionResultType(Layout::kSize * numBatches);
  std::vector<alp::BreakPointType> breakPoints;
  std::vector<alp::Scale> scales;
  std::vector<alp::Span> spans;
  std::vector<alp::PositionType> positions;
  std::vector<alp::ExceptionType> exceptions;
  alp::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      reinterpret_cast<Layout::DType *>(fixedPoint.data()), breakPoints, scales,
      spans, positions, exceptions, numBatches,
      config->alpScaleSelectionState ? &*config->alpScaleSelectionState
                                     : nullptr);

  auto *alp = encoder.createNode<metadata::ALP>(
      numBatches, std::move(parent), std::span<const alp::Scale>(scales),
      std::span<const alp::BreakPointType>(breakPoints),
      std::span<const alp::Span>(spans),
      std::span<const alp::PositionType>(positions),
      std::span<const alp::ExceptionType>(exceptions));

  return CompressCascadingContinuation::intermediate(
      config, std::move(encoder), numBatches, alp->getNormalLink(),
      std::move(fixedPoint));
}

std::optional<CompressCascadingContinuation>
compressChunkDelta(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto base = std::vector<Layout::DType>(Layout::kNumLanes * numBatches);
  auto deltas = CompressionResultType(Layout::kSize * numBatches);
  delta::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()), base.data(),
      reinterpret_cast<Layout::DType *>(deltas.data()), numBatches);
  auto *delta = encoder.createNode<metadata::Delta>(
      numBatches, std::move(parent),
      reinterpret_cast<const std::byte *>(base.data()));

  return CompressCascadingContinuation::intermediate(
      config, std::move(encoder), numBatches, delta->getNormalLink(),
      std::move(deltas));
}

std::optional<CompressCascadingContinuation>
compressChunkDict(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto indices = CompressionResultType(Layout::kSize * numBatches);
  auto values = std::vector<typename Layout::DType>();
  bool success = dict::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      reinterpret_cast<Layout::DType *>(indices.data()), values, numBatches);
  if (!success) {
    return std::nullopt;
  }
  auto *dict = encoder.createNode<metadata::Dict>(
      numBatches, std::move(parent),
      reinterpret_cast<const std::byte *>(values.data()), values.size());

  return CompressCascadingContinuation::intermediate(
      config, std::move(encoder), numBatches, dict->getNormalLink(),
      std::move(indices));
}

std::optional<CompressCascadingContinuation>
compressChunkFFOR(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto base = std::vector<Layout::DType>(numBatches);
  auto deltas = CompressionResultType(Layout::kSize * numBatches);
  ffor::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()), base.data(),
      reinterpret_cast<Layout::DType *>(deltas.data()), numBatches);
  auto *ffor = encoder.createNode<metadata::FFOR>(
      numBatches, std::move(parent),
      reinterpret_cast<const std::byte *>(base.data()));

  return CompressCascadingContinuation::intermediate(
      config, std::move(encoder), numBatches, ffor->getNormalLink(),
      std::move(deltas));
}

std::optional<CompressCascadingContinuation>
compressChunkFrequency(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto base = std::vector<Layout::DType>(Layout::kNumLanes * numBatches);
  auto bitmap = CompressionResultType(Layout::kSize * numBatches);
  auto top = std::vector<typename Layout::DType>(numBatches);
  auto breakPoints = std::vector<BreakPointsType>(numBatches);
  std::vector<typename Layout::DType> tempExceptions;

  frequency::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()), base.data(),
      reinterpret_cast<Layout::DType *>(bitmap.data()), top.data(),
      breakPoints.data(), tempExceptions, numBatches);

  auto exceptions = CompressionResultType(
      reinterpret_cast<const std::byte *>(tempExceptions.data()),
      reinterpret_cast<const std::byte *>(tempExceptions.data() +
                                          tempExceptions.size()));
  tempExceptions.clear();
  unsigned numExceptionsChunkBatches = exceptions.size() / Layout::kSize;

  auto *freq = encoder.createNode<metadata::Frequency>(
      numBatches, std::move(parent), breakPoints.data(),
      reinterpret_cast<const std::byte *>(base.data()),
      reinterpret_cast<const std::byte *>(top.data()));

  return CompressCascadingContinuation::intermediate(
      config,
      doCompressChunkTerminal(nullptr,
                              {
                                  config,
                                  std::move(encoder),
                                  numBatches,
                                  freq->getNormalLink(),
                                  std::move(bitmap),
                              })
          .encoder,
      numExceptionsChunkBatches, freq->getEmbeddedLink(),
      std::move(exceptions));
}

std::optional<CompressCascadingContinuation>
compressChunkPatch(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto normalized = CompressionResultType(Layout::kSize * numBatches);
  auto spans = std::vector<patch::Span>(patch::numSpans<Layout>(numBatches));
  std::vector<patch::PositionType> positions;
  std::vector<typename Layout::DType> exceptions;
  patch::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()),
      reinterpret_cast<Layout::DType *>(normalized.data()), spans.data(),
      positions, exceptions, numBatches);
  assert(positions.size() == exceptions.size());

  auto *patch = encoder.createNode<metadata::Patch>(
      numBatches, std::move(parent), spans.data(), positions.data(),
      reinterpret_cast<const std::byte *>(exceptions.data()));

  return CompressCascadingContinuation::intermediate(
      config, std::move(encoder), numBatches, patch->getNormalLink(),
      std::move(normalized));
}

std::optional<CompressCascadingContinuation>
compressChunkRLE(CompressCascadingContinuation cont) {
  auto &[config, encoder, numBatches, parent, uncompressed] = cont;
  // For now, hardcode the element size.
  assert(encoder.elementSize == 4);
  using Layout = TransposedLayout<>;

  auto base = std::vector<Layout::DType>(Layout::kNumLanes * numBatches);
  auto tempDeltas = CompressionResultType(Layout::kSize * numBatches);
  auto breakPoints = std::vector<BreakPointsType>(numBatches);
  std::vector<typename Layout::DType> tempValues;

  rle::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed.data()), base.data(),
      reinterpret_cast<Layout::DType *>(tempDeltas.data()), breakPoints.data(),
      tempValues, numBatches);

  auto values = CompressionResultType(
      reinterpret_cast<const std::byte *>(tempValues.data()),
      reinterpret_cast<const std::byte *>(tempValues.data() +
                                          tempValues.size()));
  tempValues.clear();
  unsigned numValuesChunkBatches = values.size() / Layout::kSize;

  auto *rle = encoder.createNode<metadata::RLE>(
      numBatches, std::move(parent), breakPoints.data(),
      reinterpret_cast<const std::byte *>(base.data()));

  return CompressCascadingContinuation::intermediate(
      config,
      doCompressChunkTerminal(nullptr,
                              {
                                  config,
                                  std::move(encoder),
                                  numBatches,
                                  rle->getNormalLink(),
                                  std::move(tempDeltas),
                              })
          .encoder,
      numValuesChunkBatches, rle->getEmbeddedLink(), std::move(values));
}

std::optional<CompressCascadingContinuation>
compressChunkTranspose(CompressCascadingContinuation) {
  throw std::logic_error("Transpose compression is an implicit scheme!");
}

using CascadingCompressor =
    std::optional<CompressCascadingContinuation>(CompressCascadingContinuation);

// This has to correspond to the order in SchemeTag.
constexpr CascadingCompressor *kCascadingCompressors[] = {
    compressChunkBitPacking,   compressChunkConstant, compressChunkDelta,
    compressChunkDict,         compressChunkFFOR,     compressChunkFrequency,
    compressChunkPatch,        compressChunkRLE,      compressChunkTranspose,
    compressChunkUncompressed, compressChunkALP,
};
static_assert(std::size(kCascadingCompressors) == kSchemeListSize,
              "kCascadingCompressors size must match Scheme count");

constexpr CascadingCompressor *getSchemeCompressor(SchemeTag scheme) {
  return kCascadingCompressors[static_cast<int>(scheme)];
}

// The intermediate compressors that can be used in the middle of a cascade.
constexpr SchemeTag kIntermediateSchemes[] = {
    SchemeTag::Delta,     SchemeTag::Dict,  SchemeTag::FFOR,
    SchemeTag::Frequency, SchemeTag::Patch, SchemeTag::RLE,
};

void countChosenChunkStatistics(const chunk::Encoder &encoder) {
  ++statistics::numChunks;
  statistics::numBatches += encoder.rootNumBatches;
  for (const auto &nodePtr : encoder.getNodes()) {
    const auto *node = nodePtr.get();

    statistics::countScheme(node->getType());

    if (auto *bitpackNode =
            dynamic_cast<const metadata::BitPacking::Node *>(node)) {
      const auto &batchConfig = bitpackNode->batchConfig;
      for (unsigned batchId = 0; batchId < bitpackNode->numBatches; ++batchId) {
        const auto &config = batchConfig[batchId].config;
        ++statistics::numBitPackingBatches;
        if (config.isSigned) {
          ++statistics::numBitPackingBatchesSigned;
        }
        auto packedWidth = config.packedWidth;
        ++statistics::numBitPackingBitWidth[packedWidth];
      }
    } else if (auto *dictNode =
                   dynamic_cast<const metadata::Dict::Node *>(node)) {
      statistics::numDictLength += dictNode->length;
    }
  }
}

constexpr unsigned kNumBufferBuckets = plan::kOutputBufferIndex;
constexpr unsigned kBufferOutlierMajorityPercentageDefault = 70;
inline unsigned bufferOutlierMajorityPercentage() {
  static unsigned percentage = [] {
    auto *env = std::getenv("CASDEC_BUFFER_OUTLIER_MAJORITY_PERCENTAGE");
    auto value = env ? static_cast<unsigned>(std::atoi(env))
                     : kBufferOutlierMajorityPercentageDefault;
    if (value == 0 || value > 100) {
      spdlog::warn("Invalid CASDEC_BUFFER_OUTLIER_MAJORITY_PERCENTAGE value "
                   "{}, using default {}",
                   value, kBufferOutlierMajorityPercentageDefault);
      value = kBufferOutlierMajorityPercentageDefault;
    }
    return value;
  }();
  return percentage;
}

// A data structure to keep track of the Pareto frontier encodings for the
// chunk. An encoding can be good in terms of
//   - compressed size (score here), or
//   - number of buffers (the more, the slower).
// Invariant:
//   if i < j and candidates[i] and candidates[j] are neither nullopt, then
//   candidates[i]->score > candidates[j]->score.
class CascadeAccumulator {
public:
  // A candidate encoding for a chunk.
  class Candidate {
    friend class CascadeAccumulator;

    // The encoded data.
    chunk::Encoder encoder;
    // The actual size of the compressed chunk.
    size_t size;
    // The penalized score of the compressed chunk. This is what we use to
    // compare candidates. It may be different from the actual size due to
    // heuristics.
    size_t score;
    // The number of SMEM buffers required to decompress the chunk.
    unsigned numBuffers;

    static constexpr unsigned kDictPenaltyThreshold = 128u;
    static constexpr size_t kDictPenaltyNumerator = 10;
    static constexpr size_t kPatchPenaltyNumerator = 0;
    static constexpr size_t kPenaltyDenominator = 100;

    static size_t penaltyNumerator(const chunk::Encoder &encoder) {
      size_t result = 0;
      for (const auto &nodePtr : encoder.getNodes()) {
        const auto *node = nodePtr.get();
        if (auto *dictNode = dynamic_cast<const metadata::Dict::Node *>(node);
            dictNode && dictNode->length > kDictPenaltyThreshold) {
          result = std::max(result, kDictPenaltyNumerator);
        } else if (dynamic_cast<const metadata::Patch::Node *>(node)) {
          result = std::max(result, kPatchPenaltyNumerator);
        }
      }
      return result;
    }

    Candidate(chunk::Encoder &&encoder, size_t size, size_t score,
              unsigned numBuffers)
        : encoder(std::move(encoder)), size(size), score(score),
          numBuffers(numBuffers) {}

  public:
    static std::optional<Candidate> create(chunk::Encoder encoder) {
      auto plan = plan::speculativelyCompile(encoder);
      if (!plan) {
        return std::nullopt;
      }
      unsigned numBuffers = plan->numBuffers;
      size_t size = encoder.size();
      size_t score =
          size + size * penaltyNumerator(encoder) / kPenaltyDenominator;
      return Candidate(std::move(encoder), size, score, numBuffers);
    }

    // Assume that they have same number of buffers, prefer the one with smaller
    // score. There are other tie breakers.
    bool isMoreCompressedThan(const Candidate &other) const {
      assert(numBuffers == other.numBuffers);
      if (score != other.score) {
        return score < other.score;
      }
      if (size != other.size) {
        return size < other.size;
      }
      return encoder.numNodes() < other.encoder.numNodes();
    }

    CompressionResultType takeAndMaterialize() {
      countChosenChunkStatistics(encoder);
      auto result = encoder.encodeWithPlan();
      return result;
    }
  };

private:
  std::array<std::optional<Candidate>, kNumBufferBuckets> candidates;

  // Prune the candidates below the Pareto frontier.
  void pruneDominated() {
    auto bestScoreUpTo = std::numeric_limits<size_t>::max();
    for (auto &candidate : candidates) {
      if (!candidate.has_value()) {
        continue;
      }
      if (candidate->score >= bestScoreUpTo) {
        candidate.reset();
        continue;
      }
      bestScoreUpTo = candidate->score;
    }
  }

  CompressionResultType take(unsigned numBuffers) {
    auto result = candidates.at(numBuffers).value().takeAndMaterialize();
    for (auto &candidate : candidates) {
      candidate.reset();
    }
    return result;
  }

public:
  // Accumulate.
  void operator()(chunk::Encoder encoder) {
    auto candidate = Candidate::create(std::move(encoder));
    if (!candidate) {
      return;
    }
    auto &slot = candidates.at(candidate->numBuffers);
    if (!slot.has_value() || candidate->isMoreCompressedThan(*slot)) {
      slot.emplace(std::move(*candidate));
      pruneDominated();
    }
  }

  // For backtracking. Find the greatest score.
  bool canPrune(size_t lowerBoundSize) const {
    for (const auto &candidate : candidates) {
      if (candidate.has_value()) {
        return candidate->score < lowerBoundSize;
      }
    }
    return false;
  }

  // Find the least score.
  const Candidate &best() const {
    for (const auto &candidate : candidates | std::views::reverse) {
      if (candidate.has_value()) {
        return *candidate;
      }
    }
    throw std::logic_error("No candidates available");
  }

  unsigned bestNumBuffers() const { return best().numBuffers; }

  std::optional<unsigned> bestAtMost(unsigned maxNumBuffers) const {
    auto i = std::min<unsigned>(maxNumBuffers, candidates.size() - 1);
    while (true) {
      if (candidates.at(i).has_value()) {
        return static_cast<unsigned>(i);
      }
      if (i == 0) {
        break;
      }
      --i;
    }
    return std::nullopt;
  }

  struct Selection {
    unsigned originalNumBuffers;
    unsigned selectedNumBuffers;
    size_t originalSize;
    size_t selectedSize;

  public:
    bool replaced() const { return selectedNumBuffers != originalNumBuffers; }
    long sizeIncrement() const {
      return static_cast<long>(selectedSize) - static_cast<long>(originalSize);
    }
  };

  Selection select(unsigned maxNumBuffers) const {
    const auto &original = best();
    auto selectedNumBuffers = original.numBuffers;
    if (original.numBuffers > maxNumBuffers) {
      if (auto fallback = bestAtMost(maxNumBuffers)) {
        selectedNumBuffers = *fallback;
      }
    }
    const auto &selected = candidates.at(selectedNumBuffers).value();
    return {
        .originalNumBuffers = original.numBuffers,
        .selectedNumBuffers = selected.numBuffers,
        .originalSize = original.size,
        .selectedSize = selected.size,
    };
  }

  CompressionResultType takeBest() { return take(bestNumBuffers()); }

  CompressionResultType takeSelection(Selection selection) {
    return take(selection.selectedNumBuffers);
  }
};

chunk::Encoder compressChunkWithCascade(const std::set<SchemeTag> &pool,
                                        CompressCascadingContinuation cont,
                                        std::span<const SchemeTag> cascade,
                                        bool compressTerminal = false) {
  for (auto scheme : cascade) {
    if (!pool.contains(scheme)) {
      spdlog::error("Scheme {} is not allowed in the given pool",
                    getSchemeName(scheme));
      throw std::runtime_error("Cascaded compression failed");
    }
    if (!cont) {
      throw std::logic_error(
          "Cascade continuation is no longer valid before finishing.");
    }
    auto nextContOpt = (*getSchemeCompressor(scheme))(std::move(cont));
    if (!nextContOpt.has_value()) {
      spdlog::error("Cascaded compression failed at given scheme {}",
                    getSchemeName(scheme));
      throw std::runtime_error("Cascaded compression failed");
    }
    cont = std::move(nextContOpt.value());
  }
  if (cont) {
    if (compressTerminal) {
      cont = doCompressChunkTerminal(&pool, std::move(cont));
    } else {
      spdlog::warn("Cascade did not finish compressing all data. Applying "
                   "uncompressed fallback at the end.");
      cont = doCompressChunkUncompressed(std::move(cont));
    }
  }
  return std::move(cont.encoder);
}

CascadeAccumulator
compressChunkNonCascading(const std::set<SchemeTag> &pool,
                          CompressCascadingContinuation cont) {
  CascadeAccumulator acc;
  // First consider all intermediate schemes followed by Uncompressed.
  for (auto intermediate : kIntermediateSchemes) {
    if (!pool.contains(intermediate) ||
        !pool.contains(SchemeTag::Uncompressed)) {
      continue;
    }
    auto cascade = {intermediate, SchemeTag::Uncompressed};
    acc(compressChunkWithCascade(pool, cont, cascade));
  }
  // Then consider all terminal schemes.
  acc(doCompressChunkTerminal(&pool, std::move(cont)).encoder);
  return acc;
}

CascadeAccumulator
compressChunkFastLanesCpuTrees(const std::set<SchemeTag> &pool,
                               CompressCascadingContinuation cont) {
  CascadeAccumulator acc;
  using enum SchemeTag;

  std::vector<std::vector<SchemeTag>> cascades = {
      {},
      {Delta, FFOR},
      {Dict, FFOR},
      {Dict, Patch, FFOR},
      {FFOR},
      {Frequency, Uncompressed},
      {Patch, FFOR},
      {RLE, Uncompressed},
  };

  for (const auto &cascade : cascades) {
    acc(compressChunkWithCascade(pool, cont, cascade,
                                 /*compressTerminal=*/true));
  }

  return acc;
}

bool ablationNoVarlenCompression() {
  static bool enabled = [] {
    auto *env = std::getenv("CASDEC_ABLATION_NO_VARLEN_COMPRESSION");
    return env && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

constexpr std::array kFloat32DisabledChildSchemes = {
    SchemeTag::Frequency, SchemeTag::RLE, SchemeTag::Dict, SchemeTag::Patch};

void restrictFloat32ChildPool(std::set<SchemeTag> &pool) {
  for (auto scheme : kFloat32DisabledChildSchemes) {
    pool.erase(scheme);
  }
}

void compressChunkCascading(const std::set<SchemeTag> &pool,
                            std::vector<SchemeTag> cascade,
                            CompressCascadingContinuation cont,
                            CascadeAccumulator &acc, size_t remainingDepth) {
  if (remainingDepth == 0) {
    assert(!cont && "Cascade continuation should be invalid at depth 0");
    acc(std::move(cont.encoder));
    return;
  }
  assert(cont && "Cascade continuation is invalid");

  // Backtrack if this partial encoder cannot improve any buffer bucket.
  if (acc.canPrune(cont.encoder.size())) {
    return;
  }

  if (ablationNoVarlenCompression() && !cascade.empty() &&
      (cascade.back() == SchemeTag::RLE ||
       cascade.back() == SchemeTag::Frequency)) {
    // Ablation: let's see what if we disable compressing variable-length data.
    acc(doCompressChunkUncompressed(std::move(cont)).encoder);
    return;
  }

  if (remainingDepth == 1) {
    // Only terminal schemes are allowed. This is a kind of pruning.
    acc(doCompressChunkTerminal(&pool, std::move(cont)).encoder);
    return;
  }

  // First consider all terminal schemes.
  acc(doCompressChunkTerminal(&pool, cont).encoder);

  if (cont.numBatches == 0) {
    // This has been handled by constant scheme above.
    return;
  }

  // Consider all intermediate schemes.
  for (auto scheme : kIntermediateSchemes) {
    if (!pool.contains(scheme)) {
      continue;
    }

    // First apply all canonicalization patterns to skip redundant cascades.
#define CASDEC_CASCADE_CANONICALIZER_ITEM(match, ...)                          \
  if (scheme == SchemeTag::match) {                                            \
    using enum SchemeTag;                                                      \
    constexpr SchemeTag kRest[] = {__VA_ARGS__};                               \
    constexpr auto kRestSize = std::ranges::size(kRest);                       \
    auto against =                                                             \
        cascade | std::views::reverse | std::views::take(kRestSize);           \
    if (std::ranges::equal(against, kRest)) {                                  \
      continue;                                                                \
    }                                                                          \
  }
    CASDEC_CASCADE_CANONICALIZER_LIST
#undef CASDEC_CASCADE_CANONICALIZER_ITEM
    auto nextContOpt = (*getSchemeCompressor(scheme))(cont);
    if (!nextContOpt.has_value()) {
      // This failed.
      continue;
    }
    auto &nextCont = *nextContOpt;
    assert(nextCont &&
           "Intermediate scheme should not exhaust the continuation");
    auto nextCascade = cascade;
    nextCascade.push_back(scheme);
    compressChunkCascading(pool, std::move(nextCascade), std::move(nextCont),
                           acc, remainingDepth - 1);
  }
}

CascadeAccumulator
compressChunkCandidates(const CompressionConfig *config,
                        const std::byte *uncompressed, unsigned elementSize,
                        unsigned numBatches,
                        const CascadingCompressionOptions &cascadingOptions,
                        LogicalType logicalType) {
  // For now, hardcode the element size.
  assert(elementSize == 4);
  using Layout = TransposedLayout<>;

  auto cont = CompressCascadingContinuation{
      config,
      chunk::Encoder(elementSize, numBatches),
      numBatches,
      chunk::Encoder::root(),
      CompressionResultType(uncompressed,
                            uncompressed + Layout::kSize * numBatches),
  };

  auto pool = cascadingOptions.getPool();

  if (logicalType == LogicalType::Float32) {
    if (!pool.contains(SchemeTag::ALP)) {
      throw std::runtime_error(
          "float32 compression requires ALP to be allowed");
    }
    if (cascadingOptions.isCustom()) {
      const auto &cascade = cascadingOptions.asCustom().cascade;
      if (cascade.empty() || cascade.front() != SchemeTag::ALP) {
        throw std::runtime_error(
            "float32 custom compression must start with ALP");
      }
      auto rest = std::span(cascade).subspan(1);
      if (std::ranges::find(rest, SchemeTag::ALP) != std::ranges::end(rest)) {
        throw std::runtime_error("ALP can only appear as the root scheme");
      }
      auto alpCont = compressChunkALP(std::move(cont)).value();
      auto childPool = pool;
      childPool.erase(SchemeTag::ALP);
      restrictFloat32ChildPool(childPool);
      CascadeAccumulator acc;
      acc(compressChunkWithCascade(childPool, std::move(alpCont), rest));
      return acc;
    }

    auto alpCont = compressChunkALP(std::move(cont)).value();
    auto childPool = pool;
    childPool.erase(SchemeTag::ALP);
    restrictFloat32ChildPool(childPool);
    if (cascadingOptions.isNonCascading()) {
      return compressChunkNonCascading(childPool, std::move(alpCont));
    }
    assert(cascadingOptions.isCascading());
    auto maxDepth = cascadingOptions.asCascading().maxDepth;
    if (maxDepth < 2) {
      throw std::runtime_error(
          "float32 ALP compression requires max depth >= 2");
    }
    CascadeAccumulator acc;
    compressChunkCascading(childPool, {SchemeTag::ALP}, std::move(alpCont), acc,
                           maxDepth - 1);
    return acc;
  }

  if (cascadingOptions.isCustom()) {
    const auto &cascade = cascadingOptions.asCustom().cascade;
    if (std::ranges::find(cascade, SchemeTag::ALP) !=
        std::ranges::end(cascade)) {
      throw std::runtime_error("ALP compression requires float32 input");
    }
    CascadeAccumulator acc;
    acc(compressChunkWithCascade(pool, std::move(cont), cascade));
    return acc;
  }
  if (cascadingOptions.isNonCascading()) {
    return compressChunkNonCascading(pool, std::move(cont));
  }
  if (cascadingOptions.isFastLanesCpuTrees()) {
    return compressChunkFastLanesCpuTrees(pool, std::move(cont));
  }
  assert(cascadingOptions.isCascading());
  auto maxDepth = cascadingOptions.asCascading().maxDepth;

  CascadeAccumulator acc;
  compressChunkCascading(pool, {}, std::move(cont), acc, maxDepth);
  return acc;
}

unsigned
chooseBufferLimit(std::span<const CascadeAccumulator> chunkCandidates) {
  assert(!chunkCandidates.empty());
  std::array<size_t, kNumBufferBuckets> numOriginalBuffers = {};
  for (const auto &candidates : chunkCandidates) {
    ++numOriginalBuffers.at(candidates.bestNumBuffers());
  }

  // Round up
  const auto targetCount =
      (chunkCandidates.size() * bufferOutlierMajorityPercentage() + 99) / 100;
  size_t cumulative = 0;
  for (unsigned numBuffers = 0; numBuffers < kNumBufferBuckets; ++numBuffers) {
    cumulative += numOriginalBuffers.at(numBuffers);
    if (cumulative >= targetCount) {
      return numBuffers;
    }
  }
  CASDEC_UNREACHABLE("Failed to choose buffer limit.");
}

std::vector<CompressionResultType>
materializeColumnCandidates(std::vector<CascadeAccumulator> chunkCandidates) {
  auto bufferLimit = chooseBufferLimit(chunkCandidates);

  auto chunks = std::vector<CompressionResultType>(chunkCandidates.size());
  for (size_t chunkId = 0; chunkId < chunkCandidates.size(); ++chunkId) {
    auto &candidates = chunkCandidates[chunkId];
    auto selection = candidates.select(bufferLimit);

    ++statistics::numOriginalNumBuffers[selection.originalNumBuffers];

    if (selection.replaced()) {
      ++statistics::numBufferOutlierChunks;
      statistics::bufferOutlierOriginalSize +=
          static_cast<long>(selection.originalSize);
      statistics::bufferOutlierSizeIncrement += selection.sizeIncrement();
    }

    chunks[chunkId] = candidates.takeSelection(selection);
  }
  return chunks;
}

} // namespace

CompressionResultType
compressChunk(const std::byte *uncompressed, unsigned elementSize,
              unsigned numBatches,
              const CascadingCompressionOptions &cascadingOptions,
              LogicalType logicalType) {
  // Do not specify the selection state, because there is only 1 chunk.
  auto config = CompressionConfig{
      .maxBitPackingWidth = logicalType == LogicalType::Float32
                                ? CASDEC_BITPACK_BIT_WIDTH_MAX_FULL
                                : CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT,
      .alpScaleSelectionState = std::nullopt,
  };
  return compressChunkCandidates(&config, uncompressed, elementSize, numBatches,
                                 cascadingOptions, logicalType)
      .takeBest();
}

size_t preprocessColumnRows(size_t numRows) {
  constexpr unsigned kBatchSize = chunk::Layout::kBatchSize;
  size_t paddedBatches = (numRows + kBatchSize - 1) / kBatchSize;
  size_t paddedNumRows = paddedBatches * kBatchSize;
  return paddedNumRows;
}
void preprocessColumn(const std::byte *uncompressed, size_t numRows,
                      std::byte *result, unsigned elementSize) {
  // Pad and transpose.
  assert(elementSize == 4);
  using Layout = TransposedLayout<32>;
  constexpr unsigned kBatchSize = chunk::Layout::kBatchSize;
  size_t fullBatches = numRows / kBatchSize;
  size_t fullBatchesNumRows = fullBatches * kBatchSize;
  size_t paddedBatches = (numRows + kBatchSize - 1) / kBatchSize;
  transpose::fallback::compressBatched<Layout>(
      reinterpret_cast<const Layout::DType *>(uncompressed),
      reinterpret_cast<Layout::DType *>(result), fullBatches);
  if (paddedBatches != fullBatches) {
    auto lastBatch = std::vector<Layout::DType>(kBatchSize);
    std::memcpy(lastBatch.data(),
                uncompressed + fullBatchesNumRows * elementSize,
                (numRows - fullBatchesNumRows) * elementSize);
    // Replicate the last row.
    auto replicated = lastBatch[numRows - fullBatchesNumRows - 1];
    std::fill(lastBatch.begin() + (numRows - fullBatchesNumRows),
              lastBatch.end(), replicated);
    transpose::fallback::compressBatched<Layout>(
        lastBatch.data(),
        reinterpret_cast<Layout::DType *>(result) + fullBatchesNumRows, 1);
  }
}

CompressionResultType
compress(const std::byte *uncompressed,
         const BasicCompressionOptions &basicOptions,
         const CascadingCompressionOptions &cascadingOptions) {
  const auto numRows = basicOptions.numRows;
  constexpr unsigned kBatchSize = chunk::Layout::kBatchSize;
  const auto paddedNumRows = preprocessColumnRows(numRows);
  assert(paddedNumRows > 0 && paddedNumRows % kBatchSize == 0);

  const auto elementSize = basicOptions.elementSize;
  if (basicOptions.logicalType == LogicalType::Float32 && elementSize != 4) {
    throw std::runtime_error("float32 compression requires elementSize == 4");
  }
  const auto numBatchesPerChunk = basicOptions.numBatchesPerChunk;

  const auto numBatches = paddedNumRows / kBatchSize;
  const auto numChunks =
      (numBatches + numBatchesPerChunk - 1) / numBatchesPerChunk;
  auto config = CompressionConfig{
      .maxBitPackingWidth = basicOptions.logicalType == LogicalType::Float32
                                ? CASDEC_BITPACK_BIT_WIDTH_MAX_FULL
                                : CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT,
      .alpScaleSelectionState = std::nullopt,
  };
  if (basicOptions.logicalType == LogicalType::Float32) {
    using Layout = TransposedLayout<>;
    config.alpScaleSelectionState.emplace(
        alp::fallback::makeScaleSelectionStateBatched<Layout>(
            reinterpret_cast<const Layout::DType *>(uncompressed), numRows));
  }

  const auto column = column::Column{
      .elementSize =
          static_cast<decltype(column::Column::elementSize)>(elementSize),
      .numElementsPerBatch =
          static_cast<decltype(column::Column::numElementsPerBatch)>(
              kBatchSize),
      .numBatchesPerChunk =
          static_cast<decltype(column::Column::numBatchesPerChunk)>(
              numBatchesPerChunk),
      .numBatchesInTrailingChunk =
          static_cast<decltype(column::Column::numBatchesInTrailingChunk)>(
              (numBatches - 1) % numBatchesPerChunk + 1),
      .numRowsInTrailingBatch =
          static_cast<decltype(column::Column::numRowsInTrailingBatch)>(
              (numRows - 1) % kBatchSize + 1),
      .numChunks = static_cast<decltype(column::Column::numChunks)>(numChunks),
  };

  auto chunkCandidates = std::vector<CascadeAccumulator>(numChunks);
#pragma omp parallel for
  for (size_t chunkId = 0; chunkId < numChunks; ++chunkId) {
    unsigned chunkBatches = numBatchesPerChunk;
    if (chunkId == numChunks - 1) {
      chunkBatches = numBatches - chunkId * numBatchesPerChunk;
      assert(chunkBatches == column.numBatchesInTrailingChunk);
    }
    auto *chunkUncompressed =
        uncompressed + chunkId * column.uncompressedSizePerChunk();
    chunkCandidates[chunkId] = compressChunkCandidates(
        &config, chunkUncompressed, elementSize, chunkBatches, cascadingOptions,
        basicOptions.logicalType);
  }
  auto chunks = materializeColumnCandidates(std::move(chunkCandidates));

  auto encoder = column::Encoder(column);
  for (const auto &compressed : chunks) {
    encoder.append(compressed);
  }

  return encoder.encode();
}

} // namespace fallback

SchemeTag parseScheme(std::string_view scheme) {
  for (size_t i = 0; i < kSchemeListSize; ++i) {
    if (scheme == kSchemeNames[i]) {
      return static_cast<SchemeTag>(i);
    }
  }
  throw std::invalid_argument("Unknown compression scheme: " +
                              std::string(scheme));
}

std::vector<SchemeTag> parseSchemes(std::string_view schemesStr) {
  std::vector<SchemeTag> schemes;
  for (auto schemeR : schemesStr | std::views::split(',')) {
    auto scheme = std::string_view(std::ranges::data(schemeR),
                                   std::ranges::size(schemeR));
    if (scheme.empty()) {
      continue;
    }
    schemes.push_back(parseScheme(scheme));
  }
  return schemes;
}

LogicalType parseLogicalType(std::string_view logicalType) {
  for (size_t i = 0; i < kLogicalTypeListSize; ++i) {
    if (logicalType == kLogicalTypeNames[i]) {
      return static_cast<LogicalType>(i);
    }
  }
  throw std::invalid_argument("Unknown logical type: " +
                              std::string(logicalType));
}

} // namespace casdec
