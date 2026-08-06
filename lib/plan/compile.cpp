#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <tuple>

#include <spdlog/spdlog.h>

#include "casdec/chunk.hpp"
#include "casdec/column.hpp"
#include "casdec/plan/compile.hpp"
#include "casdec/plan/fusion.hpp"
#include "casdec/plan/op.hpp"
#include "casdec/storage/chunk.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/util/statistics.hpp"

namespace casdec::plan {

namespace {

bool ablationNoOpFusion() {
  static bool enabled = [] {
    auto *env = std::getenv("CASDEC_ABLATION_NO_OP_FUSION");
    return env && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

constexpr OpFusionTable kOpFusionTable{};

struct OpFuser {
  InstructionSequence insts;
  plan::OpFusionKey ops;
  std::optional<BufferIndexType> dst;
  std::optional<BufferIndexType> src;
  std::optional<LevelIndexType> level;

  bool dryRun;

  OpFuser(InstructionSequence insts, bool dryRun)
      : insts(insts), dryRun(dryRun) {}

  template <typename Op>
  void visit(const Op &op) {
    assert(ops.size() < kOpFusionMaxSchemes && "Too many schemes to be fused.");
    // Initial case: dst = null, src = null, level = null
    // After first op:
    //  dst = head.dst,
    //  src = head.is_intermediate ? head.src : null,
    //  level = head.level
    // Subsequent ops:
    //  dst = op.dst
    if constexpr (std::is_same_v<Op, op::Return>) {
      // Root.
    } else if constexpr (op::InputOp<Op>) {
      assert(ops.size() == 0 && "Input op must be the first op in the chain.");
      dst = op.dst;
      level = op.level;
      ops.pushBack(Op::kCode);
    } else {
      static_assert(op::IntermediateOp<Op>);
      if (ops.size() == 0) {
        dst = op.dst;
        src = op.src;
      } else {
        assert(dst.has_value() && dst.value() == op.src);
        dst = op.dst;
      }
      if constexpr (!std::is_same_v<Op, op::Transpose>) {
        assert(!level.has_value() || *level == op.level);
        level = op.level;
      }
      ops.pushBack(Op::kCode);
    }
  }

  std::optional<InstructionNode> fuse() {
    if (ablationNoOpFusion()) {
      return std::nullopt;
    }
    // Traverse the chain to find the schemes to be fused.
    for (const auto &inst : insts) {
      inst.accept(*this);
    }
    if (ops.size() <= 1) {
      // No need to fuse.
      return std::nullopt;
    }
    auto fusion = kOpFusionTable.find(ops);
    if (!fusion.has_value()) {
      if (!dryRun) {
        spdlog::warn("No fusion scheme found for the chain of {} ops: {}",
                     ops.size(), ops);
        statistics::countFailedFusion(ops);
      }
      return std::nullopt;
    }
    if (!dryRun) {
      statistics::countFusion(*fusion);
    }
    if (src.has_value()) {
      // Intermediate fused op.
      return op::AnyIntermediateFusedOp::create(*fusion, dst.value(), *src,
                                                level.value());
    }
    // Input fused op.
    return op::AnyInputFusedOp::create(*fusion, dst.value(), level.value());
  }
};

struct BufferOptimizer {
  // Here we want a reference to a list instead of a sequence so that we can
  // modify it in-place.
  InstructionList &insts;
  // After fusion, it is very likely that the buffer with index 0 is not used.
  // So we just traverse the instructions and find out the minimal buffer index
  // and subtract it from all the buffer indices.
  std::optional<BufferIndexType> minimal = std::nullopt;
  // 2 stages. We first scan all the instructions to find the minimal buffer,
  // and then subtract it from all the buffer indices.
  bool inOverwriteStage = false;

  BufferOptimizer(InstructionList &insts) : insts(insts) {}

  template <typename Op>
  void updateDst(const Op &op) {
    if (inOverwriteStage == false) {
      if (op.dst != kOutputBufferIndex) {
        minimal = std::min(minimal.value_or(op.dst), op.dst);
      }
      // We do not need to care for the src's because they correspond to the dst
      // of another op.
    } else {
      if (op.dst != kOutputBufferIndex) {
        const_cast<Op &>(op).dst -= minimal.value();
      }
      if constexpr (op::IntermediateOp<Op>) {
        const_cast<Op &>(op).src -= minimal.value();
      }
      if constexpr (op::IntermediateEmbeddingOp<Op>) {
        const_cast<Op &>(op).srcEmbedded -= minimal.value();
      }
    }
  }

  size_t visit(const op::Return &) { return 0; }
  template <op::Simple Op>
  size_t visit(const Op &op) {
    updateDst(op);
    return 0;
  }
  template <typename... Ops>
  size_t visit(const plan::op::FusedOp<Ops...> &op) {
    updateDst(op);
    if (inOverwriteStage == false) {
      // Only when we are scanning for used buffers, we ignore the simple ops in
      // a fused op. Otherwise, we need to update the buffer indices of the
      // simple ops.
      return sizeof...(Ops);
    }
    return 0;
  }

  // Return number of buffers optimized out.
  // Note that if there is no buffer usage at all (which means we optimize all
  // the buffers), this returns std::nullopt.
  std::optional<unsigned> optimize() {
    for (size_t i = 0; i < insts.size(); ++i) {
      i += insts[i].accept(*this);
    }
    if (!minimal.has_value()) {
      // No buffer used at all.
      return std::nullopt;
    }
    if (*minimal == 0) {
      // Nothing to optimize.
      return 0;
    }
    inOverwriteStage = true;
    for (const auto &inst : insts) {
      inst.accept(*this);
    }
    return *minimal;
  }
};

// If buffer reuse is disabled, we always use a new buffer for each node.
// That is, buffer ID == node ID.
bool ablationNoBufferReuse() {
  static bool enabled = [] {
    auto *env = std::getenv("CASDEC_ABLATION_NO_BUFFER_REUSE");
    return env && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

struct Params {
  unsigned level;
  int nodeIdx;
  int levelMaxNodeIdx;
  bool isOutput;
  BufferIndexType src() const {
    if (ablationNoBufferReuse()) {
      return static_cast<BufferIndexType>(nodeIdx + 1);
    }
    // Use the buffer of this level.
    return level;
  }
  BufferIndexType srcEmbedded() const {
    if (ablationNoBufferReuse()) {
      return static_cast<BufferIndexType>(levelMaxNodeIdx + 1);
    }
    // Use the buffer of the next level.
    return level + 1;
  }
  BufferIndexType dst() const {
    if (isOutput) {
      return kOutputBufferIndex;
    }
    if (ablationNoBufferReuse()) {
      return static_cast<BufferIndexType>(nodeIdx);
    }
    // Use the buffer of this level.
    return level;
  }
};

struct Compiler : metadata::Visitor<Compiler, const Params &> {
  using Super = metadata::Visitor<Compiler, const Params &>;

  Compiler(const std::byte *raw, bool dryRun) : Super(raw), dryRun(dryRun) {}

  std::vector<InstructionList> chainsOfInstructions;
  std::vector<chunk::OffsetType> chainsOfBreakPoints;

  unsigned numLevels = 0;

  bool dryRun;

  void newChain(unsigned level) {
    numLevels = std::max(numLevels, level + 1);
    chainsOfInstructions.resize(numLevels);
    chainsOfBreakPoints.resize(numLevels - 1);
  }

  template <typename Op>
  void addInstruction(unsigned level, const Op &instruction) {
    chainsOfInstructions.at(level).pushBack(instruction);
  }

  using Super::visit;

  void visit(const metadata::BitPacking &cur, const Params &params) {
    addInstruction(params.level, op::BitPacking::create(
                                     /*dst=*/params.dst(),
                                     /*level=*/params.level,
                                     /*maxPackedWidth=*/cur.maxPackedWidth,
                                     /*batchConfig=*/cur.batchConfigOffset,
                                     /*prefetched=*/cur.prefetched,
                                     /*input=*/cur.packedDataOffset));
  }

  void visit(const metadata::Constant &cur, const Params &params) {
    addInstruction(params.level,
                   op::Constant::create(
                       /*dst=*/params.dst(), /*level=*/params.level,
                       /*value=*/cur.value));
  }

  void visit(const metadata::Delta &cur, const Params &params) {
    addInstruction(params.level, op::Delta::create(
                                     /*dst=*/params.dst(), /*src=*/params.src(),
                                     /*level=*/params.level,
                                     /*base=*/cur.baseVectorOffset));
  }

  void visit(const metadata::Dict &cur, const Params &params) {
    addInstruction(params.level,
                   op::Dict::create(/*dst=*/params.dst(), /*src=*/params.src(),
                                    /*level=*/params.level,
                                    /*values=*/cur.valuesOffset));
  }

  void visit(const metadata::FFOR &cur, const Params &params) {
    addInstruction(params.level, op::FFOR::create(
                                     /*dst=*/params.dst(), /*src=*/params.src(),
                                     /*level=*/params.level,
                                     /*base=*/cur.baseOffset));
  }

  void visit(const metadata::Frequency &cur, const Params &params) {
    // The values are from the buffer of the next level.
    addInstruction(params.level, op::Frequency::create(
                                     /*dst=*/params.dst(), /*src=*/params.src(),
                                     /*srcEmbedded=*/params.srcEmbedded(),
                                     /*level=*/params.level,
                                     /*base=*/cur.baseVectorOffset,
                                     /*top=*/cur.topValuesOffset));
    chainsOfBreakPoints.at(params.level) = cur.breakPoints;
  }

  void visit(const metadata::Patch &cur, const Params &params) {
    addInstruction(params.level, op::Patch::create(
                                     /*dst=*/params.dst(), /*src=*/params.src(),
                                     /*level=*/params.level,
                                     /*spans=*/cur.spansOffset,
                                     /*positions=*/cur.positionsOffset,
                                     /*exceptions=*/cur.exceptionsOffset));
  }

  void visit(const metadata::ALP &cur, const Params &params) {
    addInstruction(params.level, op::ALP::create(
                                     /*dst=*/params.dst(), /*src=*/params.src(),
                                     /*level=*/params.level,
                                     /*scales=*/cur.scalesOffset,
                                     /*breakPoints=*/cur.breakPointsOffset,
                                     /*spans=*/cur.spansOffset,
                                     /*positions=*/cur.positionsOffset,
                                     /*exceptions=*/cur.exceptionsOffset));
  }

  void visit(const metadata::RLE &cur, const Params &params) {
    // The values are from the buffer of the next level.
    addInstruction(params.level,
                   op::RLE::create(/*dst=*/params.dst(), /*src=*/params.src(),
                                   /*srcEmbedded=*/params.srcEmbedded(),
                                   /*level=*/params.level,
                                   /*base=*/cur.baseVectorOffset));
    chainsOfBreakPoints.at(params.level) = cur.breakPoints;
  }

  void visit(const metadata::Transpose &, const Params &) {
    CASDEC_UNREACHABLE("Transpose does not have its own metadata");
  }

  void visit(const metadata::Uncompressed &cur, const Params &params) {
    addInstruction(params.level,
                   op::Uncompressed::create(
                       /*dst=*/params.dst(), /*level=*/params.level,
                       /*input=*/cur.rawDataOffset));
  }

  // Returns maxNodeIdx.
  int decode(chunk::NodeOffsetType n, unsigned level, int nodeIdx) {
    // Divided into several stages.
    // 1. We start from chain level L, and we allocate a new buffer B for the
    //    results of L.
    // 2. Go down the chain until we reach a node N with an embedded child M.
    // 3. Recursively call this function to decode the embedded child M.
    // 4. Transpose.
    // 5. Now we get a chain except N. Decode the chain.

    const bool isEmbedded = level != 0;

    // Stage 1. Allocate a new buffer.
    newChain(level);

    // Stage 2. Go down the chain until we reach a node with an embedded child.
    chunk::NodeOffsetType cur = n;
    int curNodeIdx = nodeIdx;
    while (!node(cur).hasEmbeddedChild() && node(cur).hasChild()) {
      cur = node(cur).child;
      curNodeIdx++;
    }

    chunk::NodeOffsetType rest = cur;
    int restNodeIdx = curNodeIdx;
    int maxNodeIdx = restNodeIdx;

    if (node(cur).hasEmbeddedChild()) {
      // Find the end of the chain.
      while (node(rest).hasChild()) {
        rest = node(rest).child;
        restNodeIdx++;
        assert(!node(rest).hasEmbeddedChild() && "Should have been a chain.");
      }

      // Stage 3. Recursively call this function to decode the embedded child.
      auto &embedding = embeddingNode(cur);

      maxNodeIdx = decode(embedding.embeddedChild, level + 1, restNodeIdx + 1);
      // Stage 4 is done in the next level.
    }

    // The root of the next level has index of restNodeIdx + 1.
    int levelMaxNodeIdx = restNodeIdx;

    // Stage 5. Decode the chain.
    while (true) {
      bool isLastSchemeInChain = rest == n;
      // Only if we are at the root level, and this is the last scheme, we
      // directly write to the output.
      bool isOutput = !isEmbedded && isLastSchemeInChain;
      visit(node(rest), Params{
                            .level = level,
                            .nodeIdx = restNodeIdx,
                            .levelMaxNodeIdx = levelMaxNodeIdx,
                            .isOutput = isOutput,
                        });
      if (isLastSchemeInChain) {
        break;
      }
      rest = node(rest).parent;
      restNodeIdx--;
    }

    // Stage 4. Transpose.
    if (isEmbedded) {
      auto params = Params{
          .level = level,
          .nodeIdx = nodeIdx,
          .levelMaxNodeIdx = levelMaxNodeIdx,
          .isOutput = false,
      };
      addInstruction(level, op::Transpose::create(/*dst=*/params.dst(),
                                                  /*src=*/params.dst()));
    } else {
      addInstruction(level, op::Return::create());
    }

    return maxNodeIdx;
  }

  std::optional<Plan> compile() {
    int maxNodeIdx = decode(chunkHeader().root, 0, 0);

    Plan result{};
    result.elementSize = elementSize();
    result.numBatches = rootNumBatches();

    result.numLevels = numLevels;
    assert(numLevels > 0 && "No levels of cascading.");
    if (numLevels > kMaxNumLevels) {
      spdlog::error(
          "Plan compilation failed: too many levels of cascading ({} > {}).",
          numLevels, kMaxNumLevels);
      throw std::runtime_error(
          "Plan compilation failed: too many levels of cascading.");
    }
    if (!dryRun) {
      statistics::numNumLevels[numLevels]++;
    }

    assert(numLevels == chainsOfInstructions.size());
    InstructionList program;
    unsigned numInstructionAtoms = 0;
    for (int level = numLevels - 1; level >= 0; --level) {
      result.skipDistance[level] = numInstructionAtoms;
      auto &chain = chainsOfInstructions.at(level);
      assert(!chain.empty());
#ifdef CASDEC_ENABLE_OP_FUSION
      // We need to fuse around chain breakers. Patch still patches in shared
      // memory.
      size_t end = chain.size();
      size_t begin = end;
      // begin: from chain.size() down to 0
      do {
        // Find the beginning of a chain segment, split by breakers.
        // Invariant: end is the end of the chain or a breaker.
        // Case 1: begin != 0, we find a breaker
        //  ... | Patch | BitPacking (begin) | FFOR | Patch (end) | ...
        // Case 2: begin == 0, we reach the beginning of the chain
        //  | BitPacking (begin == 0) | FFOR | Patch (end) | ...
        if (begin == 0 || chain[begin - 1].code() == op::Patch::kCode) {
          auto seq = std::span(chain.begin() + begin, chain.begin() + end);
          auto fused = OpFuser(seq, dryRun).fuse();
          if (fused.has_value()) {
            chain.insert(begin, *fused);
          }
          // Set end to the new breaker.
          end = begin - 1;
        }
      } while (begin-- > 0);
#endif
      program.append(chain);
      numInstructionAtoms += chain.numAtoms();
    }
    if (numInstructionAtoms > kMaxInstructionAtoms) {
      spdlog::error(
          "Plan compilation failed: too many instruction atoms ({} > {}).",
          numInstructionAtoms, kMaxInstructionAtoms);
      // In dry run mode, it is OK to use too many instruction atoms. We discard
      // them.
      if (dryRun) {
        return std::nullopt;
      }
      throw std::runtime_error(
          "Plan compilation failed: too many instruction atoms.");
    }
    result.numInstructionAtoms = numInstructionAtoms;

    // Optimize buffers.
    auto bufferOpt = BufferOptimizer(program);
    auto optimizedBuffers = bufferOpt.optimize();
    unsigned numBuffers = numLevels;
    if (ablationNoBufferReuse()) {
      numBuffers = maxNodeIdx + 1;
    }
    if (optimizedBuffers.has_value()) {
      numBuffers -= *optimizedBuffers;
    } else {
      // All buffers are optimized out.
      numBuffers = 0;
    }
    if (numBuffers >= kOutputBufferIndex) {
      throw std::runtime_error("Plan compilation failed: too many buffers.");
    }
    result.numBuffers = numBuffers;
    if (!dryRun) {
      statistics::numNumBuffers[numBuffers]++;
    }

    // Serialize the program to compact variable-length instructions.
    program.serializeTo(result.instructions);

    assert(numLevels - 1 == chainsOfBreakPoints.size());
    std::copy(chainsOfBreakPoints.begin(), chainsOfBreakPoints.end(),
              result.breakPoints);

    return result;
  }
};

bool ablationNoPlan() {
  static bool enabled = [] {
    auto *env = std::getenv("CASDEC_ABLATION_NO_PLAN");
    return env && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

class EncoderMetadataMaterializer final : public chunk::Encoder::Materializer {
  struct NodeData {
    chunk::NodeOffsetType offset;
    const chunk::Encoder::NodeBase *child = nullptr;
    const chunk::Encoder::NodeBase *embeddedChild = nullptr;
  };

  const chunk::Encoder &encoder;
  chunk::NodeOffsetType metadataOffset = 0;
  chunk::OffsetType compressedOffset = chunk::kMetadataSize;
  std::map<const chunk::Encoder::NodeBase *, NodeData> nodeData;
  alignas(chunk::kCompressedDataAlignment)
      std::array<std::byte, chunk::kMetadataSize> metadata{};

  [[nodiscard]] chunk::NodeOffsetType allocateMetadata(unsigned sz) {
    auto result = metadataOffset;
    auto alignedSz = alignTo(sz, chunk::kMetadataAlignment);
    metadataOffset += alignedSz;
    assert(result + alignedSz <= chunk::kTreeSize && "metadata overflow");
    return result;
  }

  chunk::NodeOffsetType nodeOffset(const chunk::Encoder::NodeBase *node) const {
    assert(node != nullptr);
    return nodeData.at(node).offset;
  }

  std::byte *
  getMetadataAddress(const chunk::Encoder::NodeBase &node) const override {
    return const_cast<std::byte *>(metadata.data()) + nodeOffset(&node);
  }

public:
  explicit EncoderMetadataMaterializer(const chunk::Encoder &encoder)
      : encoder(encoder) {}

  const std::byte *materialize() {
    std::ignore = allocateMetadata(sizeof(chunk::Header));

    for (const auto &node : encoder.getNodes()) {
      nodeData.try_emplace(node.get(), NodeData{.offset = allocateMetadata(
                                                    node->metadataSize())});
    }

    [[maybe_unused]] unsigned numRoots = 0;
    const chunk::Encoder::NodeBase *root = nullptr;
    for (const auto &node : encoder.getNodes()) {
      if (node->parent.isSentinel()) {
        ++numRoots;
        root = node.get();
        continue;
      }
      auto &parentData = nodeData.at(node->parent.get());
      switch (node->parent.kind) {
      case chunk::Encoder::LinkKind::Normal:
        parentData.child = node.get();
        break;
      case chunk::Encoder::LinkKind::Embedded:
        parentData.embeddedChild = node.get();
        break;
      }
    }
    assert(numRoots == 1 && "There must be exactly one root node.");

    for (const auto &node : encoder.getNodes()) {
      node->materialize(*this);
    }

    auto *chunkHeader = reinterpret_cast<chunk::Header *>(metadata.data());
    *chunkHeader = chunk::Header(nodeOffset(root), encoder.elementSize,
                                 encoder.rootNumBatches);
    return metadata.data();
  }

  chunk::NodeOffsetType
  getParent(const chunk::Encoder::NodeBase *node) const override {
    if (node->parent.isSentinel()) {
      return chunk::kInvalidNodeOffset;
    }
    return nodeOffset(node->parent.get());
  }

  chunk::NodeOffsetType
  getChild(const chunk::Encoder::NodeBase *node) const override {
    return nodeOffset(nodeData.at(node).child);
  }

  chunk::NodeOffsetType
  getEmbeddedChild(const chunk::Encoder::NodeBase *node) const override {
    return nodeOffset(nodeData.at(node).embeddedChild);
  }

  chunk::OffsetType
  addCompressedSpan(std::span<const std::byte> appended) override {
    assert(appended.size() % chunk::kCompressedDataAlignment == 0);
    auto result = compressedOffset;
    compressedOffset += appended.size();
    return result;
  }

  chunk::OffsetType
  addUnalignedCompressedSpan(std::span<const std::byte> appended) override {
    auto result = compressedOffset;
    compressedOffset += alignTo(static_cast<unsigned>(appended.size()),
                                chunk::kCompressedDataAlignment);
    return result;
  }
};

} // namespace

Plan compile(const std::byte *raw) {
  auto compiler = Compiler(raw, false);
  // nullopt is returned only in dry run mode when plan is too large.
  return compiler.compile().value();
}

std::optional<Plan> speculativelyCompile(const chunk::Encoder &encoder) {
  auto materializer = EncoderMetadataMaterializer(encoder);
  auto compiler = Compiler(materializer.materialize(), true);
  return compiler.compile();
}

void attachPlan(std::byte *raw) {
  if (ablationNoPlan()) {
    return;
  }
  auto plan = compile(raw);
  auto *metadata = const_cast<chunk::Metadata *>(chunk::Metadata::fromRaw(raw));
  metadata->header.withPlan = true;
  metadata->plan = plan;
}

void attachPlanToColumn(std::byte *rawColumn) {
  auto column = column::Column::fromHeader(rawColumn);
  auto decoder = column::Decoder(rawColumn);
#pragma omp parallel for
  for (size_t i = 0; i < column.numChunks; ++i) {
    auto *chunkRaw = decoder.getChunk(i);
    attachPlan(const_cast<std::byte *>(chunkRaw));
  }
}

} // namespace casdec::plan
