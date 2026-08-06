#pragma once

#include "casdec/plan.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/plan/op.hpp"
#include "casdec/scheme/fusion.cuh"

#include "./program.cuh"

namespace casdec::runtime {

inline constexpr unsigned kPrefetchDistance = 1;

template <typename Layout, OutputFunctor<Layout> Writer>
class VirtualMachine {
  LoadedProgram<Layout> program;

  plan::ProgramCounter pc;

  Writer writer;

  // Tag to indicate that the current instruction is not the final output write.
  struct TagBody {};
  // Tag to indicate that the current instruction is the final output write.
  struct TagEpilog {};

  static __device__ __forceinline__ bool
  isOutputBuffer(plan::BufferIndexType index) {
    return index == plan::kOutputBufferIndex;
  }

  template <bool IsTranspose = false, InputScheme Scheme>
  __device__ __forceinline__ void write(Scheme scheme,
                                        plan::BufferIndexType dst, TagBody) {
    // This writes to shared memory buffer.
    assert(!isOutputBuffer(dst));
    auto *dstBuffer = program.getBuffer(dst);
    if constexpr (IsTranspose) {
      // We explicitly load results into registers, and then transpose them,
      // in order to support in-place transposition.
      auto fragment = mainloop::decompress(std::move(scheme));
      auto transposer = transpose::TransposeOutputFunctor<Layout>(dstBuffer);
      mainloop::decompress(fragment, transposer);
    } else {
      auto output = GenericMemoryOutputFunctor<Layout>(dstBuffer);
      mainloop::decompress(std::move(scheme), output);
    }
    __syncwarp();
  }

  template <bool IsTranspose = false, InputScheme Scheme>
  __device__ __forceinline__ void
  write(Scheme scheme, [[maybe_unused]] plan::BufferIndexType dst, TagEpilog) {
    // This is the final output write.
    assert(isOutputBuffer(dst));
    if constexpr (IsTranspose) {
      CASDEC_UNREACHABLE(
          "Just do not transpose the output to logical layout. It is slow.");
    } else {
      mainloop::decompress(std::move(scheme), writer);
    }
  }

  // Fetch the params for the current batch, and initiate async prefetching of
  // the next batch's params.
  template <UniformSchemeParams SchemeParams>
  __device__ __forceinline__ void prefetchNextBatch(SchemeParams &params,
                                                    unsigned batchId) {
    // If batchId == 0, prefetch batchId == 0, 1, ..., kPrefetchDistance.
    // Otherwise, prefetch batchId + kPrefetchDistance.
    unsigned offset = (batchId == 0) ? 0 : kPrefetchDistance;
    unsigned count = (batchId == 0) ? (kPrefetchDistance + 1) : 1;
    mainloop::prefetchParams<plan::kLaunchBoundsBlockDim>(params, offset,
                                                          count);
  }

  // Nop for schemes that do not need to fetch params.
  template <typename SchemeParams>
  __device__ __forceinline__ void prefetchNextBatch(SchemeParams &, unsigned) {
    static_assert(
        AnyOf<SchemeParams, typename plan::op::ALP::template Params<Layout>,
              typename plan::op::Constant::template Params<Layout>,
              typename plan::op::Dict::template Params<Layout>,
              typename plan::op::FFOR::template Params<Layout>,
              typename plan::op::Patch::template Params<Layout>>);
  }

  template <AnyOf<plan::op::ALP, plan::op::BitPacking, plan::op::Constant,
                  plan::op::Delta, plan::op::Dict, plan::op::FFOR,
                  plan::op::Patch, plan::op::Uncompressed>
                Op>
  __device__ __forceinline__ Op::template Params<Layout>
  decodeParams(const Op &op, plan::LevelIndexType level, unsigned batchId) {
    assert(op.level == level);
    assert(program.getLevelBatchId(level) == batchId);
    auto params = op.template toParams<Layout>(program.getRaw(), batchId);
    prefetchNextBatch(params, batchId);
    if constexpr (std::is_same_v<Op, plan::op::BitPacking>) {
      // Prefetch next BatchConfig.
      auto *nextBatchConfigPtr = reinterpret_cast<const bitpack::BatchConfig *>(
                                     program.getRaw() + op.batchConfig) +
                                 batchId + 1;
      if (thread0()) {
        copyAsync(const_cast<bitpack::BatchConfig *>(&op.prefetched),
                  nextBatchConfigPtr);
      }
    }
    return params;
  }

  template <AnyOf<plan::op::Frequency, plan::op::RLE> Op>
  __device__ __forceinline__ Op::template Params<Layout>
  decodeParams(const Op &op, plan::LevelIndexType level, unsigned batchId) {
    assert(op.level == level);
    assert(program.getLevelBatchId(level) == batchId);
    auto *src = program.getBuffer(op.srcEmbedded);
    auto srcOffset = program.getEmbeddedSegmentOffset(level);
    auto params =
        op.template toParams<Layout>(program.getRaw(), batchId, src, srcOffset);
    prefetchNextBatch(params, batchId);
    return params;
  }

public:
  __device__ __forceinline__ VirtualMachine(LoadedProgram<Layout> program,
                                            Writer &&writer)
      : program(std::move(program)), writer(std::move(writer)) {}

  __device__ __forceinline__ void reload(LoadedProgram<Layout> program) {
    this->program = std::move(program);
  }

  // Return output functor.
  __device__ __forceinline__ Writer &operator*() { return writer; }
  __device__ __forceinline__ Writer *operator->() { return &writer; }

  // Decompress next batch.
  __device__ __forceinline__ void operator()() {
    // Reuse the decompressed buffer at deeper levels by skipping certain
    // instructions.
    pc.reset(program.getInstructions(), program.getSkipDistance());
    // Decode the instructions, until the next instruction writes to output.
    while (!isOutputBuffer(pc.current().dst)) {
      // Decode the instructions. This line is guaranteed to write to SMEM.
      pc.accept(*this, TagBody{});
    }
    // Now, the next instruction writes to output.
    pc.accept(*this, TagEpilog{});
  }

  __device__ __forceinline__ void
  visit([[maybe_unused]] const plan::op::Return &op, auto) {
    CASDEC_UNREACHABLE(
        "Return must be next to the epilog op, so this must not be called.");
  }

  template <typename Tag>
  __device__ __forceinline__ void visit(const plan::op::BitPacking &op,
                                        Tag tag) {
    auto params = decodeParams(op, op.level, program.getLevelBatchId(op.level));
    params.dispatch([&]<typename Dispatcher>(Dispatcher) {
      write(plan::op::BitPacking::Atom<Layout, Dispatcher::kPackedWidth,
                                       Dispatcher::kSigned>(params.inputPtr),
            op.dst, tag);
    });
  }

  template <AnyOf<plan::op::Constant, plan::op::Uncompressed> Op, typename Tag>
  __device__ __forceinline__ void visit(const Op &op, Tag tag) {
    auto params = decodeParams(op, op.level, program.getLevelBatchId(op.level));
    write(typename Op::template Atom<Layout>(std::move(params)), op.dst, tag);
  }

  template <AnyOf<plan::op::ALP, plan::op::Delta, plan::op::Dict,
                  plan::op::FFOR, plan::op::Frequency, plan::op::RLE>
                Op,
            typename Tag>
  __device__ __forceinline__ void visit(const Op &op, Tag tag) {
    auto params = decodeParams(op, op.level, program.getLevelBatchId(op.level));
    auto fusion =
        Fusion<InputBufferScheme<Layout>, typename Op::template Atom<Layout>>(
            program.getBuffer(op.src), std::move(params));
    write(std::move(fusion), op.dst, tag);
  }

  // Apply in-shared-memory patching instead of in-register patching.
  template <typename Tag>
  __device__ __forceinline__ void visit(const plan::op::Patch &op, Tag tag) {
    auto params = decodeParams(op, op.level, program.getLevelBatchId(op.level));
    auto *src = program.getBuffer(op.src);
    patch::decompress(params, src);
    write(InputBufferScheme<Layout>(src), op.dst, tag);
  }

  template <typename Tag>
  __device__ __forceinline__ void visit(const plan::op::Transpose &op,
                                        Tag tag) {
    write</*IsTranspose=*/true>(
        InputBufferScheme<Layout>(program.getBuffer(op.src)), op.dst, tag);
  }

  // When the first scheme is not BitPacking.
  template <bool IsIntermediate, bool IsTranspose, typename Tag,
            typename... Ops>
    requires(!std::is_same_v<std::tuple_element_t<0, std::tuple<Ops...>>,
                             plan::op::BitPacking>)
  __device__ __forceinline__ void
  visitAtoms(plan::BufferIndexType dst,
             [[maybe_unused]] plan::BufferIndexType src,
             plan::LevelIndexType level, unsigned batchId, Tag tag,
             std::tuple<std::type_identity<Ops>...>) {
    if constexpr (IsIntermediate) {
      auto fusion = Fusion<InputBufferScheme<Layout>,
                           typename Ops::template Atom<Layout>...>(
          program.getBuffer(src),
          decodeParams(pc.advance<Ops>(), level, batchId)...);
      write<IsTranspose>(std::move(fusion), dst, tag);
    } else {
      auto fusion = Fusion<typename Ops::template Atom<Layout>...>(
          decodeParams(pc.advance<Ops>(), level, batchId)...);
      write<IsTranspose>(std::move(fusion), dst, tag);
    }
  }

  // When the first scheme is BitPacking. Optimize for RLE and Frequency.
  template <bool IsIntermediate, bool IsTranspose, typename Tag,
            typename... Ops>
  __device__ __forceinline__ void
  visitAtoms(plan::BufferIndexType dst,
             [[maybe_unused]] plan::BufferIndexType src,
             plan::LevelIndexType level, unsigned batchId, Tag tag,
             std::tuple<std::type_identity<plan::op::BitPacking>,
                        std::type_identity<Ops>...>) {
    const auto &op0 = pc.advance<plan::op::BitPacking>();
    constexpr bool isRLEOrFrequency =
        AnyOf<std::tuple_element_t<0, std::tuple<Ops..., void>>, plan::op::RLE,
              plan::op::Frequency>;
    auto params0 = decodeParams(op0, level, batchId);
    params0.dispatch</*AtMostOneBit=*/isRLEOrFrequency>(
        [&]<typename Dispatcher>(Dispatcher) {
          auto fusion =
              Fusion<plan::op::BitPacking::Atom<
                         Layout, Dispatcher::kPackedWidth, Dispatcher::kSigned>,
                     typename Ops::template Atom<Layout>...>(
                  params0.inputPtr,
                  decodeParams(pc.advance<Ops>(), level, batchId)...);
          write<IsTranspose>(std::move(fusion), dst, tag);
        });
  }

  // A helper to remove the last Transpose op if needed.
  template <bool IsIntermediate, bool IsTranspose, typename Tag,
            typename... Ops, size_t... Is>
  __device__ __forceinline__ void
  visitAtomsHelper(plan::BufferIndexType dst, plan::BufferIndexType src,
                   plan::LevelIndexType level, unsigned batchId, Tag tag,
                   std::index_sequence<Is...>) {
    using OpsTuple = std::tuple<Ops...>;
    visitAtoms<IsIntermediate, IsTranspose>(
        dst, src, level, batchId, tag,
        std::tuple<
            std::type_identity<std::tuple_element_t<Is, OpsTuple>>...>{});
    if constexpr (IsTranspose) {
      pc.advance<plan::op::Transpose>();
    }
  }

  // Visit a fused op.
  template <typename... Ops, typename Tag>
  __device__ __forceinline__ void visit(const plan::op::FusedOp<Ops...> &op,
                                        Tag tag) {
    using Op = plan::op::FusedOp<Ops...>;
    constexpr bool isTranspose = std::is_same_v<
        std::tuple_element_t<sizeof...(Ops) - 1, std::tuple<Ops...>>,
        plan::op::Transpose>;
    auto dst = op.dst;
    // For InputOp, src is invalid.
    plan::BufferIndexType src = 0;
    constexpr bool isIntermediate = plan::op::IntermediateOp<Op>;
    if constexpr (isIntermediate) {
      src = op.src;
    }
    // Call the helper, to remove the trailing Transpose op, because a Transpose
    // op is implemented as an OutputFunctor.
    visitAtomsHelper<isIntermediate, isTranspose, Tag, Ops...>(
        dst, src, op.level, program.getLevelBatchId(op.level), tag,
        std::make_index_sequence<sizeof...(Ops) - isTranspose>{});
  }
};

} // namespace casdec::runtime
