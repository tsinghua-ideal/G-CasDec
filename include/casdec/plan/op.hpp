#pragma once

#include "casdec/plan.hpp"
#include "casdec/scheme/all.hpp"
#include "casdec/scheme/alp/common.hpp"
#include "casdec/scheme/bitpack/common.hpp"
#include "casdec/scheme/constant/common.hpp"
#include "casdec/scheme/delta/common.hpp"
#include "casdec/scheme/dict/common.hpp"
#include "casdec/scheme/ffor/common.hpp"
#include "casdec/scheme/frequency/common.hpp"
#include "casdec/scheme/patch/common.hpp"
#include "casdec/scheme/rle/common.hpp"
#include "casdec/scheme/transpose/common.hpp"
#include "casdec/scheme/uncompressed/common.hpp"
#include "casdec/util/macro.hpp"
#include "casdec/util/printer.hpp"

#ifdef __CUDACC__
#include "casdec/scheme/alp/decompress.cuh"
#include "casdec/scheme/bitpack/decompress.cuh"
#include "casdec/scheme/constant/decompress.cuh"
#include "casdec/scheme/delta/decompress.cuh"
#include "casdec/scheme/dict/decompress.cuh"
#include "casdec/scheme/ffor/decompress.cuh"
#include "casdec/scheme/frequency/decompress.cuh"
#include "casdec/scheme/patch/decompress.cuh"
#include "casdec/scheme/rle/decompress.cuh"
#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/scheme/uncompressed/decompress.cuh"
#endif

#ifdef CASDEC_ENABLE_OP_FUSION

// Uncomment the following line if you want to reduce the number of generated
// fusions (for faster CUDA compilation) for debugging purposes.
// #define CASDEC_DEBUG_REDUCE_FUSIONS

#ifndef CASDEC_DEBUG_REDUCE_FUSIONS

#define CASDEC_OP_FUSION_LIST_INTEGER                                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, Delta)                                     \
  CASDEC_OP_FUSION_ITEM(BitPacking, Delta, Dict)                               \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict)                                      \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, Delta)                               \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, Delta, Dict)                         \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, FFOR)                                \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, FFOR, Dict)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, FFOR, Transpose)                     \
  CASDEC_OP_FUSION_ITEM(BitPacking, Dict, Transpose)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR)                                      \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Dict)                                \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Dict, FFOR)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Dict, Transpose)                     \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Transpose)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency)                                 \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Delta)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Delta, Dict)                    \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Dict)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, FFOR)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, FFOR, Delta)                    \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Transpose)                      \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE)                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE, Delta, Dict)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE, Delta, Transpose)                     \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE, Transpose)                            \
  CASDEC_OP_FUSION_ITEM(BitPacking, Transpose)                                 \
  CASDEC_OP_FUSION_ITEM(Constant, FFOR)                                        \
  CASDEC_OP_FUSION_ITEM(Delta, Dict)                                           \
  CASDEC_OP_FUSION_ITEM(Delta, Transpose)                                      \
  CASDEC_OP_FUSION_ITEM(Dict, Delta)                                           \
  CASDEC_OP_FUSION_ITEM(Dict, FFOR)                                            \
  CASDEC_OP_FUSION_ITEM(Dict, Transpose)                                       \
  CASDEC_OP_FUSION_ITEM(Uncompressed, Transpose)                               \
  // End of list

#define CASDEC_OP_FUSION_LIST_FLOAT                                            \
  CASDEC_OP_FUSION_ITEM(BitPacking, ALP)                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, ALP)                                 \
  CASDEC_OP_FUSION_ITEM(Constant, ALP)                                         \
  CASDEC_OP_FUSION_ITEM(Constant, FFOR, ALP)                                   \
  CASDEC_OP_FUSION_ITEM(Uncompressed, ALP)                                     \
  CASDEC_OP_FUSION_ITEM(Uncompressed, FFOR, ALP)                               \
  // End of list

// CASDEC_OP_FUSION_LIST_FLOAT \setminus CASDEC_OP_FUSION_LIST_INTEGER
#define CASDEC_OP_FUSION_LIST_FLOAT_ONLY                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, ALP)                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, ALP)                                 \
  CASDEC_OP_FUSION_ITEM(Constant, ALP)                                         \
  CASDEC_OP_FUSION_ITEM(Constant, FFOR, ALP)                                   \
  CASDEC_OP_FUSION_ITEM(Uncompressed, ALP)                                     \
  CASDEC_OP_FUSION_ITEM(Uncompressed, FFOR, ALP)                               \
  // End of list

#else // If we are in debug mode, we generate less fusions for easier debugging.

#define CASDEC_OP_FUSION_LIST_INTEGER                                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Transpose)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Delta)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE)                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, Transpose)                                 \
  // End of list

#define CASDEC_OP_FUSION_LIST_FLOAT                                            \
  CASDEC_OP_FUSION_ITEM(Uncompressed, ALP)                                     \
  // End of list

// CASDEC_OP_FUSION_LIST_FLOAT \setminus CASDEC_OP_FUSION_LIST_INTEGER
#define CASDEC_OP_FUSION_LIST_FLOAT_ONLY                                       \
  CASDEC_OP_FUSION_ITEM(Uncompressed, ALP)                                     \
  // End of list

#endif // CASDEC_DEBUG_REDUCE_FUSIONS

#define CASDEC_OP_FUSION_LIST_FULL                                             \
  CASDEC_OP_FUSION_LIST_INTEGER                                                \
  CASDEC_OP_FUSION_LIST_FLOAT_ONLY                                             \
  // End of list

#else

#define CASDEC_OP_FUSION_LIST_INTEGER
#define CASDEC_OP_FUSION_LIST_FLOAT
#define CASDEC_OP_FUSION_LIST_FULL

#endif // CASDEC_ENABLE_OP_FUSION

#ifndef CASDEC_OP_FUSION_LIST_SLIM
// This is for compile time optimization. If we are sure that only a few fusions
// are required, we can avoid generating the other fusions on device.
#define CASDEC_OP_FUSION_LIST_SLIM CASDEC_OP_FUSION_LIST_INTEGER
#endif // CASDEC_OP_FUSION_LIST_SLIM

#define CASDEC_OP_FUSION_OPCODE(...) CASDEC_CAT(Fused, __VA_ARGS__)

#define CASDEC_OP_FUSION_ITEM(...) +1
inline constexpr unsigned kOpFusionListSize = 0 CASDEC_OP_FUSION_LIST_FULL;
#undef CASDEC_OP_FUSION_ITEM

inline constexpr unsigned kOpFusionMaxSchemes = 5;

namespace casdec::plan {

enum class OpCode : uint8_t {
  Return = 0,
#define CASDEC_SCHEME_ITEM(name) name,
  CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

#define CASDEC_OP_FUSION_ITEM(...) CASDEC_OP_FUSION_OPCODE(__VA_ARGS__),
      CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM
};

inline const char *kOpCodeNames[] = {"Return",
#define CASDEC_SCHEME_ITEM(name) #name,
                                     CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

#define CASDEC_OP_FUSION_ITEM(...)                                             \
  CASDEC_TOSTRING(CASDEC_OP_FUSION_OPCODE(__VA_ARGS__)),
                                         CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM
};

namespace op {

struct CASDEC_ALIGNAS(kOpAtomSize) Return {
  static constexpr OpCode kCode = OpCode::Return;
  OpCode code;
  BufferIndexType dst; // Unused

  static CASDEC_HOST_DEVICE CASDEC_INLINE Return create() {
    return {
        .code = kCode,
        .dst = kOutputBufferIndex,
    };
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Return");
  }
};
static_assert(sizeof(Return) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) ALP {
  static constexpr OpCode kCode = OpCode::ALP;
  static constexpr SchemeKind kSchemeKind = alp::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;
  LevelIndexType level;

  OffsetType scales;
  OffsetType breakPoints;
  OffsetType spans;
  OffsetType positions;
  OffsetType exceptions;

  static CASDEC_HOST_DEVICE CASDEC_INLINE ALP
  create(BufferIndexType dst, BufferIndexType src, LevelIndexType level,
         OffsetType scales, OffsetType breakPoints, OffsetType spans,
         OffsetType positions, OffsetType exceptions) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .level = level,
        .scales = scales,
        .breakPoints = breakPoints,
        .spans = spans,
        .positions = positions,
        .exceptions = exceptions,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE alp::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    return {
        reinterpret_cast<const alp::BreakPointType *>(raw + breakPoints),
        reinterpret_cast<const alp::Scale *>(raw + scales),
        reinterpret_cast<const alp::Span *>(raw + spans),
        reinterpret_cast<const alp::PositionType *>(raw + positions),
        reinterpret_cast<const alp::ExceptionType *>(raw + exceptions),
        batchId,
    };
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent,
                    "ALP(dst={}, src={}, level={}, scales={}, breakPoints={}, "
                    "spans={}, positions={}, exceptions={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level), scales, breakPoints, spans,
                    positions, exceptions);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = alp::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = alp::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(ALP) == 3 * kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) BitPacking {
  static constexpr OpCode kCode = OpCode::BitPacking;
  static constexpr SchemeKind kSchemeKind = bitpack::kSchemeKind;
  OpCode code;
  BufferIndexType dst;

  LevelIndexType level;
  // For prefetching.
  uint8_t maxPackedWidth;
  OffsetType batchConfig;
  // For prefetching.
  bitpack::BatchConfig prefetched;
  OffsetType input;

  static CASDEC_HOST_DEVICE CASDEC_INLINE BitPacking
  create(BufferIndexType dst, LevelIndexType level, uint8_t maxPackedWidth,
         OffsetType batchConfig, bitpack::BatchConfig prefetched,
         OffsetType input) {
    return {
        .code = kCode,
        .dst = dst,
        .level = level,
        .maxPackedWidth = maxPackedWidth,
        .batchConfig = batchConfig,
        .prefetched = prefetched,
        .input = input,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE bitpack::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    auto *batchConfigPtr =
        reinterpret_cast<const bitpack::BatchConfig *>(raw + batchConfig);
    auto *inputPtr = reinterpret_cast<const bitpack::WordType *>(raw + input);
    return {maxPackedWidth, batchConfigPtr, prefetched, inputPtr, batchId};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent,
                    "BitPacking(dst={}, level={}, maxPackedWidth={}, "
                    "batchConfig={}, prefetched={{...}}, input={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(level),
                    static_cast<unsigned>(maxPackedWidth), batchConfig, input);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = bitpack::Parameters<OutputLayout>;
  template <typename OutputLayout, unsigned W, bool Signed>
  using Atom = bitpack::Atom<OutputLayout, W, Signed>;
#endif
};
static_assert(sizeof(BitPacking) == 2 * kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Constant {
  static constexpr OpCode kCode = OpCode::Constant;
  static constexpr SchemeKind kSchemeKind = constant::kSchemeKind;
  OpCode code;
  BufferIndexType dst;

  LevelIndexType level;
  constant::ConstantValueType value;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Constant
  create(BufferIndexType dst, LevelIndexType level,
         constant::ConstantValueType value) {
    return {
        .code = kCode,
        .dst = dst,
        .level = level,
        .value = value,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE constant::Parameters<OutputLayout>
  toParams([[maybe_unused]] const std::byte *raw,
           [[maybe_unused]] unsigned batchId) const {
    return {value};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Constant(dst={}, level={}, value={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(level),
                    value);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = constant::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = constant::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Constant) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Delta {
  static constexpr OpCode kCode = OpCode::Delta;
  static constexpr SchemeKind kSchemeKind = delta::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;
  OffsetType base;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Delta create(BufferIndexType dst,
                                                       BufferIndexType src,
                                                       LevelIndexType level,
                                                       OffsetType base) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .level = level,
        .base = base,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE delta::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    auto *basePtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + base);
    return delta::Parameters<OutputLayout>(basePtr).batch(batchId);
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Delta(dst={}, src={}, level={}, base={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level), base);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = delta::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = delta::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Delta) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Dict {
  static constexpr OpCode kCode = OpCode::Dict;
  static constexpr SchemeKind kSchemeKind = dict::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;
  OffsetType values;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Dict create(BufferIndexType dst,
                                                      BufferIndexType src,
                                                      LevelIndexType level,
                                                      OffsetType values) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .level = level,
        .values = values,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE dict::Parameters<OutputLayout>
  toParams(const std::byte *raw, [[maybe_unused]] unsigned batchId) const {
    auto *valuesPtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + values);
    return {valuesPtr};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Dict(dst={}, src={}, level={}, values={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level), values);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = dict::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = dict::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Dict) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) FFOR {
  static constexpr OpCode kCode = OpCode::FFOR;
  static constexpr SchemeKind kSchemeKind = ffor::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;
  OffsetType base;

  static CASDEC_HOST_DEVICE CASDEC_INLINE FFOR create(BufferIndexType dst,
                                                      BufferIndexType src,
                                                      LevelIndexType level,
                                                      OffsetType base) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .level = level,
        .base = base,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE ffor::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    auto *basePtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + base);
    return ffor::Parameters<OutputLayout>(basePtr).batch(batchId);
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "FFOR(dst={}, src={}, level={}, base={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level), base);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = ffor::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = ffor::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(FFOR) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Frequency {
  static constexpr OpCode kCode = OpCode::Frequency;
  static constexpr SchemeKind kSchemeKind = frequency::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src : 4;
  BufferIndexType srcEmbedded : 4;

  LevelIndexType level;
  OffsetType base;
  OffsetType top;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Frequency
  create(BufferIndexType dst, BufferIndexType src, BufferIndexType srcEmbedded,
         LevelIndexType level, OffsetType base, OffsetType top) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .srcEmbedded = srcEmbedded,
        .level = level,
        .base = base,
        .top = top,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE frequency::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId,
           const typename OutputLayout::DType *exceptionsPtr,
           unsigned exceptionsOffset) const {
    auto *basePtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + base);
    auto *topPtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + top);
    return {basePtr, topPtr, batchId, exceptionsPtr, exceptionsOffset};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(
        out, indent,
        "Frequency(dst={}, src={}, srcEmbedded={}, level={}, base={}, top={})",
        static_cast<unsigned>(dst), static_cast<unsigned>(src),
        static_cast<unsigned>(srcEmbedded), static_cast<unsigned>(level), base,
        top);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = frequency::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = frequency::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Frequency) == 2 * kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Patch {
  static constexpr OpCode kCode = OpCode::Patch;
  static constexpr SchemeKind kSchemeKind = patch::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;
  OffsetType spans;
  OffsetType positions;
  OffsetType exceptions;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Patch
  create(BufferIndexType dst, BufferIndexType src, LevelIndexType level,
         OffsetType spans, OffsetType positions, OffsetType exceptions) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .level = level,
        .spans = spans,
        .positions = positions,
        .exceptions = exceptions,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE patch::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    auto *spansPtr = reinterpret_cast<const patch::Span *>(raw + spans);
    auto *positionsPtr =
        reinterpret_cast<const patch::PositionType *>(raw + positions);
    auto *exceptionsPtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw +
                                                               exceptions);
    return {spansPtr, positionsPtr, exceptionsPtr, batchId};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent,
                    "Patch(dst={}, src={}, level={}, spans={}, positions={}, "
                    "exceptions={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level), spans, positions, exceptions);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = patch::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = patch::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Patch) == 2 * kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) RLE {
  static constexpr OpCode kCode = OpCode::RLE;
  static constexpr SchemeKind kSchemeKind = rle::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src : 4;
  BufferIndexType srcEmbedded : 4;

  LevelIndexType level;
  OffsetType base;

  static CASDEC_HOST_DEVICE CASDEC_INLINE RLE
  create(BufferIndexType dst, BufferIndexType src, BufferIndexType srcEmbedded,
         LevelIndexType level, OffsetType base) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
        .srcEmbedded = srcEmbedded,
        .level = level,
        .base = base,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE rle::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId,
           const typename OutputLayout::DType *valuesPtr,
           unsigned valuesOffset) const {
    auto *basePtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + base);
    return {basePtr, batchId, valuesPtr, valuesOffset};
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(
        out, indent, "RLE(dst={}, src={}, srcEmbedded={}, level={}, base={})",
        static_cast<unsigned>(dst), static_cast<unsigned>(src),
        static_cast<unsigned>(srcEmbedded), static_cast<unsigned>(level), base);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = rle::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = rle::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(RLE) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Transpose {
  static constexpr OpCode kCode = OpCode::Transpose;
  static constexpr SchemeKind kSchemeKind = transpose::kSchemeKind;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  static CASDEC_HOST_DEVICE CASDEC_INLINE Transpose
  create(BufferIndexType dst, BufferIndexType src) {
    return {
        .code = kCode,
        .dst = dst,
        .src = src,
    };
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Transpose(dst={}, src={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(src));
  }
};
static_assert(sizeof(Transpose) == kOpAtomSize);

struct CASDEC_ALIGNAS(kOpAtomSize) Uncompressed {
  static constexpr OpCode kCode = OpCode::Uncompressed;
  static constexpr SchemeKind kSchemeKind = uncompressed::kSchemeKind;
  OpCode code;
  BufferIndexType dst;

  LevelIndexType level;
  OffsetType input;

  template <typename Layout>
  static CASDEC_HOST_DEVICE CASDEC_INLINE constexpr unsigned
  inputSizePerBatch() {
    return Layout::kSize;
  }

  static CASDEC_HOST_DEVICE CASDEC_INLINE Uncompressed
  create(BufferIndexType dst, LevelIndexType level, OffsetType input) {
    return {
        .code = kCode,
        .dst = dst,
        .level = level,
        .input = input,
    };
  }

  template <typename OutputLayout>
  CASDEC_HOST_DEVICE CASDEC_INLINE uncompressed::Parameters<OutputLayout>
  toParams(const std::byte *raw, unsigned batchId) const {
    auto *inputPtr =
        reinterpret_cast<const typename OutputLayout::DType *>(raw + input);
    return uncompressed::Parameters<OutputLayout>(inputPtr).batch(batchId);
  }

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "Uncompressed(dst={}, level={}, input={})",
                    static_cast<unsigned>(dst), static_cast<unsigned>(level),
                    input);
  }

#ifdef __CUDACC__
  template <typename OutputLayout>
  using Params = uncompressed::Parameters<OutputLayout>;
  template <typename OutputLayout>
  using Atom = uncompressed::Atom<OutputLayout>;
#endif
};
static_assert(sizeof(Uncompressed) == kOpAtomSize);

template <typename Op>
concept InputOp = Op::kSchemeKind == SchemeKind::Input;

template <typename Op>
concept IntermediateNormalOp =
    Op::kSchemeKind == SchemeKind::IntermediateNormal;

template <typename Op>
concept IntermediateEmbeddingOp =
    Op::kSchemeKind == SchemeKind::IntermediateEmbedding;

template <typename Op>
concept IntermediateOp =
    IntermediateNormalOp<Op> || IntermediateEmbeddingOp<Op>;

template <typename... Schemes>
struct FusedOpTraits;

// A fused Op consists of several decompression schemes.
// This is designed to reduce the number of shared memory read and writes, to
// mitigate MIO bottlenecks.
template <typename... Schemes>
struct CASDEC_ALIGNAS(kOpAtomSize) FusedOp;

// An InputOp fused op.
template <InputOp HeadScheme, typename... TailSchemes>
struct CASDEC_ALIGNAS(kOpAtomSize) FusedOp<HeadScheme, TailSchemes...> {
  static constexpr OpCode kCode =
      FusedOpTraits<HeadScheme, TailSchemes...>::kCode;
  static constexpr SchemeKind kSchemeKind = SchemeKind::Input;
  OpCode code;
  BufferIndexType dst;

  LevelIndexType level;

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "FusedOp(ops=[{}], dst={}, level={})",
                    FusedOpTraits<HeadScheme, TailSchemes...>::kDesc,
                    static_cast<unsigned>(dst), static_cast<unsigned>(level));
  }
};

struct CASDEC_ALIGNAS(kOpAtomSize) AnyInputFusedOp {
  OpCode code;
  BufferIndexType dst;

  LevelIndexType level;

  static CASDEC_HOST_DEVICE CASDEC_INLINE AnyInputFusedOp
  create(OpCode code, BufferIndexType dst, LevelIndexType level) {
    return {
        .code = code,
        .dst = dst,
        .level = level,
    };
  }
};
static_assert(sizeof(AnyInputFusedOp) == kOpAtomSize);

// An IntermediateOp fused op.
template <IntermediateOp HeadScheme, typename... TailSchemes>
struct CASDEC_ALIGNAS(kOpAtomSize) FusedOp<HeadScheme, TailSchemes...> {
  static constexpr OpCode kCode =
      FusedOpTraits<HeadScheme, TailSchemes...>::kCode;
  static constexpr SchemeKind kSchemeKind = SchemeKind::IntermediateNormal;
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;

  void dump(std::FILE *out, int indent = 0) const {
    indentedPrintLn(out, indent, "FusedOp(ops=[{}], dst={}, src={}, level={})",
                    FusedOpTraits<HeadScheme, TailSchemes...>::kDesc,
                    static_cast<unsigned>(dst), static_cast<unsigned>(src),
                    static_cast<unsigned>(level));
  }
};

struct CASDEC_ALIGNAS(kOpAtomSize) AnyIntermediateFusedOp {
  OpCode code;
  BufferIndexType dst;
  BufferIndexType src;

  LevelIndexType level;

  static CASDEC_HOST_DEVICE CASDEC_INLINE AnyIntermediateFusedOp
  create(OpCode code, BufferIndexType dst, BufferIndexType src,
         LevelIndexType level) {
    return {
        .code = code,
        .dst = dst,
        .src = src,
        .level = level,
    };
  }
};
static_assert(sizeof(AnyIntermediateFusedOp) == kOpAtomSize);

#define CASDEC_OP_FUSION_ITEM(...)                                             \
  template <>                                                                  \
  struct FusedOpTraits<__VA_ARGS__> {                                          \
    static constexpr OpCode kCode =                                            \
        OpCode::CASDEC_OP_FUSION_OPCODE(__VA_ARGS__);                          \
    static constexpr const char *kDesc = #__VA_ARGS__;                         \
  };                                                                           \
  static_assert(sizeof(FusedOp<__VA_ARGS__>) == kOpAtomSize);                  \
  static_assert(std::tuple_size_v<std::tuple<__VA_ARGS__>> <=                  \
                kOpFusionMaxSchemes);
CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM

template <typename Op>
struct IsFused : std::false_type {};
template <typename... Schemes>
struct IsFused<FusedOp<Schemes...>> : std::true_type {};
template <typename Op>
concept Fused = IsFused<std::remove_cvref_t<Op>>::value;

template <typename Op>
concept Simple = !Fused<Op> && !std::is_same_v<std::remove_cvref_t<Op>, Return>;

// Type-erased interface for any op.
struct CASDEC_ALIGNAS(kOpAtomSize) AnyOp {
  OpCode code;
  BufferIndexType dst;
};
static_assert(sizeof(AnyOp) == kOpAtomSize);

} // namespace op

// Can traverse a program on host or device.
class ProgramCounter {
  const std::byte *ptr;

public:
  CASDEC_HOST_DEVICE CASDEC_INLINE ProgramCounter() : ptr(nullptr) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE ProgramCounter(const std::byte *ptr)
      : ProgramCounter() {
    reset(ptr);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE void reset(const std::byte *ptr,
                                              unsigned skipDistance = 0) {
    this->ptr =
        CASDEC_ASSUME_ALIGNED(ptr + skipDistance * kOpAtomSize, kOpAtomSize);
  }

  template <typename Op>
  CASDEC_HOST_DEVICE CASDEC_INLINE const Op &advance() {
    const Op &inst = *reinterpret_cast<const Op *>(ptr);
    assert(inst.code == Op::kCode);
    ptr += sizeof(Op);
    return inst;
  }

  template <typename V, typename... Tags>
#ifdef __CUDA_ARCH__
  __device__ __forceinline__
#endif
      decltype(auto) accept(V &visitor, Tags... tags) {
    // TODO: In practice, this is usually run right after __syncwarp(), so
    // this load may have to wait for the shared memory stores, which is not
    // needed at all. We have to figure out the optimal insertion points for
    // __syncwarp().
    const auto opCode = *reinterpret_cast<const OpCode *>(ptr);

#ifdef CASDEC_SCHEME_ITEM
#error CASDEC_SCHEME_ITEM already defined
#endif
#define CASDEC_SCHEME_ITEM(Op)                                                 \
  case OpCode::Op: {                                                           \
    return visitor.visit(advance<op::Op>(), tags...);                          \
  }
#define CASDEC_OP_FUSION_ITEM(...)                                             \
  case OpCode::CASDEC_OP_FUSION_OPCODE(__VA_ARGS__): {                         \
    using namespace op;                                                        \
    return visitor.visit(advance<FusedOp<__VA_ARGS__>>(), tags...);            \
  }

    switch (opCode) {
      CASDEC_SCHEME_ITEM(Return)
      CASDEC_SCHEME_LIST
// Select the fusion list based on the compilation target.
#ifdef __CUDA_ARCH__
      CASDEC_OP_FUSION_LIST_SLIM
#else
      CASDEC_OP_FUSION_LIST_FULL
#endif
    default:
      CASDEC_UNREACHABLE("Unknown OpCode");
    }

#undef CASDEC_SCHEME_ITEM
#undef CASDEC_OP_FUSION_ITEM
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE const op::AnyOp &current() {
    return *reinterpret_cast<const op::AnyOp *>(ptr);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE bool
  operator<(const std::byte *other) const {
    return ptr < other;
  }
};

// An instruction node that can hold any instruction.
class InstructionNode {
  CASDEC_ALIGNAS(kOpAtomSize) std::byte data[3 * kOpAtomSize] = {};

  struct SizeVisitor {
    template <typename Op>
    size_t visit(const Op &) {
      return sizeof(Op);
    }
  };

public:
  template <typename Op>
  InstructionNode(Op &&op) {
    static_assert(std::is_trivially_copyable_v<std::remove_cvref_t<Op>> &&
                  alignof(Op) == kOpAtomSize && sizeof(Op) % kOpAtomSize == 0);
    static_assert(sizeof(Op) <= sizeof(data),
                  "You need to bump up InstructionNode data size");
    std::memcpy(data, &op, sizeof(Op));
  }
  InstructionNode() : InstructionNode(op::Return::create()) {}

  template <typename Op, typename... Args>
  static InstructionNode create(Args &&...args) {
    return InstructionNode(Op::create(std::forward<Args>(args)...));
  }

  const op::AnyOp &asAnyOp() const {
    return *reinterpret_cast<const op::AnyOp *>(data);
  }

  template <typename Op>
  const Op &as() const {
    const Op &inst = *reinterpret_cast<const Op *>(data);
    assert(inst.code == Op::kCode);
    return inst;
  }

  OpCode code() const { return asAnyOp().code; }
  BufferIndexType dst() const { return asAnyOp().dst; }

  template <typename V>
  decltype(auto) accept(V &visitor) const {
    auto pc = ProgramCounter(data);
    return pc.accept(visitor);
  }

  size_t size() const {
    auto visitor = SizeVisitor{};
    return accept(visitor);
  }

  size_t numAtoms() const { return size() / kOpAtomSize; }
};

// Can randomly read instructions on host.
struct InstructionSequence {
  std::span<const InstructionNode> data;

  template <std::ranges::contiguous_range R>
  InstructionSequence(R &&r)
      : data(std::ranges::data(r), std::ranges::size(r)) {}

  // Size of serialized raw data.
  size_t serializedSize() const;
  size_t numAtoms() const { return serializedSize() / kOpAtomSize; }

  // Serialize to raw data.
  void serializeTo(std::byte *raw) const;

  bool empty() const { return data.empty(); }
  size_t size() const { return data.size(); }
  const InstructionNode *begin() const { return data.data(); }
  const InstructionNode *end() const { return data.data() + data.size(); }
  const InstructionNode &operator[](size_t index) const { return data[index]; }
};

// Can randomly access instructions on host.
// Supports inserting and deleting instructions.
struct InstructionList {
  std::vector<InstructionNode> data;

  InstructionList() = default;

  // Create from raw data with explicit size.
  InstructionList(std::span<const std::byte> raw);

  InstructionSequence toSequence() const { return InstructionSequence(data); }
  operator InstructionSequence() const { return toSequence(); }

  size_t serializedSize() const { return toSequence().serializedSize(); }
  size_t numAtoms() const { return toSequence().numAtoms(); }
  void serializeTo(std::byte *raw) const { toSequence().serializeTo(raw); }

  bool empty() const { return data.empty(); }
  size_t size() const { return data.size(); }
  InstructionNode *begin() { return data.data(); }
  InstructionNode *end() { return data.data() + data.size(); }
  const InstructionNode *begin() const { return data.data(); }
  const InstructionNode *end() const { return data.data() + data.size(); }
  InstructionNode &operator[](size_t index) { return data[index]; }
  const InstructionNode &operator[](size_t index) const { return data[index]; };

  void pushBack(const InstructionNode &node) { data.push_back(node); }
  void insert(size_t index, const InstructionNode &node) {
    data.insert(data.begin() + index, node);
  }
  void append(InstructionSequence seq) {
    data.insert(data.end(), seq.begin(), seq.end());
  }
};

struct InstructionPrinter : ProgramCounter {
  std::FILE *out;
  int indent;
  InstructionPrinter(const std::byte *ptr, std::FILE *out, int indent = 0)
      : ProgramCounter(ptr), out(out), indent(indent) {}
  template <typename T>
  bool visit(const T &op) {
    op.dump(out, indent);
    return !std::is_same_v<T, op::Return>;
  }
  bool print() { return accept(*this); }
};

} // namespace casdec::plan

template <>
struct fmt::formatter<casdec::plan::OpCode> {
  constexpr auto parse(format_parse_context &ctx) const { return ctx.begin(); }
  template <typename FormatContext>
  constexpr auto format(const casdec::plan::OpCode &code,
                        FormatContext &ctx) const {
    return fmt::format_to(
        ctx.out(), "{}",
        casdec::plan::kOpCodeNames[static_cast<unsigned>(code)]);
  }
};
