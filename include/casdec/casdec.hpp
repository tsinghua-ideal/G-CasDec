#pragma once

#include <ranges>
#include <set>
#include <variant>

#include <fmt/format.h>

#include "casdec/chunk.hpp"
#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/scheme/all.hpp"
#include "casdec/util/alloc.hpp"

namespace casdec {

enum class LogicalType {
  Int32,
  Float32,
};
inline const char *kLogicalTypeNames[] = {
    "int32",
    "float32",
};
inline constexpr unsigned kLogicalTypeListSize =
    sizeof(kLogicalTypeNames) / sizeof(kLogicalTypeNames[0]);

inline const char *getLogicalTypeName(LogicalType logicalType) {
  return kLogicalTypeNames[static_cast<unsigned>(logicalType)];
}

struct BasicCompressionOptions {
  size_t numRows = 0;
  unsigned elementSize = CompressionDefaults::kElementSize;
  unsigned numBatchesPerChunk = CompressionDefaults::kNumBatchesPerChunk;
  LogicalType logicalType = LogicalType::Int32;
};

struct CascadingCompressionOptions {
  struct Cascading {
    unsigned maxDepth;
  };
  struct NonCascading {};
  struct FastLanesCpuTrees {};
  struct Custom {
    std::vector<SchemeTag> cascade;
  };

  using Kind = std::variant<Cascading, NonCascading, FastLanesCpuTrees, Custom>;

  Kind kind;
  std::optional<std::set<SchemeTag>> allowed = std::nullopt;
  std::set<SchemeTag> disallowed = {};

  static CascadingCompressionOptions
  cascading(unsigned maxDepth = CompressionDefaults::kMaxCascadingDepth) {
    return {.kind = Cascading{maxDepth}};
  }
  static CascadingCompressionOptions nonCascading() {
    return {.kind = NonCascading{}};
  }
  static CascadingCompressionOptions fastLanesCpuTrees() {
    return {.kind = FastLanesCpuTrees{}};
  }
  static CascadingCompressionOptions custom(std::vector<SchemeTag> cascade) {
    return {.kind = Custom{std::move(cascade)}};
  }

  CascadingCompressionOptions &allow(SchemeTag scheme) {
    if (!allowed.has_value()) {
      allowed.emplace();
    }
    allowed->insert(scheme);
    return *this;
  }

  CascadingCompressionOptions &disallow(SchemeTag scheme) {
    disallowed.insert(scheme);
    return *this;
  }

  std::set<SchemeTag> getPool() const {
    std::set<SchemeTag> pool;
    if (allowed.has_value()) {
      pool = *allowed;
    } else {
#define CASDEC_SCHEME_ITEM(name) pool.insert(SchemeTag::name);
      CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM
    }
    for (auto scheme : disallowed) {
      pool.erase(scheme);
    }
    return pool;
  }

  bool isCascading() const { return std::holds_alternative<Cascading>(kind); }
  bool isNonCascading() const {
    return std::holds_alternative<NonCascading>(kind);
  }
  bool isFastLanesCpuTrees() const {
    return std::holds_alternative<FastLanesCpuTrees>(kind);
  }
  bool isCustom() const { return std::holds_alternative<Custom>(kind); }

  const Cascading &asCascading() const { return std::get<Cascading>(kind); }
  const Custom &asCustom() const { return std::get<Custom>(kind); }
};

namespace fallback {

using CompressionResultType =
    AlignedVector<std::byte, chunk::kCompressedDataAlignment>;

CompressionResultType
compressChunk(const std::byte *uncompressed, unsigned elementSize,
              unsigned numBatches,
              const CascadingCompressionOptions &cascadingOptions =
                  CascadingCompressionOptions::cascading(),
              LogicalType logicalType = LogicalType::Int32);

// Compute padded size.
size_t preprocessColumnRows(size_t numRows);
// Pad and transpose.
void preprocessColumn(const std::byte *uncompressed, size_t numRows,
                      std::byte *result,
                      unsigned elementSize = CompressionDefaults::kElementSize);
template <std::ranges::contiguous_range R>
inline void
preprocessColumn(R &&uncompressed,
                 std::remove_cv_t<std::ranges::range_value_t<R>> *result) {
  using T = std::remove_cv_t<std::ranges::range_value_t<R>>;
  return preprocessColumn(
      reinterpret_cast<const std::byte *>(std::ranges::data(uncompressed)),
      std::ranges::size(uncompressed), reinterpret_cast<std::byte *>(result),
      sizeof(T));
}

CompressionResultType
compress(const std::byte *uncompressed,
         const BasicCompressionOptions &basicOptions,
         const CascadingCompressionOptions &cascadingOptions =
             CascadingCompressionOptions::cascading());

template <std::ranges::contiguous_range R>
inline CompressionResultType
compress(R &&uncompressed, size_t numRows,
         const CascadingCompressionOptions &cascadingOptions =
             CascadingCompressionOptions::cascading()) {
  using T = std::remove_cvref_t<std::ranges::range_value_t<R>>;
  BasicCompressionOptions basicOptions;
  basicOptions.numRows = numRows;
  basicOptions.elementSize = sizeof(T);
  return compress(
      reinterpret_cast<const std::byte *>(std::ranges::data(uncompressed)),
      basicOptions, cascadingOptions);
}

} // namespace fallback

void decompressChunk(const chunk::Metadata *metadata,
                     const std::byte *compressed, std::byte *decompressed,
                     cudaStream_t stream = nullptr);
void decompressChunkFloat(const chunk::Metadata *metadata,
                          const std::byte *compressed, std::byte *decompressed,
                          cudaStream_t stream = nullptr);

plan::LaunchPlan getColumnLaunchPlan(const plan::ColumnPlan &columnPlan,
                                     unsigned numRepetitions);
plan::LaunchPlan getColumnLaunchPlanFloat(const plan::ColumnPlan &columnPlan,
                                          unsigned numRepetitions);

void decompress(const plan::ColumnPlan &columnPlan,
                const plan::LaunchPlan &launchPlan, const std::byte *compressed,
                size_t compressedSize, std::byte *decompressed,
                size_t decompressedSize, cudaStream_t stream = nullptr);
void decompressFloat(const plan::ColumnPlan &columnPlan,
                     const plan::LaunchPlan &launchPlan,
                     const std::byte *compressed, size_t compressedSize,
                     std::byte *decompressed, size_t decompressedSize,
                     cudaStream_t stream = nullptr);

// Untranspose. Note: transposed data should be on device.
void postprocessColumn(std::byte *data, size_t numPaddedRows,
                       unsigned elementSize, cudaStream_t stream = nullptr);
template <std::ranges::contiguous_range R>
inline void postprocessColumn(R &&data, cudaStream_t stream = nullptr) {
  using T = std::remove_cv_t<std::ranges::range_value_t<R>>;
  return postprocessColumn(
      reinterpret_cast<std::byte *>(std::ranges::data(data)),
      std::ranges::size(data), sizeof(T), stream);
}

SchemeTag parseScheme(std::string_view schemeStr);
std::vector<SchemeTag> parseSchemes(std::string_view schemesStr);
LogicalType parseLogicalType(std::string_view logicalTypeStr);

} // namespace casdec

template <>
struct fmt::formatter<casdec::SchemeTag> {
  constexpr auto parse(format_parse_context &ctx) const { return ctx.begin(); }
  template <typename FormatContext>
  constexpr auto format(const casdec::SchemeTag &tag,
                        FormatContext &ctx) const {
    return fmt::format_to(ctx.out(), "{}", casdec::getSchemeName(tag));
  }
};

template <>
struct fmt::formatter<casdec::LogicalType> {
  constexpr auto parse(format_parse_context &ctx) const { return ctx.begin(); }
  template <typename FormatContext>
  constexpr auto format(const casdec::LogicalType &logicalType,
                        FormatContext &ctx) const {
    return fmt::format_to(ctx.out(), "{}",
                          casdec::getLogicalTypeName(logicalType));
  }
};
