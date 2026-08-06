#pragma once

#include <algorithm>

#include <fmt/ranges.h>

#include "casdec/plan/op.hpp"

namespace casdec::plan {

struct OpFusionKey {
  using Key = std::array<OpCode, kOpFusionMaxSchemes>;

  size_t n;
  Key ops;

  constexpr OpFusionKey() noexcept {
    n = 0;
    std::ranges::fill(ops, OpCode::Return);
  }

  constexpr OpFusionKey(std::initializer_list<OpCode> ops) : OpFusionKey() {
    assert(ops.size() <= kOpFusionMaxSchemes);
    n = ops.size();
    std::ranges::copy(ops, this->ops.begin());
  }

  constexpr bool operator==(const OpFusionKey &other) const noexcept = default;
  constexpr auto operator<=>(const OpFusionKey &other) const noexcept = default;

  constexpr size_t size() const noexcept { return n; }

  constexpr void pushBack(OpCode code) {
    assert(n < kOpFusionMaxSchemes);
    ops[n++] = code;
  }

  constexpr const OpCode *begin() const noexcept { return ops.data(); }
  constexpr const OpCode *end() const noexcept { return ops.data() + n; }
  constexpr OpCode *begin() noexcept {
    return const_cast<OpCode *>(std::as_const(*this).begin());
  }
  constexpr OpCode *end() noexcept {
    return const_cast<OpCode *>(std::as_const(*this).end());
  }

  constexpr const OpCode &operator[](size_t index) const {
    assert(index < n);
    return ops[index];
  }
  constexpr OpCode &operator[](size_t index) {
    return const_cast<OpCode &>(std::as_const(*this)[index]);
  }
};

struct OpFusionTable {
  using enum OpCode;

  using Value = OpCode;
  using Pair = std::pair<OpFusionKey, Value>;

  std::array<Pair, kOpFusionListSize> table;
  constexpr OpFusionTable() noexcept
      : table{
#define CASDEC_OP_FUSION_ITEM(...)                                             \
  Pair{OpFusionKey{__VA_ARGS__}, CASDEC_OP_FUSION_OPCODE(__VA_ARGS__)},
            CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM
        } {
    std::ranges::sort(table, std::ranges::less{}, &Pair::first);
  }

  constexpr std::optional<Value> find(const OpFusionKey &key) const noexcept {
    auto *it =
        std::ranges::lower_bound(table, key, std::ranges::less{}, &Pair::first);
    if (it == table.end() || it->first != key) {
      return std::nullopt;
    }
    return it->second;
  }
};

} // namespace casdec::plan

template <>
struct fmt::formatter<casdec::plan::OpFusionKey> {
  constexpr auto parse(format_parse_context &ctx) const { return ctx.begin(); }
  template <typename FormatContext>
  constexpr auto format(const casdec::plan::OpFusionKey &key,
                        FormatContext &ctx) const {
    return fmt::format_to(ctx.out(), "[{}]", fmt::join(key, ", "));
  }
};
