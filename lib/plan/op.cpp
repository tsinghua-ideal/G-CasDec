#include <numeric>

#include "casdec/plan/op.hpp"

namespace casdec::plan {

namespace {

struct SerializationVisitor {
  std::byte *ptr;

  template <typename Op>
  void visit(const Op &op) {
    std::memcpy(ptr, &op, sizeof(Op));
    ptr += sizeof(Op);
  }
};

struct DeserializationVisitor {
  template <typename Op>
  InstructionNode visit(const Op &op) {
    return op;
  }
};

} // namespace

size_t InstructionSequence::serializedSize() const {
  return std::accumulate(data.begin(), data.end(), size_t(0),
                         [](size_t acc, const InstructionNode &node) {
                           return acc + node.size();
                         });
}

void InstructionSequence::serializeTo(std::byte *raw) const {
  assert(reinterpret_cast<size_t>(raw) % kOpAtomSize == 0 &&
         "output not aligned");
  auto visitor = SerializationVisitor(raw);
  for (const auto &inst : *this) {
    inst.accept(visitor);
  }
}

InstructionList::InstructionList(std::span<const std::byte> raw) {
  assert(reinterpret_cast<size_t>(raw.data()) % kOpAtomSize == 0 &&
         "input not aligned");
  assert(raw.size() % kOpAtomSize == 0 && "input size not aligned");
  auto pc = ProgramCounter(raw.data());
  auto *sentinel = raw.data() + raw.size();
  auto visitor = DeserializationVisitor{};
  while (pc < sentinel) {
    pushBack(pc.accept(visitor));
  }
}

} // namespace casdec::plan
