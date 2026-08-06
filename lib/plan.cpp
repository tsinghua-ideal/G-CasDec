#include <ranges>

#include <fmt/ranges.h>

#include "casdec/chunk.hpp"
#include "casdec/plan/op.hpp"
#include "casdec/runtime/cache.hpp"

namespace casdec::plan {

unsigned Metadata::sharedMemory() const {
  return plan::kPlanSize + static_cast<unsigned>(sizeof(runtime::VMCache)) +
         numBuffers * DefaultLayout::size(elementSize * 8u);
}

void Metadata::dump(std::FILE *out, int level) const {
  indentedPrintLn(
      out, level,
      "plan::Metadata(elementSize={}, numBatches={}, numLevels={}, "
      "numBuffers={}, sharedMemory={}, numInstructionAtoms={}, "
      "skipDistance=[{}], breakPoints=[{}])",
      static_cast<unsigned>(elementSize), static_cast<unsigned>(numBatches),
      static_cast<unsigned>(numLevels), static_cast<unsigned>(numBuffers),
      sharedMemory(), static_cast<unsigned>(numInstructionAtoms),
      fmt::join(skipDistance | std::views::take(numLevels), ", "),
      fmt::join(breakPoints | std::views::take(numLevels - 1), ", "));
}

void Plan::dump(std::FILE *out, int level) const {
  indentedPrintLn(out, level, "plan::Plan(");
  indentedPrintLn(out, level + 1, "metadata=");
  Metadata::dump(out, level + 2);
  indentedPrintLn(out, level + 1, "instructions=[");
  auto printer = InstructionPrinter(instructions, out, level + 2);
  while (printer.print())
    ;
  indentedPrintLn(out, level + 1, "]");
  indentedPrintLn(out, level, ")");
}

} // namespace casdec::plan
