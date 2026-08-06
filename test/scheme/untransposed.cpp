#include "casdec/scheme/transpose/layout.hpp"

#include <gtest/gtest.h>

TEST(test_untransposed_layout, untransposed_layout) {
  using Layout = casdec::TransposedLayout<>;
  using UntransposedLayout = casdec::transpose::UntransposedLayout<Layout>;
  std::vector<typename Layout::DType> transposedData(Layout::kBatchSize);
  for (unsigned index = 0; index < Layout::kBatchSize; ++index) {
    ASSERT_EQ(UntransposedLayout::logicalToPhysical(index),
              Layout::logicalToPhysical(index));
    transposedData[Layout::logicalToPhysical(index)] = index;
  }
  constexpr unsigned kOffset = 42;
  auto layout = UntransposedLayout(transposedData.data(), kOffset);
  for (unsigned index = 0; index < Layout::kBatchSize - kOffset; ++index) {
    ASSERT_EQ(layout(index), index + kOffset);
  }
}
