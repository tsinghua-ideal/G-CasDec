#include "casdec/layout.hpp"

#include <gtest/gtest.h>

TEST(test_layout, transposed_layout_traits) {
  using Layout = casdec::TransposedLayoutTraits<>;
  for (unsigned i = 0; i < Layout::kBatchSize; i++) {
    ASSERT_EQ(
        Layout::logicalToPhysicalUnified(Layout::physicalToLogicalUnified(i)),
        i);
    ASSERT_EQ(
        Layout::physicalToLogicalUnified(Layout::logicalToPhysicalUnified(i)),
        i);
  }
}

TEST(test_layout, transposed_layout) {
  using Layout = casdec::TransposedLayout<>;
  for (unsigned lane = 0; lane < Layout::kNumLanes; lane++) {
    for (unsigned i = 0; i < Layout::kNumIterations; i++) {
      unsigned logical = Layout::logicalIndex(lane, i);
      unsigned physical = Layout::physicalIndex(lane, i);
      ASSERT_EQ(Layout::logicalToPhysical(logical), physical);
      ASSERT_EQ(Layout::physicalToLogical(physical), logical);

      auto [lane_, i_] = Layout::laneAndIteratorFromLogical(logical);
      ASSERT_EQ(lane_, lane);
      ASSERT_EQ(i_, i);
    }
  }
}
