#pragma once

#include <cstring>
#include <optional>
#include <vector>

#include "casdec/breakpoints.hpp"
#include "casdec/layout.hpp"

#include "./transpose/compress.hpp"

namespace casdec {

// If padding is disabled, segments may cross batch boundaries.
inline bool ablationNoPad() {
  static bool enabled = [] {
    auto *env = std::getenv("CASDEC_ABLATION_NO_PAD");
    return env && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

template <typename Layout = TransposedLayout<>>
struct EmbeddedSegment {
  std::vector<typename Layout::DType> items;

  // Current segment length.
  unsigned size() const { return items.size(); }

  // Add an item, and return the offset in the segment.
  unsigned add(typename Layout::DType value) {
    items.push_back(value);
    return items.size() - 1;
  }
};

// We strive to encode the segment in the same batch, without crossing the
// border, so that when the segment is decompressed lazily, we do not need to
// simultaneously handle 2 batches.
template <typename Layout = TransposedLayout<>>
class BreakPointsEncoder {
  static constexpr unsigned kBatchSize = Layout::kBatchSize;

  std::vector<BreakPointsType> breakPoints;
  std::vector<typename Layout::DType> items;

  std::optional<typename Layout::DType> preferredPadding;

  void padToFullBatches() {
    if (unsigned totalSize = items.size(); totalSize % kBatchSize != 0) {
      // Pad the items to integer multiple of the batch size, unless a preferred
      // padding value is given.
      auto replicated = preferredPadding.value_or(items.back());
      unsigned adjustedSize =
          (totalSize + kBatchSize - 1) / kBatchSize * kBatchSize;
      items.resize(adjustedSize);
      std::fill(items.begin() + totalSize, items.end(), replicated);
    }
  }

public:
  // Finished a segment. If it is too long that it is needed to be moved to the
  // next batch, replicate the last item in the previous segment until this
  // segment is entirely in the next batch.
  void commitSegment(const EmbeddedSegment<Layout> &appended) {
    assert(appended.size() <= kBatchSize && "Illegal segment.");

    // Fast path for segment == 0.
    if (appended.size() == 0) {
      breakPoints.push_back(items.size());
      return;
    }

    // Check the beginning of the segment and the end of the segment. If they
    // are in different batches, we need to replicate the previous segment.
    if (unsigned prevBreakPoint = items.size(),
        curBreakPoint = prevBreakPoint + appended.size();
        (curBreakPoint - 1) / kBatchSize != prevBreakPoint / kBatchSize &&
        !ablationNoPad()) {
      // Replicate the last item in the previous segment.
      padToFullBatches();
      // Adjust the previous break point.
      breakPoints.back() = items.size();
    }

    // Append the segment.
    items.resize(items.size() + appended.size());
    std::memcpy(items.data() + items.size() - appended.size(),
                appended.items.data(),
                appended.size() * sizeof(typename Layout::DType));

    // Add the break point of the current segment.
    breakPoints.push_back(items.size());
  }

  void setPreferredPadding(typename Layout::DType value) {
    preferredPadding = value;
  }

  // Now all the segments are done. We need to pad the items to integer multiple
  // of the batch size.
  void finalize() { padToFullBatches(); }

  // Transpose the items, and write the break points.
  void encode(BreakPointsType *breakPointsPtr,
              std::vector<typename Layout::DType> &items) const {
    items.resize(this->items.size());
    transpose::fallback::compressBatched<Layout>(
        this->items.data(), items.data(), items.size() / kBatchSize);
    std::copy(breakPoints.begin(), breakPoints.end(), breakPointsPtr);
  }
};

} // namespace casdec
