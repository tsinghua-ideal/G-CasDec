#pragma once

#include <cassert>

#include "casdec/layout.hpp"

namespace casdec {

// Break points of segments required by the current batch in the embedded chunk.
using BreakPointsType = uint32_t;

struct BreakPoints {
  const BreakPointsType *points;

  CASDEC_HOST_DEVICE CASDEC_INLINE BreakPoints(const BreakPointsType *points)
      : points(points) {}

  CASDEC_HOST_DEVICE CASDEC_INLINE const BreakPointsType *get() const {
    return points;
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE const BreakPointsType &
  at(unsigned batchId) const {
    return points[batchId];
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned
  embeddedSegmentBegin(unsigned batchId) const {
    return batchId == 0 ? 0 : at(batchId - 1);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE BreakPointsType
  embeddedSegmentEnd(unsigned batchId) const {
    return at(batchId);
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned
  embeddedSegmentBatchId(unsigned batchId) const {
    unsigned segmentB = embeddedSegmentBegin(batchId);
    [[maybe_unused]] unsigned segmentE = embeddedSegmentEnd(batchId);
    unsigned segmentBatchId = segmentB / DefaultLayout::kBatchSize;
    assert((segmentE - 1) / DefaultLayout::kBatchSize == segmentBatchId &&
           "Segment should be in the same batch");
    return segmentBatchId;
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE unsigned
  embeddedSegmentOffset(unsigned batchId) const {
    unsigned segmentB = embeddedSegmentBegin(batchId);
    return segmentB % DefaultLayout::kBatchSize;
  }

  CASDEC_HOST_DEVICE CASDEC_INLINE bool
  embeddedSegmentRequiresUpdate(unsigned batchId) const {
    return embeddedSegmentBatchId(batchId - 1) !=
           embeddedSegmentBatchId(batchId);
  }
};

} // namespace casdec
