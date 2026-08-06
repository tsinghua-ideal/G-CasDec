#pragma once

#include "casdec/plan.hpp"

namespace casdec::runtime {

struct CASDEC_ALIGNAS(GPUTraits::kSharedMemoryMaxAlignment) VMCache {
  // Updated every batch.
  uint8_t batchId[plan::kMaxNumLevels];
  uint16_t embeddedSegmentBegin[plan::kMaxNumLevels - 1];
  unsigned embeddedSegmentEnd[plan::kMaxNumLevels - 1];
  unsigned skipDistance;
};

} // namespace casdec::runtime
