#pragma once

#include <limits>
#include <map>
#include <vector>

#include "casdec/layout.hpp"

#include "./common.hpp"

namespace casdec::dict::fallback {

template <typename InputLayout = TransposedLayout<>>
inline bool
compressBatched(const typename InputLayout::DType *__restrict__ inputPtr,
                typename InputLayout::DType *__restrict__ indicesPtr,
                std::vector<typename InputLayout::DType> &values,
                unsigned numBatches) {
  const auto input = InputLayout(inputPtr);
  const auto indices = InputLayout(indicesPtr);
  // value -> code
  std::map<typename InputLayout::DType, unsigned> map;
  for (unsigned batchId = 0; batchId < numBatches; batchId++) {
    for (unsigned logicalIndex = 0; logicalIndex < InputLayout::kBatchSize;
         logicalIndex++) {
      auto physicalIndex = InputLayout::logicalToPhysical(logicalIndex);
      auto value = input.batch(batchId)[physicalIndex];
      unsigned code;
      if (auto it = map.find(value); it != map.end()) {
        code = it->second;
      } else {
        code = map.size();
        map.try_emplace(value, code);
        values.push_back(value);
      }
      indices.batch(batchId)[physicalIndex] = code;
    }
  }
  assert(values.size() == map.size());
  assert(values.size() <
             std::numeric_limits<typename InputLayout::DType>::max() &&
         "Too many unique values");
  // We should not allow a dictionary with too many entries.
  return values.size() <= kMaxNumEntries;
}

} // namespace casdec::dict::fallback
