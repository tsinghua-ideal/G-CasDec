#pragma once

#include <atomic>
#include <map>
#include <mutex>

#include <fmt/ostream.h>
#include <spdlog/spdlog.h>

#include "casdec/plan/fusion.hpp"
#include "casdec/plan/op.hpp"
#include "casdec/scheme/all.hpp"
#include "casdec/scheme/bitpack/utils.hpp"

namespace casdec::statistics {

inline constexpr unsigned kNumBufferBuckets = plan::kOutputBufferIndex;

// Number of chunks processed.
inline std::atomic<long> numChunks = 0;
// Number of batches processed.
inline std::atomic<long> numBatches = 0;

// Number of numLevels.
inline std::atomic<long> numNumLevels[plan::kMaxNumLevels + 1] = {};
// Number of numBuffers.
inline std::atomic<long> numNumBuffers[kNumBufferBuckets] = {};
// Number of numBuffers before column-level outlier adjustment.
inline std::atomic<long> numOriginalNumBuffers[kNumBufferBuckets] = {};
// Number of chunks whose best encoding was replaced by a lower-buffer encoding.
inline std::atomic<long> numBufferOutlierChunks = 0;
// Sum of original compressed sizes for chunks replaced by lower-buffer
// encoders.
inline std::atomic<long> bufferOutlierOriginalSize = 0;
// Sum of compressed size increments from lower-buffer replacement.
inline std::atomic<long> bufferOutlierSizeIncrement = 0;

// Number of chunks where G-ALP sampling would choose ALP-RD.
inline std::atomic<long> numAlpRdFallbackNeeded = 0;

// Number of batches processed by bit-packing.
inline std::atomic<long> numBitPackingBatches = 0;
inline std::atomic<long> numBitPackingBatchesSigned = 0;
// numBitPackingBitWidth[i] = number of batches processed with packed width i.
inline std::atomic<long>
    numBitPackingBitWidth[CASDEC_BITPACK_BIT_WIDTH_MAX_FULL + 1] = {};

inline std::atomic<long> numDictLength = 0;

// Number of schemes.
#define CASDEC_SCHEME_ITEM(name)                                               \
  inline std::atomic<long> CASDEC_CAT(numScheme, name) = 0;
CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

inline void countScheme(SchemeTag scheme) {
  switch (scheme) {
#define CASDEC_SCHEME_ITEM(name)                                               \
  case SchemeTag::name: {                                                      \
    CASDEC_CAT(numScheme, name)++;                                             \
    break;                                                                     \
  }
    CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM
  }
}

// Number of fusions performed.
#define CASDEC_OP_FUSION_ITEM(...)                                             \
  inline std::atomic<long> CASDEC_CAT(numFused, __VA_ARGS__) = 0;
CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM

inline void countFusion(plan::OpCode code) {
  switch (code) {
#define CASDEC_OP_FUSION_ITEM(...)                                             \
  case plan::OpCode::CASDEC_OP_FUSION_OPCODE(__VA_ARGS__): {                   \
    CASDEC_CAT(numFused, __VA_ARGS__)++;                                       \
    break;                                                                     \
  }
    CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM
  default: {
    // Not a fusion op.
    CASDEC_UNREACHABLE("Not a fusion op");
  }
  }
}

class FailedFusions {
  std::mutex mutex;
  std::map<plan::OpFusionKey, long> num;

public:
  std::lock_guard<std::mutex> lock() { return std::lock_guard(mutex); }
  void count(const plan::OpFusionKey &ops) {
    auto _ = lock();
    num[ops]++;
  }
  const std::map<plan::OpFusionKey, long> &
  get(const std::lock_guard<std::mutex> &) const {
    return num;
  }
};

inline FailedFusions failedFusions;

inline void countFailedFusion(const plan::OpFusionKey &ops) {
  failedFusions.count(ops);
}

inline void logCompressionStatistics() {
  spdlog::info("Chunks processed: {}", numChunks.load());
  spdlog::info("Batches processed: {}", numBatches.load());

  spdlog::info("Number of numLevels:");
  for (unsigned i = 0; i <= plan::kMaxNumLevels; ++i) {
    spdlog::info("  {}: {}", i, numNumLevels[i].load());
  }
  spdlog::info("Number of numBuffers:");
  for (unsigned i = 0; i < kNumBufferBuckets; ++i) {
    spdlog::info("  {}: {}", i, numNumBuffers[i].load());
  }
  spdlog::info("Number of original numBuffers:");
  for (unsigned i = 0; i < kNumBufferBuckets; ++i) {
    spdlog::info("  {}: {}", i, numOriginalNumBuffers[i].load());
  }
  spdlog::info("Buffer outlier chunks: {}", numBufferOutlierChunks.load());
  spdlog::info("Buffer outlier original size: {}",
               bufferOutlierOriginalSize.load());
  spdlog::info("Buffer outlier size increment: {}",
               bufferOutlierSizeIncrement.load());
  spdlog::info("ALP-RD fallback needed: {}", numAlpRdFallbackNeeded.load());

  spdlog::info("Bit-packing processed {} batches, of which {} are signed",
               numBitPackingBatches.load(), numBitPackingBatchesSigned.load());
  for (unsigned w = 0; w <= CASDEC_BITPACK_BIT_WIDTH_MAX_FULL; ++w) {
    spdlog::info("  Batches processed with packed width {}: {}", w,
                 numBitPackingBitWidth[w].load());
  }

  spdlog::info("Scheme usage statistics:");
#define CASDEC_SCHEME_ITEM(name)                                               \
  spdlog::info("  {}: {}", #name, CASDEC_CAT(numScheme, name).load());
  CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

  spdlog::info("Fusion statistics:");
#define CASDEC_OP_FUSION_ITEM(...)                                             \
  spdlog::info("  {}: {}",                                                     \
               CASDEC_TOSTRING(CASDEC_OP_FUSION_OPCODE(__VA_ARGS__)),          \
               CASDEC_CAT(numFused, __VA_ARGS__).load());
  CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM

  spdlog::info("Failed fusion attempts:");
  {
    auto lock = failedFusions.lock();
    for (const auto &[ops, count] : failedFusions.get(lock)) {
      spdlog::info("  {}: {}", ops, count);
    }
  }
}

// Output CSV
inline void writeCompressionStatistics(std::ostream &os) {
  os << "numChunks," << numChunks.load() << "\n";
  os << "numBatches," << numBatches.load() << "\n";

  for (unsigned i = 0; i <= plan::kMaxNumLevels; ++i) {
    os << "numNumLevels[" << i << "]," << numNumLevels[i].load() << "\n";
  }
  for (unsigned i = 0; i < kNumBufferBuckets; ++i) {
    os << "numNumBuffers[" << i << "]," << numNumBuffers[i].load() << "\n";
  }
  for (unsigned i = 0; i < kNumBufferBuckets; ++i) {
    os << "numOriginalNumBuffers[" << i << "],"
       << numOriginalNumBuffers[i].load() << "\n";
  }
  os << "numBufferOutlierChunks," << numBufferOutlierChunks.load() << "\n";
  os << "bufferOutlierOriginalSize," << bufferOutlierOriginalSize.load()
     << "\n";
  os << "bufferOutlierSizeIncrement," << bufferOutlierSizeIncrement.load()
     << "\n";
  os << "numAlpRdFallbackNeeded," << numAlpRdFallbackNeeded.load() << "\n";

  os << "numBitPackingBatches," << numBitPackingBatches.load() << "\n";
  os << "numBitPackingBatchesSigned," << numBitPackingBatchesSigned.load()
     << "\n";

  for (unsigned w = 0; w <= CASDEC_BITPACK_BIT_WIDTH_MAX_FULL; ++w) {
    os << "numBitPackingBitWidth[" << w << "],"
       << numBitPackingBitWidth[w].load() << "\n";
  }

#define CASDEC_SCHEME_ITEM(name)                                               \
  os << CASDEC_TOSTRING(CASDEC_CAT(numScheme, name)) << ","                    \
     << CASDEC_CAT(numScheme, name).load() << "\n";
  CASDEC_SCHEME_LIST
#undef CASDEC_SCHEME_ITEM

#define CASDEC_OP_FUSION_ITEM(...)                                             \
  os << CASDEC_TOSTRING(CASDEC_CAT(numFused, __VA_ARGS__)) << ","              \
     << CASDEC_CAT(numFused, __VA_ARGS__).load() << "\n";
  CASDEC_OP_FUSION_LIST_FULL
#undef CASDEC_OP_FUSION_ITEM

  {
    auto lock = failedFusions.lock();
    for (const auto &[ops, count] : failedFusions.get(lock)) {
      // E.g., numFailed:BitPacking-FFOR-Patch,42
      fmt::print(os, "numFailed:{},{}\n", fmt::join(ops, "-"), count);
    }
  }
}

} // namespace casdec::statistics
