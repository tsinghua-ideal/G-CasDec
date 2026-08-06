#include <algorithm>
#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/patch/compress.hpp"
#include "casdec/scheme/patch/decompress.cuh"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

static_assert(sizeof(casdec::patch::PositionType) == sizeof(uint8_t));

template <typename OutputLayout>
__global__ void decompressKernel(
    const casdec::patch::Span *__restrict__ spansPtr,
    const casdec::patch::PositionType *__restrict__ positionsPtr,
    const typename OutputLayout::DType *__restrict__ exceptionsPtr,
    typename OutputLayout::DType *__restrict__ normalizedAndOutputPtr) {
  casdec::patch::decompress<OutputLayout>(
      {spansPtr, positionsPtr, exceptionsPtr, 0}, normalizedAndOutputPtr);
}

class TestPatch : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  static constexpr unsigned kPackedWidth = 4;

  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::Buffer<casdec::patch::Span,
                 casdec::patch::numSpans<OutputLayout>(kNumBatches)>
      spans;
  casdec::Buffer<casdec::patch::PositionType> positions;
  casdec::Buffer<OutputLayout::DType> exceptions;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      normalizedAndOutput;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<std::make_signed_t<OutputLayout::DType>>
        normalDist(casdec::bitpack::zigzagMin(kPackedWidth),
                   casdec::bitpack::zigzagMax(kPackedWidth));
    std::uniform_int_distribution<unsigned> positionDist(
        0, OutputLayout::kBatchSize - 1);
    std::uniform_int_distribution<OutputLayout::DType> exceptionDist(
        std::numeric_limits<OutputLayout::DType>::min(),
        std::numeric_limits<OutputLayout::DType>::max());
    std::ranges::generate(input, [&] {
      return static_cast<OutputLayout::DType>(normalDist(rng));
    });
    // Introduce some exceptions.
    for (unsigned batchId = 0; batchId < kNumBatches; batchId++) {
      for (unsigned i = 0; i < casdec::patch::kMaxNumEntries; i++) {
        unsigned index = batchId * OutputLayout::kBatchSize + positionDist(rng);
        input[index] = exceptionDist(rng);
      }
    }
    std::vector<casdec::patch::PositionType> tempPositions;
    std::vector<OutputLayout::DType> tempExceptions;
    casdec::patch::fallback::compressBatched<OutputLayout>(
        input.data(), normalizedAndOutput.writeHost(), spans.writeHost(),
        tempPositions, tempExceptions, kNumBatches);
    positions =
        casdec::Buffer<casdec::patch::PositionType>(tempPositions.size());
    exceptions = casdec::Buffer<OutputLayout::DType>(tempExceptions.size());
    positions.copyFromHost(tempPositions.data());
    exceptions.copyFromHost(tempExceptions.data());
  }
};

TEST_F(TestPatch, compress) {
  ASSERT_GT(positions.size(), 0u);
  ASSERT_EQ(casdec::patch::numEntriesFromSpans<OutputLayout>(spans.readHost(),
                                                             kNumBatches),
            positions.size());
}

TEST_F(TestPatch, spans) {
  auto *spansHost = spans.readHost();
  auto *positionsHost = positions.readHost();

  unsigned previousBatchEnd = 0;
  for (unsigned batchId = 0; batchId < kNumBatches; ++batchId) {
    auto previousLaneEnd = previousBatchEnd;
    unsigned batchCount = 0;
    for (unsigned lane = 0; lane < OutputLayout::kNumLanes; ++lane) {
      auto span = spansHost[batchId * OutputLayout::kNumLanes + lane];
      auto laneBegin = span.offset;
      auto laneEnd = laneBegin + span.count;
      ASSERT_LE(laneBegin, laneEnd);
      ASSERT_LE(laneEnd, positions.size());
      batchCount += span.count;
      if (span.count == 0) {
        continue;
      }
      ASSERT_EQ(previousLaneEnd, laneBegin);
      previousLaneEnd = laneEnd;
      for (unsigned i = laneBegin; i < laneEnd; ++i) {
        ASSERT_LT(positionsHost[i], OutputLayout::kNumIterations);
        if (i > laneBegin) {
          ASSERT_LT(positionsHost[i - 1], positionsHost[i]);
        }
      }
    }
    ASSERT_LE(batchCount, casdec::patch::kMaxNumEntries);
    previousBatchEnd = previousLaneEnd;
  }
  ASSERT_EQ(previousBatchEnd, positions.size());
}

TEST_F(TestPatch, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<1, kNumThreads>>>(
      spans.readDevice(), positions.readDevice(), exceptions.readDevice(),
      normalizedAndOutput.readWriteDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
    ASSERT_EQ(input[i], normalizedAndOutput.readHost()[i]);
  }
}

TEST(PatchPositions, sameIterationInDifferentLanes) {
  using OutputLayout = casdec::TransposedLayout<>;
  using DType = OutputLayout::DType;
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  constexpr unsigned kPosition = 7;
  static_assert(OutputLayout::kNumLanes > 1);
  static_assert(kPosition < OutputLayout::kNumIterations);

  std::vector<DType> input(OutputLayout::kBatchSize);
  for (unsigned i = 0; i < input.size(); ++i) {
    input[i] = static_cast<DType>(i);
  }

  auto expected = input;
  std::vector<casdec::patch::Span> spans(
      casdec::patch::numSpans<OutputLayout>(1));
  std::vector<casdec::patch::PositionType> positions = {
      static_cast<casdec::patch::PositionType>(kPosition),
      static_cast<casdec::patch::PositionType>(kPosition)};
  std::vector<DType> exceptions = {0x12345678u, 0x87654321u};
  spans[0] = casdec::patch::Span(0, 1);
  spans[1] = casdec::patch::Span(1, 1);
  expected[OutputLayout::physicalIndex(0, kPosition)] = exceptions[0];
  expected[OutputLayout::physicalIndex(1, kPosition)] = exceptions[1];

  casdec::Buffer<casdec::patch::Span, casdec::patch::numSpans<OutputLayout>(1)>
      spansBuffer;
  casdec::Buffer<casdec::patch::PositionType> positionsBuffer(positions);
  casdec::Buffer<DType> exceptionsBuffer(exceptions);
  casdec::Buffer<DType, OutputLayout::kBatchSize> output;
  spansBuffer.copyFromHost(spans.data());
  output.copyFromHost(input.data());

  decompressKernel<OutputLayout><<<1, kNumThreads>>>(
      spansBuffer.readDevice(), positionsBuffer.readDevice(),
      exceptionsBuffer.readDevice(), output.readWriteDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
    ASSERT_EQ(expected[i], output.readHost()[i]);
  }
}

TEST_F(TestPatch, patch_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);

  auto *patch = encoder.createNode<casdec::metadata::Patch>(
      kNumBatches, encoder.root(), spans.readHost(), positions.readHost(),
      reinterpret_cast<const std::byte *>(exceptions.readHost()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, patch->getNormalLink(),
      reinterpret_cast<const std::byte *>(normalizedAndOutput.readHost()));

  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(normalizedAndOutput.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], normalizedAndOutput.readHost()[i]);
  }
}

TEST_F(TestPatch, end_to_end) {
  auto compressed = casdec::fallback::compress(input, input.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(normalizedAndOutput.writeDevice()),
      normalizedAndOutput.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], normalizedAndOutput.readHost()[i]);
  }
}
