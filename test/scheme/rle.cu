#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/rle/compress.hpp"
#include "casdec/scheme/rle/decompress.cuh"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename OutputLayout>
__global__ void decompressKernel(
    const typename OutputLayout::DType *__restrict__ basePtr,
    typename OutputLayout::DType *__restrict__ valuesPtr,
    typename OutputLayout::DType *__restrict__ deltasAndOutputPtr) {
  __shared__ typename OutputLayout::DType values[OutputLayout::kBatchSize];
  casdec::transpose::decompress<OutputLayout>(valuesPtr, values);
  casdec::rle::decompress<OutputLayout>({basePtr, 0, values, 0},
                                        deltasAndOutputPtr);
}

class TestRLE : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  std::vector<OutputLayout::DType> inputOrig =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::Buffer<OutputLayout::DType, OutputLayout::kNumLanes * kNumBatches>
      base;
  casdec::Buffer<casdec::BreakPointsType, kNumBatches> breakPoints;
  casdec::Buffer<OutputLayout::DType> values;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      deltasAndOutput;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<unsigned> runningLengthDist(10, 20);
    std::uniform_int_distribution<OutputLayout::DType> valueDist(
        std::numeric_limits<OutputLayout::DType>::min(),
        std::numeric_limits<OutputLayout::DType>::max());
    size_t i = 0;
    while (i < OutputLayout::kBatchSize * kNumBatches) {
      unsigned runningLength = runningLengthDist(rng);
      auto value = valueDist(rng);
      for (size_t j = 0;
           j < runningLength && i < OutputLayout::kBatchSize * kNumBatches;
           j++, i++) {
        inputOrig[i] = value;
      }
    }
    casdec::transpose::fallback::compressBatched<OutputLayout>(
        inputOrig.data(), input.data(), kNumBatches);
    std::vector<OutputLayout::DType> tempValues;
    casdec::rle::fallback::compressBatched<OutputLayout>(
        input.data(), base.writeHost(), deltasAndOutput.writeHost(),
        breakPoints.writeHost(), tempValues, kNumBatches);
    values = casdec::Buffer<OutputLayout::DType>(tempValues.size());
    values.copyFromHost(tempValues.data());
  }
};

TEST_F(TestRLE, compress) {
  for (unsigned batchId = 0; batchId < kNumBatches; batchId++) {
    auto dictB = batchId == 0 ? 0u : breakPoints.readHost()[batchId - 1];
    auto dictE = breakPoints.readHost()[batchId];
    // They must fall in the same 1024 values.
    ASSERT_EQ(dictB / OutputLayout::kBatchSize,
              (dictE - 1) / OutputLayout::kBatchSize);
  }
}

TEST_F(TestRLE, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout>
      <<<1, kNumThreads>>>(base.readDevice(), values.readWriteDevice(),
                           deltasAndOutput.readWriteDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
    ASSERT_EQ(input[i], deltasAndOutput.readHost()[i]);
  }
}

TEST_F(TestRLE, rle_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto dictChunkBatches = values.size() / OutputLayout::kBatchSize;

  auto *rle = encoder.createNode<casdec::metadata::RLE>(
      kNumBatches, encoder.root(), breakPoints.readHost(),
      reinterpret_cast<const std::byte *>(base.readHost()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, rle->getNormalLink(),
      reinterpret_cast<const std::byte *>(deltasAndOutput.readHost()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      dictChunkBatches, rle->getEmbeddedLink(),
      reinterpret_cast<const std::byte *>(values.readHost()));

  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(deltasAndOutput.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], deltasAndOutput.readHost()[i]);
  }
}

TEST_F(TestRLE, end_to_end) {
  auto compressed = casdec::fallback::compress(input, inputOrig.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(deltasAndOutput.writeDevice()),
      deltasAndOutput.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], deltasAndOutput.readHost()[i]);
  }
}
