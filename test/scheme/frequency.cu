#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/frequency/compress.hpp"
#include "casdec/scheme/frequency/decompress.cuh"
#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename OutputLayout>
__global__ void decompressKernel(
    const typename OutputLayout::DType *__restrict__ basePtr,
    const typename OutputLayout::DType top,
    typename OutputLayout::DType *__restrict__ exceptionsPtr,
    typename OutputLayout::DType *__restrict__ bitmapAndOutputPtr) {
  __shared__ typename OutputLayout::DType exceptions[OutputLayout::kBatchSize];
  casdec::transpose::decompress<OutputLayout>(exceptionsPtr, exceptions);
  casdec::frequency::decompress<OutputLayout>({basePtr, &top, 0, exceptions, 0},
                                              bitmapAndOutputPtr);
}

class TestFrequency : public ::testing::Test {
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
  casdec::Buffer<OutputLayout::DType, kNumBatches> top;
  casdec::Buffer<casdec::BreakPointsType, kNumBatches> breakPoints;
  casdec::Buffer<OutputLayout::DType> exceptions;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      bitmapAndOutput;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<OutputLayout::DType> dist(0);
    std::uniform_int_distribution<int> distProb(1, 100);
    constexpr int kProbTop = 70;
    // Frequency of frequency, to let us test 2-level VM.
    auto top1Value = dist(rng);
    auto top2Value = dist(rng);
    for (size_t i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
      auto value = top1Value;
      if (distProb(rng) > kProbTop) {
        value = top2Value;
        if (distProb(rng) > kProbTop) {
          value = dist(rng);
        }
      }
      inputOrig[i] = value;
    }
    casdec::transpose::fallback::compressBatched<OutputLayout>(
        inputOrig.data(), input.data(), kNumBatches);
    std::vector<OutputLayout::DType> tempExceptions;
    casdec::frequency::fallback::compressBatched<OutputLayout>(
        input.data(), base.writeHost(), bitmapAndOutput.writeHost(),
        top.writeHost(), breakPoints.writeHost(), tempExceptions, kNumBatches);
    exceptions = casdec::Buffer<OutputLayout::DType>(tempExceptions.size());
    exceptions.copyFromHost(tempExceptions.data());
  }
};

TEST_F(TestFrequency, compress) {
  for (unsigned batchId = 0; batchId < kNumBatches; batchId++) {
    auto top = this->top.readHost()[batchId];
    for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
      bool bit =
          bitmapAndOutput.readHost()[batchId * OutputLayout::kBatchSize + i];
      auto value = input[batchId * OutputLayout::kBatchSize + i];
      ASSERT_EQ(top != value, bit);
    }
  }
}

TEST_F(TestFrequency, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<1, kNumThreads>>>(
      base.readDevice(), top.readHost()[0], exceptions.readWriteDevice(),
      bitmapAndOutput.readWriteDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
    ASSERT_EQ(input[i], bitmapAndOutput.readHost()[i]);
  }
}

TEST_F(TestFrequency, frequency_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto dictChunkBatches = exceptions.size() / OutputLayout::kBatchSize;

  auto *frequency = encoder.createNode<casdec::metadata::Frequency>(
      kNumBatches, encoder.root(), breakPoints.readHost(),
      reinterpret_cast<const std::byte *>(base.readHost()),
      reinterpret_cast<const std::byte *>(top.readHost()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, frequency->getNormalLink(),
      reinterpret_cast<const std::byte *>(bitmapAndOutput.readHost()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      dictChunkBatches, frequency->getEmbeddedLink(),
      reinterpret_cast<const std::byte *>(exceptions.readHost()));

  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(bitmapAndOutput.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], bitmapAndOutput.readHost()[i]);
  }
}

TEST_F(TestFrequency, end_to_end) {
  auto compressed = casdec::fallback::compress(input, inputOrig.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(bitmapAndOutput.writeDevice()),
      bitmapAndOutput.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], bitmapAndOutput.readHost()[i]);
  }
}
