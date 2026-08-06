#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/ffor/compress.hpp"
#include "casdec/scheme/ffor/decompress.cuh"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename OutputLayout>
__global__ void
decompressKernel(const typename OutputLayout::DType *__restrict__ basePtr,
                 typename OutputLayout::DType *__restrict__ deltasAndOutputPtr,
                 unsigned numBatches) {
  casdec::ffor::decompressBatched<OutputLayout>({basePtr}, deltasAndOutputPtr,
                                                numBatches);
}

class TestFFOR : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  static constexpr unsigned kPackedWidth = 13;

  std::vector<OutputLayout::DType> inputOrig =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::Buffer<OutputLayout::DType, kNumBatches> base;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      deltasAndOutput;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> distDelta(
        casdec::bitpack::zigzagMin(kPackedWidth),
        casdec::bitpack::zigzagMax(kPackedWidth));
    auto reference = std::numeric_limits<OutputLayout::DType>::max() / 2;
    for (auto &item : inputOrig) {
      item = reference + distDelta(rng);
    }
    casdec::transpose::fallback::compressBatched<OutputLayout>(
        inputOrig.data(), input.data(), kNumBatches);
    casdec::ffor::fallback::compressBatched<OutputLayout>(
        input.data(), base.writeHost(), deltasAndOutput.writeHost(),
        kNumBatches);
  }
};

TEST_F(TestFFOR, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      base.readDevice(), deltasAndOutput.readWriteDevice(), kNumBatches);

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], deltasAndOutput.readHost()[i]);
  }
}

TEST_F(TestFFOR, ffor_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto *ffor = encoder.createNode<casdec::metadata::FFOR>(
      kNumBatches, encoder.root(),
      reinterpret_cast<const std::byte *>(base.readHost()));
  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, ffor->getNormalLink(),
      reinterpret_cast<const std::byte *>(deltasAndOutput.readHost()));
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

TEST_F(TestFFOR, end_to_end) {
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
