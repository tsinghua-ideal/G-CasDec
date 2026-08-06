#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/constant/compress.hpp"
#include "casdec/scheme/constant/decompress.cuh"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename OutputLayout>
__global__ void
decompressKernel(casdec::constant::ConstantValueType constantValue,
                 typename OutputLayout::DType *__restrict__ outputPtr,
                 unsigned numBatches) {
  casdec::constant::decompressBatched<OutputLayout>({constantValue}, outputPtr,
                                                    numBatches);
}

class TestConstant : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::constant::ConstantValueType constantValue = 0;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      output;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> distConstantValue;
    constantValue = distConstantValue(rng);
    std::ranges::fill(input, static_cast<OutputLayout::DType>(constantValue));
    casdec::constant::fallback::compressBatched<OutputLayout>(
        input.data(), output.writeHost(), kNumBatches);
  }
};

TEST_F(TestConstant, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      constantValue, output.writeDevice(), kNumBatches);

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], output.readHost()[i]);
  }
}

TEST_F(TestConstant, constant_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto *constant = encoder.createNode<casdec::metadata::Constant>(
      kNumBatches, encoder.root(), constantValue);
  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(output.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], output.readHost()[i]);
  }
}

TEST_F(TestConstant, end_to_end) {
  auto compressed = casdec::fallback::compress(input, input.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(output.writeDevice()), output.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], output.readHost()[i]);
  }
}
