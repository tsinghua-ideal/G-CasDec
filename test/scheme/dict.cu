#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/dict/compress.hpp"
#include "casdec/scheme/dict/decompress.cuh"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename OutputLayout>
__global__ void
decompressKernel(const typename OutputLayout::DType *__restrict__ valuesPtr,
                 typename OutputLayout::DType *__restrict__ indicesAndOutputPtr,
                 unsigned numBatches) {
  casdec::dict::decompressBatched<OutputLayout>(
      {valuesPtr}, indicesAndOutputPtr, numBatches);
}

class TestDict : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  static constexpr unsigned kDictSize = 256;

  std::vector<OutputLayout::DType> dictOrig =
      std::vector<OutputLayout::DType>(kDictSize);
  std::vector<OutputLayout::DType> inputOrig =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::Buffer<OutputLayout::DType> values;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      indicesAndOutput;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<unsigned> distDict(0, kDictSize - 1);
    std::uniform_int_distribution<OutputLayout::DType> distValue;
    for (auto &dictItem : dictOrig) {
      dictItem = distValue(rng);
    }
    for (auto &item : inputOrig) {
      item = dictOrig.at(distDict(rng));
    }
    casdec::transpose::fallback::compressBatched<OutputLayout>(
        inputOrig.data(), input.data(), kNumBatches);
    std::vector<OutputLayout::DType> tempValues;
    casdec::dict::fallback::compressBatched<OutputLayout>(
        input.data(), indicesAndOutput.writeHost(), tempValues, kNumBatches);
    values = casdec::Buffer<OutputLayout::DType>(tempValues.size());
    values.copyFromHost(tempValues.data());
  }
};

TEST_F(TestDict, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      values.readDevice(), indicesAndOutput.readWriteDevice(), kNumBatches);

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], indicesAndOutput.readHost()[i]);
  }
}

TEST_F(TestDict, dict_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto *dict = encoder.createNode<casdec::metadata::Dict>(
      kNumBatches, encoder.root(),
      reinterpret_cast<const std::byte *>(values.readHost()), values.size());
  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, dict->getNormalLink(),
      reinterpret_cast<const std::byte *>(indicesAndOutput.readHost()));
  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(indicesAndOutput.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], indicesAndOutput.readHost()[i]);
  }
}

TEST_F(TestDict, end_to_end) {
  auto compressed = casdec::fallback::compress(input, inputOrig.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(indicesAndOutput.writeDevice()),
      indicesAndOutput.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(input[i], indicesAndOutput.readHost()[i]);
  }
}
