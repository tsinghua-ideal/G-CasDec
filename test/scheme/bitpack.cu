#include <random>

#include "casdec/casdec.hpp"
#include "casdec/scheme/bitpack/compress.hpp"
#include "casdec/scheme/bitpack/decompress.cuh"
#include "casdec/scheme/transpose/compress.hpp"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

TEST(test_bitpack, layout) {
  constexpr unsigned w = 13;
  using BitPackLayout = casdec::bitpack::Layout<w>;
  static_assert(BitPackLayout::kWordWidth == 32);
  static_assert(BitPackLayout::kWords == w << 5);
}

template <typename OutputLayout>
__global__ void decompressKernel(const casdec::bitpack::WordType *inputPtr,
                                 typename OutputLayout::DType *outputPtr,
                                 unsigned w, bool isSigned) {
  casdec::bitpack::dispatch(
      [&]<typename Dispatcher>(Dispatcher) {
        assert(Dispatcher::kPackedWidth == w &&
               Dispatcher::kSigned == isSigned);
        casdec::bitpack::decompressSingle<
            OutputLayout, Dispatcher::kPackedWidth, Dispatcher::kSigned>(
            inputPtr, outputPtr);
      },
      w, isSigned);
}

class TestBitPack : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize =
      casdec::CompressionDefaults::kElementSize;
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  using InputLayout = casdec::bitpack::Layout<0>;
  using OutputLayout = InputLayout::UncompressedLayout;

  static constexpr unsigned kPackedWidth = 13;

  std::vector<OutputLayout::DType> inputOrig =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  std::vector<OutputLayout::DType> inputRaw =
      std::vector<OutputLayout::DType>(OutputLayout::kBatchSize * kNumBatches);
  casdec::Buffer<casdec::bitpack::BatchConfig, kNumBatches> batchConfigs;
  casdec::Buffer<casdec::bitpack::WordType> input;
  casdec::Buffer<OutputLayout::DType, OutputLayout::kBatchSize * kNumBatches>
      output;

  void SetUp() override {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int> dist(
        casdec::bitpack::zigzagMin(kPackedWidth),
        casdec::bitpack::zigzagMax(kPackedWidth));
    for (auto &item : inputOrig) {
      item = dist(rng);
    }
    casdec::transpose::fallback::compressBatched<OutputLayout>(
        inputOrig.data(), inputRaw.data(), kNumBatches);
    auto compRes = casdec::bitpack::fallback::tryCompressBatched<OutputLayout>(
        inputRaw.data(), batchConfigs.writeHost(), kNumBatches,
        CASDEC_BITPACK_BIT_WIDTH_MAX_DEFAULT);
    ASSERT_TRUE(compRes);
    unsigned numLines =
        casdec::bitpack::numTotalLines(batchConfigs.readHostSpan());
    ASSERT_EQ(numLines, kPackedWidth * kNumBatches);
    std::vector<casdec::bitpack::WordType> tempInput(
        InputLayout::words(numLines));
    casdec::bitpack::fallback::compressBatched<OutputLayout>(
        inputRaw.data(), tempInput.data(), batchConfigs.readHost(),
        kNumBatches);
    input = std::move(tempInput);
  }
};

TEST_F(TestBitPack, decompress) {
  unsigned numLines = 0;
  for (unsigned batchId = 0; batchId < kNumBatches; batchId++) {
    const auto &batchConfig = batchConfigs.readHost()[batchId];
    const auto &[packedWidth, isSigned] = batchConfig.config;
    ASSERT_EQ(packedWidth, kPackedWidth);
    ASSERT_TRUE(isSigned);
    ASSERT_EQ(batchConfig.batchId, batchId);
    ASSERT_EQ(batchConfig.lineOffset, numLines);
    numLines += packedWidth;
  }
  ASSERT_EQ(casdec::bitpack::numTotalLines(batchConfigs.readHostSpan()),
            numLines);

  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout>
      <<<1, kNumThreads>>>(input.readDevice(), output.writeDevice(),
                           batchConfigs.readHost()[0].config.packedWidth,
                           batchConfigs.readHost()[0].config.isSigned);

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize; i++) {
    ASSERT_EQ(inputRaw[i], output.readHost()[i]);
  }
}

TEST_F(TestBitPack, bitpack_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  encoder.createNode<casdec::metadata::BitPacking>(
      kNumBatches, encoder.root(), batchConfigs.readHost(), input.readHost());
  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunk(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(output.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(inputRaw[i], output.readHost()[i]);
  }
}

TEST_F(TestBitPack, end_to_end) {
  auto compressed = casdec::fallback::compress(inputRaw, inputOrig.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);

  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(output.writeDevice()), output.sizeBytes());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < OutputLayout::kBatchSize * kNumBatches; i++) {
    ASSERT_EQ(inputRaw[i], output.readHost()[i]);
  }
}
