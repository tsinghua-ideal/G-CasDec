#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "casdec/casdec.hpp"
#include "casdec/scheme/alp/compress.hpp"
#include "casdec/scheme/alp/decompress.cuh"
#include "casdec/scheme/mainloop.cuh"
#include "casdec/storage/metadata.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/statistics.hpp"

#include <gtest/gtest.h>

namespace {

template <typename OutputLayout>
__global__ void
decompressKernel(const casdec::alp::BreakPointType *__restrict__ breakPointsPtr,
                 const casdec::alp::Scale *__restrict__ scalesPtr,
                 const casdec::alp::Span *__restrict__ spansPtr,
                 const casdec::alp::PositionType *__restrict__ positionsPtr,
                 const casdec::alp::ExceptionType *__restrict__ exceptionsPtr,
                 typename OutputLayout::DType *__restrict__ fixedAndOutputPtr) {
  const unsigned batchId = blockIdx.x;
  auto *batchPtr = fixedAndOutputPtr + batchId * OutputLayout::kBatchSize;
  typename casdec::alp::Atom<OutputLayout>::Params params(
      breakPointsPtr, scalesPtr, spansPtr, positionsPtr, exceptionsPtr,
      batchId);
  casdec::Fragment<OutputLayout> input;
  input.load(batchPtr);
  auto output = casdec::GenericMemoryOutputFunctor<OutputLayout>(batchPtr);
  casdec::mainloop::decompress(casdec::alp::Atom<OutputLayout>(params), input,
                               output);
}

class TestALP : public ::testing::Test {
protected:
  static constexpr unsigned kElementSize = sizeof(float);
  static constexpr unsigned kNumBatches =
      casdec::CompressionDefaults::kNumBatchesPerChunk;
  static constexpr unsigned kNumThreadBlocks = kNumBatches;
  using OutputLayout = casdec::TransposedLayout<>;

  static constexpr unsigned kNumValues = OutputLayout::kBatchSize * kNumBatches;
  static constexpr unsigned kDatabaseDecimalDigits = 2;
  static constexpr std::uint32_t kNegativeZeroBits = 0x80000000u;

  std::vector<float> inputOrig;
  std::vector<OutputLayout::DType> input =
      std::vector<OutputLayout::DType>(kNumValues);
  casdec::Buffer<casdec::alp::BreakPointType, kNumBatches> breakPoints;
  casdec::Buffer<casdec::alp::Scale, kNumBatches> scales;
  casdec::Buffer<casdec::alp::Span> spans;
  casdec::Buffer<casdec::alp::PositionType> positions;
  casdec::Buffer<casdec::alp::ExceptionType> exceptions;
  casdec::Buffer<OutputLayout::DType, kNumValues> fixedAndOutput;

  static float centsToFloat(std::int64_t cents) {
    return static_cast<float>(cents) * 0.01f;
  }

  static std::vector<float> databaseDecimalValues() {
    std::vector<float> values(kNumValues);
    for (unsigned i = 0; i < values.size(); ++i) {
      const auto cents = static_cast<int>(i % 10000) - 5000;
      values[i] = centsToFloat(cents);
    }
    return values;
  }

  static std::vector<float> databaseDecimalValuesWithOutliers() {
    auto values = databaseDecimalValues();
    values[17] = centsToFloat(3'000'000'000);
    values[513] = centsToFloat(-3'000'000'000);
    return values;
  }

  static std::vector<float> specialValues() {
    auto values = databaseDecimalValues();
    values[37] = std::bit_cast<float>(kNegativeZeroBits);
    values[1029] = std::numeric_limits<float>::infinity();
    values[1500] = -std::numeric_limits<float>::infinity();
    values[4099] = std::numeric_limits<float>::quiet_NaN();
    return values;
  }

  static std::vector<OutputLayout::DType>
  preprocess(const std::vector<float> &values) {
    std::vector<OutputLayout::DType> result(kNumValues);
    casdec::fallback::preprocessColumn(
        reinterpret_cast<const std::byte *>(values.data()), values.size(),
        reinterpret_cast<std::byte *>(result.data()), sizeof(float));
    return result;
  }

  struct Compressed {
    std::vector<float> inputOrig;
    std::vector<OutputLayout::DType> input;
    std::vector<OutputLayout::DType> fixed;
    std::vector<casdec::alp::BreakPointType> breakPoints;
    std::vector<casdec::alp::Scale> scales;
    std::vector<casdec::alp::Span> spans;
    std::vector<casdec::alp::PositionType> positions;
    std::vector<casdec::alp::ExceptionType> exceptions;
  };

  static Compressed compressValues(std::vector<float> values) {
    auto input = preprocess(values);
    std::vector<OutputLayout::DType> fixed(kNumValues);
    std::vector<casdec::alp::BreakPointType> breakPoints;
    std::vector<casdec::alp::Scale> scales;
    std::vector<casdec::alp::Span> spans;
    std::vector<casdec::alp::PositionType> positions;
    std::vector<casdec::alp::ExceptionType> exceptions;

    casdec::alp::fallback::compressBatched<OutputLayout>(
        input.data(), fixed.data(), breakPoints, scales, spans, positions,
        exceptions, kNumBatches, nullptr);

    return {
        .inputOrig = std::move(values),
        .input = std::move(input),
        .fixed = std::move(fixed),
        .breakPoints = std::move(breakPoints),
        .scales = std::move(scales),
        .spans = std::move(spans),
        .positions = std::move(positions),
        .exceptions = std::move(exceptions),
    };
  }

  void SetUp() override {
    auto compressed = compressValues(databaseDecimalValuesWithOutliers());
    inputOrig = std::move(compressed.inputOrig);
    input = std::move(compressed.input);
    breakPoints.copyFromHost(compressed.breakPoints.data());
    scales.copyFromHost(compressed.scales.data());
    spans = casdec::Buffer<casdec::alp::Span>(compressed.spans);
    positions = casdec::Buffer<casdec::alp::PositionType>(compressed.positions);
    exceptions =
        casdec::Buffer<casdec::alp::ExceptionType>(compressed.exceptions);
    fixedAndOutput.copyFromHost(compressed.fixed.data());
  }

  bool hasExceptionAt(unsigned logicalIndex) {
    const auto batchId = logicalIndex / OutputLayout::kBatchSize;
    const auto offset = logicalIndex % OutputLayout::kBatchSize;
    const auto [lane, position] =
        OutputLayout::laneAndIteratorFromLogical(offset);
    const auto begin = batchId == 0 ? 0u : breakPoints.readHost()[batchId - 1];
    const auto span =
        spans.readHost()[batchId * OutputLayout::kNumLanes + lane];
    auto lanePositions =
        positions.readHostSpan().subspan(begin + span.offset, span.count);
    return std::ranges::find(lanePositions,
                             static_cast<casdec::alp::PositionType>(
                                 position)) != lanePositions.end();
  }

  bool hasExceptionBits(std::uint32_t bits) {
    return std::ranges::any_of(exceptions.readHostSpan(), [&](float value) {
      return std::bit_cast<std::uint32_t>(value) == bits;
    });
  }

  static void expectDatabaseDecimalScale(casdec::alp::Scale scale) {
    ASSERT_LT(scale.factorIndex, casdec::alp::kFactorCount);
    ASSERT_LT(scale.fractionIndex, casdec::alp::kFractionCount);
    ASSERT_EQ(scale.factorIndex + kDatabaseDecimalDigits, scale.fractionIndex);
  }
};

} // namespace

TEST_F(TestALP, compress) {
  ASSERT_EQ(positions.size(), exceptions.size());
  ASSERT_EQ(breakPoints.readHost()[kNumBatches - 1], exceptions.size());
  ASSERT_EQ(exceptions.size(), 2u);
  ASSERT_EQ(spans.size(), casdec::alp::numSpans<OutputLayout>(kNumBatches));

  for (unsigned batchId = 0; batchId < kNumBatches; ++batchId) {
    const auto begin = batchId == 0 ? 0u : breakPoints.readHost()[batchId - 1];
    const auto end = breakPoints.readHost()[batchId];
    ASSERT_LE(begin, end);
    ASSERT_LE(end, exceptions.size());

    unsigned numEntriesFromSpans = 0;
    for (unsigned lane = 0; lane < OutputLayout::kNumLanes; ++lane) {
      const auto span =
          spans.readHost()[batchId * OutputLayout::kNumLanes + lane];
      ASSERT_LE(span.offset + span.count, end - begin);
      numEntriesFromSpans += span.count;

      casdec::alp::PositionType previous = 0;
      unsigned i = 0;
      for (const auto position :
           positions.readHostSpan().subspan(begin + span.offset, span.count)) {
        ASSERT_LT(position, OutputLayout::kNumIterations);
        if (i != 0) {
          ASSERT_LT(previous, position);
        }
        previous = position;
        ++i;
      }
    }
    ASSERT_EQ(numEntriesFromSpans, end - begin);

    expectDatabaseDecimalScale(scales.readHost()[batchId]);
  }

  ASSERT_TRUE(hasExceptionAt(17));
  ASSERT_TRUE(hasExceptionAt(513));

  ASSERT_TRUE(hasExceptionBits(std::bit_cast<std::uint32_t>(inputOrig[17])));
  ASSERT_TRUE(hasExceptionBits(std::bit_cast<std::uint32_t>(inputOrig[513])));
}

TEST_F(TestALP, compress_without_exceptions) {
  auto compressed = compressValues(databaseDecimalValues());
  ASSERT_EQ(compressed.spans.size(),
            casdec::alp::numSpans<OutputLayout>(kNumBatches));
  ASSERT_TRUE(compressed.positions.empty());
  ASSERT_TRUE(compressed.exceptions.empty());
  for (const auto breakPoint : compressed.breakPoints) {
    ASSERT_EQ(breakPoint, 0u);
  }
  for (const auto span : compressed.spans) {
    ASSERT_EQ(span.offset, 0u);
    ASSERT_EQ(span.count, 0u);
  }
}

TEST_F(TestALP, compress_selects_fixed_decimal_scales) {
  for (const auto scale : scales.readHostSpan()) {
    expectDatabaseDecimalScale(scale);
  }

  auto compressed = compressValues(databaseDecimalValues());
  for (const auto scale : compressed.scales) {
    expectDatabaseDecimalScale(scale);
  }
}

TEST_F(TestALP, does_not_count_alp_rd_fallback_for_encodable_decimals) {
  casdec::statistics::numAlpRdFallbackNeeded = 0;

  auto compressed = compressValues(databaseDecimalValues());

  ASSERT_EQ(casdec::statistics::numAlpRdFallbackNeeded.load(), 0);
  ASSERT_EQ(compressed.breakPoints.size(), kNumBatches);
}

TEST_F(TestALP, all_exceptions_round_trip) {
  casdec::statistics::numAlpRdFallbackNeeded = 0;

  std::vector<float> values(kNumValues,
                            std::numeric_limits<float>::quiet_NaN());
  auto compressed = compressValues(values);
  ASSERT_EQ(casdec::statistics::numAlpRdFallbackNeeded.load(), 1);
  ASSERT_EQ(compressed.positions.size(), kNumValues);
  ASSERT_EQ(compressed.exceptions.size(), kNumValues);
  for (const auto span : compressed.spans) {
    ASSERT_EQ(span.count, OutputLayout::kNumIterations);
  }

  casdec::Buffer<casdec::alp::BreakPointType> breakPoints(
      compressed.breakPoints);
  casdec::Buffer<casdec::alp::Scale> scales(compressed.scales);
  casdec::Buffer<casdec::alp::Span> spans(compressed.spans);
  casdec::Buffer<casdec::alp::PositionType> positions(compressed.positions);
  casdec::Buffer<casdec::alp::ExceptionType> exceptions(compressed.exceptions);
  casdec::Buffer<OutputLayout::DType> fixedAndOutput(compressed.fixed);

  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      breakPoints.readDevice(), scales.readDevice(), spans.readDevice(),
      positions.readDevice(), exceptions.readDevice(),
      fixedAndOutput.readWriteDevice());
  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  ASSERT_TRUE(
      std::ranges::equal(compressed.input, fixedAndOutput.readHostSpan()));
}

TEST_F(TestALP, span_offsets_are_vector_local) {
  std::vector<float> values(kNumValues,
                            std::numeric_limits<float>::quiet_NaN());
  auto compressed = compressValues(values);
  ASSERT_GT(compressed.exceptions.size(), casdec::alp::Span::kMaxOffset + 1u);

  for (unsigned batchId = 0; batchId < kNumBatches; ++batchId) {
    const auto begin = batchId == 0 ? 0u : compressed.breakPoints[batchId - 1];
    ASSERT_EQ(compressed.breakPoints[batchId],
              begin + OutputLayout::kBatchSize);

    for (unsigned lane = 0; lane < OutputLayout::kNumLanes; ++lane) {
      const auto span =
          compressed.spans[batchId * OutputLayout::kNumLanes + lane];
      ASSERT_EQ(span.offset, lane * OutputLayout::kNumIterations);
      ASSERT_EQ(span.count, OutputLayout::kNumIterations);

      auto lanePositions =
          std::span<const casdec::alp::PositionType>(compressed.positions)
              .subspan(begin + span.offset, span.count);
      for (unsigned i = 0; i < OutputLayout::kNumIterations; ++i) {
        ASSERT_EQ(lanePositions[i], i);
      }
    }
  }
}

TEST_F(TestALP, special_values_round_trip_as_exceptions) {
  auto compressed = compressValues(specialValues());
  ASSERT_EQ(compressed.positions.size(), compressed.exceptions.size());
  ASSERT_GE(compressed.exceptions.size(), 4u);

  auto hasExceptionAt = [&](unsigned logicalIndex) {
    const auto batchId = logicalIndex / OutputLayout::kBatchSize;
    const auto offset = logicalIndex % OutputLayout::kBatchSize;
    const auto [lane, position] =
        OutputLayout::laneAndIteratorFromLogical(offset);
    const auto begin = batchId == 0 ? 0u : compressed.breakPoints[batchId - 1];
    const auto span =
        compressed.spans[batchId * OutputLayout::kNumLanes + lane];
    auto lanePositions =
        std::span<const casdec::alp::PositionType>(compressed.positions)
            .subspan(begin + span.offset, span.count);
    return std::ranges::find(lanePositions,
                             static_cast<casdec::alp::PositionType>(
                                 position)) != lanePositions.end();
  };
  auto hasExceptionBits = [&](std::uint32_t bits) {
    return std::ranges::any_of(compressed.exceptions, [&](float value) {
      return std::bit_cast<std::uint32_t>(value) == bits;
    });
  };

  ASSERT_TRUE(hasExceptionAt(37));
  ASSERT_TRUE(hasExceptionAt(1029));
  ASSERT_TRUE(hasExceptionAt(1500));
  ASSERT_TRUE(hasExceptionAt(4099));

  ASSERT_TRUE(hasExceptionBits(kNegativeZeroBits));
  ASSERT_TRUE(hasExceptionBits(
      std::bit_cast<std::uint32_t>(compressed.inputOrig[1029])));
  ASSERT_TRUE(hasExceptionBits(
      std::bit_cast<std::uint32_t>(compressed.inputOrig[1500])));
  ASSERT_TRUE(hasExceptionBits(
      std::bit_cast<std::uint32_t>(compressed.inputOrig[4099])));

  casdec::Buffer<casdec::alp::BreakPointType> breakPoints(
      compressed.breakPoints);
  casdec::Buffer<casdec::alp::Scale> scales(compressed.scales);
  casdec::Buffer<casdec::alp::Span> spans(compressed.spans);
  casdec::Buffer<casdec::alp::PositionType> positions(compressed.positions);
  casdec::Buffer<casdec::alp::ExceptionType> exceptions(compressed.exceptions);
  casdec::Buffer<OutputLayout::DType> fixedAndOutput(compressed.fixed);

  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      breakPoints.readDevice(), scales.readDevice(), spans.readDevice(),
      positions.readDevice(), exceptions.readDevice(),
      fixedAndOutput.readWriteDevice());
  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  ASSERT_TRUE(
      std::ranges::equal(compressed.input, fixedAndOutput.readHostSpan()));
}

TEST_F(TestALP, decompress) {
  constexpr unsigned kNumThreads = OutputLayout::kNumLanes;
  decompressKernel<OutputLayout><<<kNumThreadBlocks, kNumThreads>>>(
      breakPoints.readDevice(), scales.readDevice(), spans.readDevice(),
      positions.readDevice(), exceptions.readDevice(),
      fixedAndOutput.readWriteDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < kNumValues; ++i) {
    ASSERT_EQ(input[i], fixedAndOutput.readHost()[i]);
  }
}

TEST_F(TestALP, alp_node) {
  auto encoder = casdec::chunk::Encoder(kElementSize, kNumBatches);
  auto *alp = encoder.createNode<casdec::metadata::ALP>(
      kNumBatches, encoder.root(),
      std::span<const casdec::alp::Scale>(scales.readHost(), scales.size()),
      std::span<const casdec::alp::BreakPointType>(breakPoints.readHost(),
                                                   breakPoints.size()),
      std::span<const casdec::alp::Span>(spans.readHost(), spans.size()),
      std::span<const casdec::alp::PositionType>(positions.readHost(),
                                                 positions.size()),
      std::span<const casdec::alp::ExceptionType>(exceptions.readHost(),
                                                  exceptions.size()));

  encoder.createNode<casdec::metadata::Uncompressed>(
      kNumBatches, alp->getNormalLink(),
      reinterpret_cast<const std::byte *>(fixedAndOutput.readHost()));

  auto compressedSize = encoder.size();
  casdec::Buffer<std::byte> compressed(compressedSize);
  encoder.encodeWithPlan(compressed.writeHost());

  casdec::decompressChunkFloat(
      casdec::chunk::Metadata::fromRaw(compressed.readHost()),
      compressed.readDevice(),
      reinterpret_cast<std::byte *>(fixedAndOutput.writeDevice()));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  for (unsigned i = 0; i < kNumValues; ++i) {
    ASSERT_EQ(input[i], fixedAndOutput.readHost()[i]);
  }
}

TEST_F(TestALP, end_to_end) {
  casdec::BasicCompressionOptions basicOptions;
  basicOptions.numRows = inputOrig.size();
  basicOptions.elementSize = sizeof(float);
  basicOptions.logicalType = casdec::LogicalType::Float32;

  auto compressed = casdec::fallback::compress(
      reinterpret_cast<const std::byte *>(input.data()), basicOptions);
  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan =
      casdec::getColumnLaunchPlanFloat(plan, /*numRepetitions=*/1);
  casdec::column::Printer(compressed, stderr).print();
  casdec::Buffer<std::byte> compressedBuffer(compressed);
  casdec::Buffer<std::byte> output(plan.column.paddedUncompressedSize());

  casdec::decompressFloat(plan, launchPlan, compressedBuffer.readDevice(),
                          compressedBuffer.size(), output.writeDevice(),
                          output.size());
  casdec::postprocessColumn(output.readWriteDevice(), inputOrig.size(),
                            sizeof(float));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  ASSERT_EQ(std::memcmp(inputOrig.data(), output.readHost(),
                        inputOrig.size() * sizeof(float)),
            0);
}
