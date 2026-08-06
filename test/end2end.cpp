#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "casdec/casdec.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

TEST(test_end_to_end, round_trip) {
  std::vector<unsigned> uncompressed(65536 * 5 / 2);
  std::iota(uncompressed.begin(), uncompressed.end(), 0);

  std::vector<unsigned> uncompressedProcessed(
      casdec::fallback::preprocessColumnRows(uncompressed.size()));
  casdec::fallback::preprocessColumn(uncompressed,
                                     uncompressedProcessed.data());

  auto compressed =
      casdec::fallback::compress(uncompressedProcessed, uncompressed.size());
  auto plan = casdec::plan::getColumnPlan(compressed.data());

  casdec::column::Printer(compressed, stderr).print();
  plan.dump(stderr);
  auto launchPlan = casdec::getColumnLaunchPlan(plan, /*numRepetitions=*/1);
  launchPlan.dump(stderr);

  casdec::Buffer<std::byte> compressedBuffer(std::move(compressed));

  auto decompressedBuffer = casdec::Buffer<unsigned>(
      plan.column.paddedUncompressedSize() / sizeof(unsigned));
  casdec::decompress(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      reinterpret_cast<std::byte *>(decompressedBuffer.writeDevice()),
      decompressedBuffer.sizeBytes());
  casdec::postprocessColumn(decompressedBuffer.readWriteDeviceSpan());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  auto decompressed =
      decompressedBuffer.readHostSpan().subspan(0, uncompressed.size());

  ASSERT_TRUE(std::ranges::equal(uncompressed, decompressed));
}

TEST(test_end_to_end, f32_round_trip) {
  std::vector<float> uncompressed(65536 + 37);
  for (unsigned i = 0; i < uncompressed.size(); ++i) {
    uncompressed[i] =
        static_cast<float>(static_cast<int>(i % 1021) - 510) * 0.25f;
  }
  uncompressed[17] = std::bit_cast<float>(0x80000000u);
  uncompressed[4099] = std::numeric_limits<float>::quiet_NaN();
  uncompressed[8193] = std::numeric_limits<float>::infinity();

  auto paddedRows = casdec::fallback::preprocessColumnRows(uncompressed.size());
  std::vector<std::byte> uncompressedProcessed(paddedRows * sizeof(float));
  casdec::fallback::preprocessColumn(
      reinterpret_cast<const std::byte *>(uncompressed.data()),
      uncompressed.size(), uncompressedProcessed.data(), sizeof(float));

  casdec::BasicCompressionOptions basicOptions;
  basicOptions.numRows = uncompressed.size();
  basicOptions.elementSize = sizeof(float);
  basicOptions.logicalType = casdec::LogicalType::Float32;
  auto compressed =
      casdec::fallback::compress(uncompressedProcessed.data(), basicOptions);
  auto plan = casdec::plan::getColumnPlan(compressed.data());

  casdec::column::Printer(compressed, stderr).print();
  plan.dump(stderr);
  auto launchPlan =
      casdec::getColumnLaunchPlanFloat(plan, /*numRepetitions=*/1);
  launchPlan.dump(stderr);

  casdec::Buffer<std::byte> compressedBuffer(std::move(compressed));
  auto decompressedBuffer =
      casdec::Buffer<std::byte>(plan.column.paddedUncompressedSize());
  casdec::decompressFloat(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      decompressedBuffer.writeDevice(), decompressedBuffer.size());
  casdec::postprocessColumn(decompressedBuffer.readWriteDevice(), paddedRows,
                            sizeof(float));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  auto decompressed = decompressedBuffer.readHost();
  ASSERT_EQ(std::memcmp(uncompressed.data(), decompressed,
                        uncompressed.size() * sizeof(float)),
            0);
}

TEST(test_end_to_end, f32_uses_float_fusion) {
  std::vector<float> uncompressed(4096);
  for (unsigned i = 0; i < uncompressed.size(); ++i) {
    uncompressed[i] = static_cast<float>(static_cast<int>(i) - 2048) * 0.5f;
  }
  uncompressed[17] = std::numeric_limits<float>::infinity();

  auto paddedRows = casdec::fallback::preprocessColumnRows(uncompressed.size());
  std::vector<std::byte> uncompressedProcessed(paddedRows * sizeof(float));
  casdec::fallback::preprocessColumn(
      reinterpret_cast<const std::byte *>(uncompressed.data()),
      uncompressed.size(), uncompressedProcessed.data(), sizeof(float));

  casdec::BasicCompressionOptions basicOptions;
  basicOptions.numRows = uncompressed.size();
  basicOptions.elementSize = sizeof(float);
  basicOptions.logicalType = casdec::LogicalType::Float32;
  auto options = casdec::CascadingCompressionOptions::custom(
      {casdec::SchemeTag::ALP, casdec::SchemeTag::Uncompressed});
  auto compressed = casdec::fallback::compress(uncompressedProcessed.data(),
                                               basicOptions, options);

  auto plan = casdec::plan::getColumnPlan(compressed.data());
  auto launchPlan =
      casdec::getColumnLaunchPlanFloat(plan, /*numRepetitions=*/1);
  casdec::Buffer<std::byte> compressedBuffer(std::move(compressed));
  auto decompressedBuffer =
      casdec::Buffer<std::byte>(plan.column.paddedUncompressedSize());
  casdec::decompressFloat(
      plan, launchPlan, compressedBuffer.readDevice(), compressedBuffer.size(),
      decompressedBuffer.writeDevice(), decompressedBuffer.size());
  casdec::postprocessColumn(decompressedBuffer.readWriteDevice(), paddedRows,
                            sizeof(float));

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  auto decompressed = decompressedBuffer.readHost();
  ASSERT_EQ(std::memcmp(uncompressed.data(), decompressed,
                        uncompressed.size() * sizeof(float)),
            0);
}
