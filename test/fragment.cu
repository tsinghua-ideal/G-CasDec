#include "casdec/fragment.cuh"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

using Layout = casdec::TransposedLayout<>;

__global__ void kernel(const unsigned *inputPtr, unsigned *outputPtr) {
  casdec::Fragment<Layout> fragment;
  fragment.load(inputPtr);
  fragment.transposeAndStore(outputPtr);
}

TEST(test_fragment, transpose) {
  casdec::Buffer<unsigned, Layout::kBatchSize> inputBuffer, outputBuffer;
  auto input = Layout(inputBuffer.writeHost());
  for (unsigned lane = 0; lane < Layout::kNumLanes; ++lane) {
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      input(lane, i) = Layout::logicalIndex(lane, i);
    }
  }
  kernel<<<1, Layout::kNumLanes>>>(inputBuffer.readDevice(),
                                   outputBuffer.writeDevice());
  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());
  for (unsigned i = 0; i < Layout::kBatchSize; ++i) {
    EXPECT_EQ(i, outputBuffer.readHost()[i]);
  }
}
