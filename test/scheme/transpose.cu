#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/scheme/transpose/layout.hpp"
#include "casdec/util/cuda.hpp"

#include <gtest/gtest.h>

template <typename Layout>
__global__ void
decompressKernel(const typename Layout::DType *__restrict__ inputPtr,
                 typename Layout::DType *__restrict__ outputPtr) {
  casdec::transpose::decompress<Layout>(inputPtr, outputPtr);
}

TEST(test_transpose, transpose) {
  using Layout = casdec::TransposedLayout<>;

  auto input = casdec::Buffer<Layout::DType, Layout::kBatchSize>();
  for (unsigned i = 0; i < Layout::kBatchSize; i++) {
    input.writeHost()[i] = i;
  }

  auto output = casdec::Buffer<Layout::DType, Layout::kBatchSize>();

  constexpr unsigned kNumThreads = Layout::kNumLanes;
  decompressKernel<Layout>
      <<<1, kNumThreads>>>(input.readWriteDevice(), output.writeDevice());

  CASDEC_CHECK_CUDA(cudaDeviceSynchronize());

  auto outputSwizzled =
      casdec::transpose::SwizzledLayout<Layout>(output.readHost(), 0);

  for (unsigned i = 0; i < Layout::kBatchSize; i++) {
    ASSERT_EQ(outputSwizzled(i), Layout::logicalToPhysical(i));
  }
}
