#include "casdec/casdec.hpp"
#include "casdec/scheme/transpose/decompress.cuh"
#include "casdec/scheme/transpose/layout.hpp"

namespace casdec {

template <typename Layout>
__global__ void __launch_bounds__(plan::kLaunchBoundsBlockDim)
    postprocessColumnKernel(typename Layout::DType *data) {
  const size_t batchId = blockIdx.x;
  typename Layout::DType *ptr = data + batchId * Layout::kBatchSize;

  // First decompress into swizzled layout in shared memory.
  __shared__ typename Layout::DType scratchpad[Layout::kBatchSize];
  casdec::transpose::decompress<Layout>(ptr, scratchpad);

  // Then read from swizzled layout and write back to original layout.
  auto swizzledLayout =
      casdec::transpose::SwizzledLayout<Layout>(scratchpad, 0);
  for (unsigned i = threadIdx.x; i < Layout::kBatchSize; i += blockDim.x) {
    ptr[i] = swizzledLayout(i);
  }
}

void postprocessColumn(std::byte *data, size_t numPaddedRows,
                       unsigned elementSize, cudaStream_t stream) {
  // For now, only support 4-byte element.
  assert(elementSize == 4);
  using Layout = TransposedLayout<32>;

  assert(numPaddedRows % Layout::kBatchSize == 0);
  size_t numBatches = numPaddedRows / Layout::kBatchSize;
  postprocessColumnKernel<Layout>
      <<<numBatches, plan::kLaunchBoundsBlockDim, 0, stream>>>(
          reinterpret_cast<typename Layout::DType *>(data));
}

} // namespace casdec
