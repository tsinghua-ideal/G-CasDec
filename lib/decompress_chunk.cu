#include "casdec/casdec.hpp"
#include "casdec/runtime/vm.cuh"

#ifndef CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME
#define CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME decompressChunkKernel
#endif

#ifndef CASDEC_DECOMPRESS_CHUNK_FUNCTION_NAME
#define CASDEC_DECOMPRESS_CHUNK_FUNCTION_NAME decompressChunk
#endif

namespace casdec {

__global__ void
CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME(const std::byte *__restrict__ compressed,
                                    std::byte *__restrict__ decompressed) {
  extern __align__(GPUTraits::kSharedMemoryMaxAlignment)
      __shared__ std::byte scratchpadBuffer[];

  using Layout = TransposedLayout<32>;

  unsigned batchId = blockIdx.x;
  auto program =
      runtime::loadProgram<Layout>(compressed, batchId, scratchpadBuffer);

  auto writer =
      GlobalMemoryOutputFunctor<Layout>(decompressed + Layout::kSize * batchId);

  auto vm = runtime::VirtualMachine(program, std::move(writer));

  // Run.
  vm();
  vm->increment();
}

void CASDEC_DECOMPRESS_CHUNK_FUNCTION_NAME(const chunk::Metadata *metadata,
                                           const std::byte *compressed,
                                           std::byte *decompressed,
                                           cudaStream_t stream) {
  CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME<<<metadata->header.rootNumBatches,
                                        plan::kLaunchBoundsBlockDim,
                                        metadata->plan.sharedMemory(), stream>>>(
      compressed, decompressed);
}

} // namespace casdec

#undef CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME
#undef CASDEC_DECOMPRESS_CHUNK_FUNCTION_NAME
