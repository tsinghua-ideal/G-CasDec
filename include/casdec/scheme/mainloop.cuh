#pragma once

#include "casdec/fragment.cuh"
#include "casdec/scheme/output.cuh"
#include "casdec/scheme/scheme.cuh"
#include "casdec/util/cuda.cuh"

namespace casdec::mainloop {

template <InputScheme Scheme,
          OutputFunctor<typename Scheme::OutputLayout> Writer>
__device__ __forceinline__ void decompress(Scheme scheme, Writer &writer) {
  // TODO: For thinner data types, one thread can process multiple lanes.
  assert(blockDim.x == Scheme::OutputLayout::kNumLanes);

#pragma unroll
  for (unsigned i = 0; i < Scheme::OutputLayout::kNumIterations; i++) {
    writer(i, scheme(i));
  }
}

template <InputScheme Scheme>
__device__ __forceinline__ Fragment<typename Scheme::OutputLayout>
decompress(Scheme scheme) {
  // TODO: For thinner data types, one thread can process multiple lanes.
  assert(blockDim.x == Scheme::OutputLayout::kNumLanes);

  auto writer = FragmentOutputFunctor<typename Scheme::OutputLayout>();

#pragma unroll
  for (unsigned i = 0; i < Scheme::OutputLayout::kNumIterations; i++) {
    writer(i, scheme(i));
  }

  return writer.fragment;
}

template <IntermediateScheme Scheme,
          OutputFunctor<typename Scheme::OutputLayout> Writer>
__device__ __forceinline__ void
decompress(Scheme scheme, const Fragment<typename Scheme::OutputLayout> &input,
           Writer &writer) {
  // TODO: For thinner data types, one thread can process multiple lanes.
  assert(blockDim.x == Scheme::OutputLayout::kNumLanes);

#pragma unroll
  for (unsigned i = 0; i < Scheme::OutputLayout::kNumIterations; i++) {
    auto output = scheme(i, input[i]);
    writer(i, output);
  }
}

template <typename Layout, OutputFunctor<Layout> Writer>
__device__ __forceinline__ void decompress(const Fragment<Layout> &input,
                                           Writer &writer) {
  // TODO: For thinner data types, one thread can process multiple lanes.
  assert(blockDim.x == Layout::kNumLanes);

#pragma unroll
  for (unsigned i = 0; i < Layout::kNumIterations; i++) {
    writer(i, input[i]);
  }
}

template <InputScheme Scheme>
__device__ __forceinline__ void decompressBatchedFromUniformParams(
    const typename Scheme::Params &params,
    typename Scheme::OutputLayout::DType *__restrict__ outputPtr,
    unsigned numBatches) {
  using Layout = typename Scheme::OutputLayout;
  auto buffer = Layout(outputPtr);
  for (unsigned batchId = blockIdx.x; batchId < numBatches;
       batchId += gridDim.x) {
    auto output = GenericMemoryOutputFunctor<Layout>(buffer.batch(batchId));
    decompress(Scheme(params.batch(batchId)), output);
  }
}

template <IntermediateScheme Scheme>
__device__ __forceinline__ void decompressBatchedFromUniformParams(
    const typename Scheme::Params &params,
    typename Scheme::OutputLayout::DType *__restrict__ inoutPtr,
    unsigned numBatches) {
  using Layout = typename Scheme::OutputLayout;
  auto buffer = Layout(inoutPtr);
  for (unsigned batchId = blockIdx.x; batchId < numBatches;
       batchId += gridDim.x) {
    Fragment<typename Scheme::OutputLayout> input;
    input.load(buffer.batch(batchId));
    auto output = GenericMemoryOutputFunctor<Layout>(buffer.batch(batchId));
    decompress(Scheme(params.batch(batchId)), input, output);
  }
}

template <InputScheme Scheme>
__device__ __forceinline__ void decompressBatchedFromConstantParams(
    const typename Scheme::Params &params,
    typename Scheme::OutputLayout::DType *__restrict__ outputPtr,
    unsigned numBatches) {
  using Layout = typename Scheme::OutputLayout;
  auto buffer = Layout(outputPtr);
  for (unsigned batchId = blockIdx.x; batchId < numBatches;
       batchId += gridDim.x) {
    auto output = GenericMemoryOutputFunctor<Layout>(buffer.batch(batchId));
    decompress(Scheme(params), output);
  }
}

template <IntermediateScheme Scheme>
__device__ __forceinline__ void decompressBatchedFromConstantParams(
    const typename Scheme::Params &params,
    typename Scheme::OutputLayout::DType *__restrict__ inoutPtr,
    unsigned numBatches) {
  using Layout = typename Scheme::OutputLayout;
  auto buffer = Layout(inoutPtr);
  for (unsigned batchId = blockIdx.x; batchId < numBatches;
       batchId += gridDim.x) {
    Fragment<typename Scheme::OutputLayout> input;
    input.load(buffer.batch(batchId));
    auto output = GenericMemoryOutputFunctor<Layout>(buffer.batch(batchId));
    decompress(Scheme(params), input, output);
  }
}

template <unsigned BlockDim, UniformSchemeParams SchemeParams>
__device__ __forceinline__ void
prefetchParams(const SchemeParams &params, unsigned offset, unsigned count) {
  unsigned stride = params.stride();
  prefetchTile<BlockDim>(params.data() + stride * offset, stride * count);
}

} // namespace casdec::mainloop
