#pragma once

#include <cuda/std/concepts>

namespace casdec {

template <typename Scheme>
concept BasicScheme = requires {
  typename Scheme::OutputLayout;
  typename Scheme::OutputLayout::DType;
};

// Schemes with no input scheme and produce output.
template <typename Scheme>
concept InputScheme =
    BasicScheme<Scheme> && cuda::std::invocable<Scheme, unsigned>;

template <typename Layout>
struct InputBufferScheme {
  using OutputLayout = Layout;

  Layout input;
  __device__ __forceinline__
  InputBufferScheme(const typename Layout::DType *inputPtr)
      : input(inputPtr) {}

  __device__ __forceinline__ typename Layout::DType operator()(unsigned i) {
    return input(threadIdx.x, i);
  }
};

// Schemes with input scheme and produce output.
template <typename Scheme>
concept IntermediateScheme =
    BasicScheme<Scheme> &&
    cuda::std::invocable<Scheme, unsigned,
                         typename Scheme::OutputLayout::DType>;

// SchemeParams that have constant strides, so that we can get params for
// subsequent batches.
template <typename SchemeParams>
concept UniformSchemeParams = requires(SchemeParams &params, unsigned batchId) {
  { params.data() } -> cuda::std::convertible_to<const std::byte *>;
  { params.setData(std::declval<const std::byte *>()) };
  { params.stride() } -> cuda::std::convertible_to<unsigned>;
};

template <typename Scheme>
concept UniformScheme = (InputScheme<Scheme> || IntermediateScheme<Scheme>) &&
                        UniformSchemeParams<typename Scheme::ParamsType>;

} // namespace casdec
