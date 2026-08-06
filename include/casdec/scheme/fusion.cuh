#pragma once

#include <cuda/std/functional>
#include <cuda/std/tuple>

#include "casdec/scheme/scheme.cuh"

namespace casdec {

template <InputScheme HeadScheme, IntermediateScheme... TailSchemes>
class Fusion {
  HeadScheme headScheme;
  cuda::std::tuple<TailSchemes...> tailSchemes;

public:
  template <size_t I>
  using TailScheme = cuda::std::tuple_element_t<I, decltype(tailSchemes)>;

  using OutputLayout = typename HeadScheme::OutputLayout;

private:
  template <typename F, size_t I>
  __device__ __forceinline__ void forEachTailHelperEach(F &&f) {
    cuda::std::invoke(std::forward<F>(f), cuda::std::get<I>(tailSchemes));
  }

  template <typename F, size_t... Is>
  __device__ __forceinline__ void
  forEachTailHelper(F &&f, cuda::std::index_sequence<Is...>) {
    (forEachTailHelperEach<F, Is>(std::forward<F>(f)), ...);
  }

  template <typename F>
  __device__ __forceinline__ void forEachTail(F &&f) {
    forEachTailHelper(std::forward<F>(f),
                      cuda::std::make_index_sequence<sizeof...(TailSchemes)>{});
  }

public:
  // Copy initializer.
  using Params = Fusion;

  __device__ __forceinline__ Fusion(const auto &headParams,
                                    const auto &...tailParams)
      : headScheme(headParams), tailSchemes(tailParams...) {
    static_assert(InputScheme<Fusion>, "Fusion must be an input scheme.");
    static_assert(
        std::conjunction_v<
            std::is_same<typename TailSchemes::OutputLayout, OutputLayout>...>,
        "Output layout must be uniform across schemes.");
    static_assert(
        std::is_same_v<cuda::std::invoke_result_t<HeadScheme, unsigned>,
                       typename OutputLayout::DType>,
        "Output type mismatch for the input scheme.");
    forEachTail([]<typename S>(const S &) {
      static_assert(
          std::is_same_v<cuda::std::invoke_result_t<
                             S, unsigned, typename OutputLayout::DType>,
                         typename OutputLayout::DType>,
          "Output type mismatch for intermediate schemes.");
    });
  }

  __device__ __forceinline__ typename OutputLayout::DType
  operator()(unsigned i) {
    auto result = headScheme(i);
    forEachTail([&result, i](auto &scheme) { result = scheme(i, result); });
    return result;
  }
};

} // namespace casdec
