#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#ifdef __CUDACC__
#define CASDEC_CONSTEXPR_STORAGE __constant__
#define CASDEC_HOST_DEVICE __host__ __device__
#define CASDEC_INLINE __forceinline__
#define CASDEC_NOINLINE __noinline__
#define CASDEC_ASSUME(condition) __builtin_assume(condition)
#define CASDEC_ALIGNAS(size) __align__(size)
#define CASDEC_ASSUME_ALIGNED(ptr, align)                                      \
  static_cast<std::remove_cvref_t<decltype(ptr)>>(                             \
      __builtin_assume_aligned(ptr, align))
#define CASDEC_RESTRICT __restrict__
#else
#define CASDEC_CONSTEXPR_STORAGE
#define CASDEC_HOST_DEVICE
#define CASDEC_INLINE inline
#define CASDEC_NOINLINE
#define CASDEC_ASSUME(condition) (void)0
#define CASDEC_ALIGNAS(size) alignas(size)
#define CASDEC_ASSUME_ALIGNED(ptr, align) ptr
#define CASDEC_RESTRICT
#endif

#ifdef __CUDA_ARCH__
#define CASDEC_SINGLE_THREAD(stmt)                                             \
  do {                                                                         \
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&               \
        threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {            \
      stmt;                                                                    \
    }                                                                          \
  } while (0)
#define CASDEC_UNREACHABLE(...) __trap()
#else
#define CASDEC_SINGLE_THREAD(stmt)                                             \
  do {                                                                         \
    stmt;                                                                      \
  } while (0)
#define CASDEC_UNREACHABLE(...)                                                \
  do {                                                                         \
    throw std::logic_error(__VA_ARGS__);                                       \
  } while (0)
#endif

namespace casdec {

template <typename T, typename... Us>
concept AnyOf = (std::is_same_v<T, Us> || ...);

template <template <typename...> typename TT, typename T, typename... Us>
struct PackSelect;
template <template <typename...> typename TT, size_t... Is, typename... Us>
struct PackSelect<TT, std::index_sequence<Is...>, Us...> {
  using Type = TT<std::tuple_element_t<Is, std::tuple<Us...>>...>;
};

struct DisableCopyMove {
  DisableCopyMove() = default;
  DisableCopyMove(const DisableCopyMove &) = delete;
  DisableCopyMove &operator=(const DisableCopyMove &) = delete;
  DisableCopyMove(DisableCopyMove &&) = delete;
  DisableCopyMove &operator=(DisableCopyMove &&) = delete;
};

template <unsigned... Sizes>
CASDEC_INLINE constexpr std::array<unsigned, sizeof...(Sizes)>
delinearize(unsigned linear) {
  // {
  //   linear % Sizes[0],
  //   linear / Sizes[0] % Sizes[1],
  //   linear / Sizes[0] / Sizes[1] % Sizes[2],
  //   ...
  // }
  unsigned stride = 1u;
  return {((stride *= Sizes, linear / (stride / Sizes) % Sizes))...};
}

template <unsigned... Sizes>
CASDEC_INLINE constexpr unsigned
linearize(std::array<unsigned, sizeof...(Sizes)> indices) {
  constexpr std::array<unsigned, sizeof...(Sizes)> sizes = {Sizes...};
  unsigned stride = 1u;
  unsigned linear = 0u;
  for (unsigned i = 0; i < sizeof...(Sizes); ++i) {
    linear += indices[i] * stride;
    stride *= sizes[i];
  }
  return linear;
}

struct GPUTraits {
  using Word = uint32_t;
  static constexpr unsigned kWarpSize = 32u;
  static constexpr unsigned kWordWidth = 32u;
  static constexpr unsigned kWordSize = kWordWidth / 8u;
  static constexpr unsigned kGlobalMemoryMaxAlignment = 128u;
  static constexpr unsigned kSharedMemoryMaxAlignment = 16u;
};

template <typename T>
CASDEC_INLINE constexpr T alignTo(T value, T alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Specified by FastLanes.
struct Defaults {
  static constexpr unsigned kBatchSize = 1024u;
  static constexpr unsigned kSIMDWidth = 1024u;
  static constexpr unsigned kMinDTypeWidth = 8u;
  static constexpr unsigned kMaxDTypeWidth = 64u;
};

struct CompressionDefaults {
  static inline constexpr unsigned kElementSize = 4;
  static inline constexpr unsigned kNumBatchesPerChunk = 64;
  static inline constexpr unsigned kMaxCascadingDepth = 4;
};

} // namespace casdec
