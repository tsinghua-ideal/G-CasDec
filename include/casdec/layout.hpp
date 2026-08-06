#pragma once

#include <cuda/annotated_ptr>

#include "casdec/util/bit.hpp"

namespace casdec {

// FastLanes requires *transposed* layouts, for parallel decompression of
// compression schemes that have dependencies such as DELTA and RLE.
template <
    // Batch size. Usually 1024.
    unsigned N = Defaults::kBatchSize,
    // SIMD width. Usually 1024.
    unsigned V = Defaults::kSIMDWidth,
    // Minimum data type width. Usually 8.
    unsigned Tmin = Defaults::kMinDTypeWidth,
    // Maximum data type width. Usually 64.
    unsigned Tmax = Defaults::kMaxDTypeWidth>
struct TransposedLayoutTraits {
  static constexpr unsigned kBatchSize = N;
  static_assert(N > 0 && bit::isPowerOfTwo(N));

  static constexpr unsigned kSIMDWidth = V;
  static_assert(V > 0 && bit::isPowerOfTwo(V));

  static constexpr unsigned kMinDTypeWidth = Tmin;
  static constexpr unsigned kMaxDTypeWidth = Tmax;
  static_assert(Tmin > 0 && Tmax > 0 && bit::isPowerOfTwo(Tmin) &&
                bit::isPowerOfTwo(Tmax) && Tmin <= Tmax);

  // Consider the tile in the unified transposed layout.
  // There are (Tmax / Tmin) tiles in total.
  static constexpr unsigned kNumTiles = Tmax / Tmin;
  static constexpr unsigned kLogicalTileContiguousSize = N * Tmin / V;
  static constexpr unsigned kLogicalTileStridedSize = V / Tmax;
  static_assert(kLogicalTileContiguousSize > 0 && kLogicalTileStridedSize > 0,
                "Invalid logical tile size");

  template <unsigned Contiguous, unsigned Unified, unsigned Strided>
  static CASDEC_INLINE constexpr unsigned transposeUnified(unsigned linear) {
    auto [contiguous, unified, strided] =
        delinearize<Contiguous, Unified, Strided>(linear);
    unified = BitReverser<bit::log2(Unified)>::reverse(unified);
    return linearize<Strided, Unified, Contiguous>(
        {strided, unified, contiguous});
  }

  static CASDEC_INLINE constexpr unsigned
  logicalToPhysicalUnified(unsigned logical) {
    return transposeUnified<kLogicalTileContiguousSize, kNumTiles,
                            kLogicalTileStridedSize>(logical);
  }

  static CASDEC_INLINE constexpr unsigned
  physicalToLogicalUnified(unsigned physical) {
    return transposeUnified<kLogicalTileStridedSize, kNumTiles,
                            kLogicalTileContiguousSize>(physical);
  }
};

namespace detail {

template <typename Traits>
struct TransposedLayoutBase : Traits {
  using BaseTraits = Traits;

  static constexpr unsigned dTypeWidth(unsigned t) { return t; }
  static constexpr unsigned dTypeSize(unsigned t) { return t / 8u; }

  static constexpr unsigned size(unsigned t) {
    return Traits::kBatchSize * dTypeSize(t);
  }

  static constexpr unsigned numLanes(unsigned t) {
    return Traits::kSIMDWidth / t;
  }

  static constexpr unsigned numIterations(unsigned t) {
    return Traits::kBatchSize / numLanes(t);
  }
};

} // namespace detail

template <
    // Data type width.
    unsigned T = GPUTraits::kWordWidth,
    typename Traits = TransposedLayoutTraits<>>
struct TransposedLayout : detail::TransposedLayoutBase<Traits> {
  using Base = detail::TransposedLayoutBase<Traits>;

  static constexpr unsigned kDTypeWidth = Base::dTypeWidth(T);
  static_assert(T >= Traits::kMinDTypeWidth && T <= Traits::kMaxDTypeWidth &&
                bit::isPowerOfTwo(T));
  static constexpr unsigned kDTypeSize = Base::dTypeSize(T);

  static constexpr unsigned kSize = Base::size(T);

  static constexpr unsigned kNumLanes = Base::numLanes(T);
  static_assert(kNumLanes > 0);

  // Number of elements in the batch to be processed per lane (thread in GPU).
  static constexpr unsigned kNumIterations = Base::numIterations(T);
  static_assert(kNumIterations > 0);

  using DType = UInt<T>;

  static constexpr unsigned kNumLargeTiles =
      kDTypeWidth / Traits::kMinDTypeWidth;
  static_assert(kNumIterations ==
                kNumLargeTiles * Traits::kLogicalTileContiguousSize);

  static CASDEC_INLINE constexpr unsigned physicalIndexUnified(unsigned lane,
                                                               unsigned i) {
    // Guarantee that lane is in the range [0, kNumLanes).
    lane %= kNumLanes;
    // Guarantee that i is in the range [0, kNumIterations).
    i %= kNumIterations;

    unsigned inTileOffset = i % Traits::kLogicalTileContiguousSize;
    unsigned largeTileIndex = i / Traits::kLogicalTileContiguousSize;
    largeTileIndex =
        BitReverser<bit::log2(kNumLargeTiles)>::reverse(largeTileIndex);

    return lane + kNumLanes * (largeTileIndex + kNumLargeTiles * inTileOffset);
  }

  static CASDEC_INLINE constexpr unsigned physicalIndex(unsigned lane,
                                                        unsigned i) {
    // Guarantee that lane is in the range [0, kNumLanes).
    lane %= kNumLanes;
    // Guarantee that i is in the range [0, kNumIterations).
    i %= kNumIterations;

    return lane + kNumLanes * i;
  }

  static constexpr unsigned kNumSubTiles = Traits::kMaxDTypeWidth / kDTypeWidth;
  static_assert(kNumLanes == kNumSubTiles * Traits::kLogicalTileStridedSize);

  static CASDEC_INLINE constexpr std::pair<unsigned, unsigned>
  logicalIndexUnifiedLoHi(unsigned lane, unsigned i) {
    // Guarantee that lane is in the range [0, kNumLanes).
    lane %= kNumLanes;
    // Guarantee that i is in the range [0, kNumIterations).
    i %= kNumIterations;

    unsigned inTileOffset = lane % Traits::kLogicalTileStridedSize;
    unsigned largeTileOffset = lane / Traits::kLogicalTileStridedSize;
    largeTileOffset =
        BitReverser<bit::log2(kNumSubTiles)>::reverse(largeTileOffset);

    return {i, largeTileOffset + kNumSubTiles * inTileOffset};
  }

  static CASDEC_INLINE constexpr std::pair<unsigned, unsigned>
  logicalIndexLoHi(unsigned lane, unsigned i) {
    // Guarantee that lane is in the range [0, kNumLanes).
    lane %= kNumLanes;
    // Guarantee that i is in the range [0, kNumIterations).
    i %= kNumIterations;

    return {i, lane};
  }

  static CASDEC_INLINE constexpr unsigned logicalIndexUnified(unsigned lane,
                                                              unsigned i) {
    auto [lo, hi] = logicalIndexUnifiedLoHi(lane, i);
    return lo + kNumIterations * hi;
  }

  static CASDEC_INLINE constexpr unsigned logicalIndex(unsigned lane,
                                                       unsigned i) {
    auto [lo, hi] = logicalIndexLoHi(lane, i);
    return lo + kNumIterations * hi;
  }

  static CASDEC_INLINE constexpr std::pair<unsigned, unsigned>
  laneAndIteratorFromLogicalUnified(unsigned logical) {
    unsigned i = logical % kNumIterations;
    unsigned pseudoLane = logical / kNumIterations;
    unsigned inTileOffset = pseudoLane / kNumSubTiles;
    unsigned largeTileOffset = pseudoLane % kNumSubTiles;
    largeTileOffset =
        BitReverser<bit::log2(kNumSubTiles)>::reverse(largeTileOffset);
    unsigned lane =
        inTileOffset + Traits::kLogicalTileStridedSize * largeTileOffset;
    return {lane, i};
  }

  static CASDEC_INLINE constexpr std::pair<unsigned, unsigned>
  laneAndIteratorFromLogical(unsigned logical) {
    unsigned i = logical % kNumIterations;
    unsigned lane = logical / kNumIterations;
    return {lane, i};
  }

  template <unsigned Contiguous, unsigned Strided>
  static CASDEC_INLINE constexpr unsigned transpose(unsigned linear) {
    auto [contiguous, strided] = delinearize<Contiguous, Strided>(linear);
    return linearize<Strided, Contiguous>({strided, contiguous});
  }

  static CASDEC_INLINE constexpr unsigned logicalToPhysical(unsigned logical) {
    return transpose<kNumIterations, kNumLanes>(logical);
  }

  static CASDEC_INLINE constexpr unsigned physicalToLogical(unsigned physical) {
    return transpose<kNumLanes, kNumIterations>(physical);
  }

  DType *CASDEC_RESTRICT data;
  CASDEC_HOST_DEVICE CASDEC_INLINE explicit TransposedLayout(const DType *data)
      : data(const_cast<DType *>(data)) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE operator DType *() const { return data; }
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator()(unsigned lane,
                                                     unsigned i) const {
    return data[physicalIndex(lane, i)];
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator[](unsigned index) const {
    return data[index];
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE TransposedLayout<T, Traits>
  batch(unsigned batchId) const {
    return TransposedLayout<T, Traits>(data + Traits::kBatchSize * batchId);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE TransposedLayout<T, Traits>
  operator+(unsigned batchOffset) const {
    return batch(batchOffset);
  }
};

// For dynamic data type width.
template <typename Traits>
struct TransposedLayout<0, Traits> : detail::TransposedLayoutBase<Traits> {
  using Base = detail::TransposedLayoutBase<Traits>;
};

using DefaultLayout = TransposedLayout<0>;

template <typename L = TransposedLayout<>>
struct BaseVectorLayout {
  using UncompressedLayout = L;

  using DType = typename L::DType;

  static constexpr unsigned kSize = L::kSIMDWidth / 8u;

  cuda::annotated_ptr<DType, cuda::access_property::streaming> data;
  CASDEC_HOST_DEVICE
  CASDEC_INLINE explicit BaseVectorLayout(const DType *data)
      : data(const_cast<DType *>(data)) {}
  CASDEC_HOST_DEVICE CASDEC_INLINE operator DType *() const {
    return data.get();
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE DType &operator()(unsigned lane) const {
    return data[lane];
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE BaseVectorLayout<L>
  batch(unsigned batchId) const {
    return BaseVectorLayout<L>(data.get() + L::kNumLanes * batchId);
  }
  CASDEC_HOST_DEVICE CASDEC_INLINE BaseVectorLayout<L>
  operator+(unsigned batchOffset) const {
    return batch(batchOffset);
  }
};

} // namespace casdec
