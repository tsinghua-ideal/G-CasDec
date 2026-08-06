#ifdef __CUDA_ARCH__
#ifndef NDEBUG
#define NDEBUG
#endif
#endif

// This is for compile time optimization.
#define CASDEC_OP_FUSION_LIST_SLIM                                             \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Transpose)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, Frequency, Delta)                          \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE)                                       \
  CASDEC_OP_FUSION_ITEM(BitPacking, Transpose)                                 \
  // End of list

// This is for compile time optimization.
#define CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED                       \
  CASDEC_BITPACK_BIT_WIDTH_CASE(1)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(15)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(16)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(18)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(19)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(20)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(22)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(23)                                            \
  // End of CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/runtime/hash.cuh"
#include "casdec/runtime/tiled.cuh"
#include "casdec/runtime/vm.cuh"
#include "casdec/util/cuda.hpp"

#include "./q31.hpp"

using HashTable = casdec::runtime::HashTable<unsigned, unsigned>;

__global__ void
querySSBQ31Kernel(__grid_constant__ const casdec::column::Column column, //
                  const std::byte *__restrict__ compressedLoOrderdate,   //
                  unsigned smemLoOrderdate,                              //
                  const std::byte *__restrict__ compressedLoCustkey,     //
                  unsigned smemLoCustkey,                                //
                  const std::byte *__restrict__ compressedLoSuppkey,     //
                  unsigned smemLoSuppkey,                                //
                  const unsigned *__restrict__ uncompressedLoRevenue,    //
                  HashTable hashTableD,                                  //
                  HashTable hashTableC,                                  //
                  HashTable hashTableS,                                  //
                  Q31Result *__restrict__ result,                        //
                  unsigned numBatchesPerThreadBlock) {
  extern __align__(casdec::GPUTraits::kSharedMemoryMaxAlignment)
      __shared__ std::byte scratchpadBuffer[];
  std::byte *scratchpadPtr = scratchpadBuffer;

  const unsigned chunkId = blockIdx.y;
  assert(column.elementSize == 4);

  using Layout = casdec::TransposedLayout<32>;

  unsigned batchIdBegin = blockIdx.x * numBatchesPerThreadBlock;
  if (column.isBatchOutOfBounds(chunkId, batchIdBegin)) {
    return;
  }

  auto programLoOrderdate = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoOrderdate),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoOrderdate;

  unsigned batchIdEnd = programLoOrderdate.computeBatchIdEnd(
      batchIdBegin, numBatchesPerThreadBlock);
  auto it = casdec::runtime::BatchIdIterator(batchIdBegin, batchIdEnd);

  auto programLoCustkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoCustkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoCustkey;

  auto programLoSuppkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoSuppkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoSuppkey;

  const unsigned *pLoRevenue = cuda::associate_access_property(
      uncompressedLoRevenue +
          (chunkId * casdec::CompressionDefaults::kNumBatchesPerChunk +
           batchIdBegin) *
              Layout::kBatchSize,
      cuda::access_property::streaming{});

  auto vm =
      casdec::runtime::VirtualMachine(casdec::runtime::LoadedProgram<Layout>(),
                                      casdec::FragmentOutputFunctor<Layout>());

  for (; it;) {
    HashTable::Entry entries[Layout::kNumIterations];
    casdec::Fragment<Layout> fragmentCNation;

    vm.reload(programLoCustkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      auto &loCustkey = vm->fragment[i];
      entries[i] = hashTableC.lookup(loCustkey);
    }

    vm.reload(programLoSuppkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        fragmentCNation[i] = entries[i].value;
        auto &loSuppkey = vm->fragment[i];
        entries[i] = hashTableS.lookup(loSuppkey);
      } else {
        fragmentCNation[i] = 0;
        entries[i] = {};
      }
    }

    vm.reload(programLoOrderdate);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto &loOrderdate = vm->fragment[i];
        vm->fragment[i] = hashTableD.lookup(loOrderdate, kQ31DDatekeyMin).value;
      } else {
        vm->fragment[i] = 0;
      }
    }

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (vm->fragment[i]) {
        entries[i].key = pLoRevenue[Layout::logicalIndex(threadIdx.x, i)];
      } else {
        entries[i].key = 0;
      }
    }

    it.increment(programLoSuppkey, programLoCustkey, programLoOrderdate);

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto &dYear = vm->fragment[i];
        auto &cNation = fragmentCNation[i];
        auto &sNation = entries[i].value;
        auto &loRevenue = entries[i].key;
        unsigned hash =
            ((sNation * kQ31NationCardinality + cNation) * kQ31NumYears) +
            (dYear - kQ31DYearMin);
        result[hash].dYear = dYear;
        result[hash].cNation = cNation;
        result[hash].sNation = sNation;
      }
    }
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto &dYear = vm->fragment[i];
        auto &cNation = fragmentCNation[i];
        auto &sNation = entries[i].value;
        auto &loRevenue = entries[i].key;
        unsigned hash =
            ((sNation * kQ31NationCardinality + cNation) * kQ31NumYears) +
            (dYear - kQ31DYearMin);
        atomicAdd(&result[hash].sumLoRevenue, loRevenue);
      }
    }
    pLoRevenue += Layout::kBatchSize;
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ31HashTableD(const unsigned *__restrict__ dDatekey,
                                      const unsigned *__restrict__ dYear,
                                      HashTable hashTableD, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragmentDatekey[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dDatekey + tileOffset, fragmentDatekey, numTileItems, 0u);

  unsigned fragmentYear[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dYear + tileOffset, fragmentYear, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragmentYear,
      [](unsigned year) { return (year >= 1992u) && (year <= 1997u); });

  hashTableD.tiledInsert2<BlockDim, ItemsPerThread>(
      selected, fragmentDatekey, fragmentYear, kQ31DDatekeyMin);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ31HashTableC(const unsigned *__restrict__ cRegion,
                                      const unsigned *__restrict__ cCustkey,
                                      const unsigned *__restrict__ cNation,
                                      HashTable hashTableC, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragment[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cRegion + tileOffset, fragment, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragment, [](unsigned region) { return region == kQ31TargetRegion; });

  unsigned fragmentCustkey[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cCustkey + tileOffset, fragmentCustkey, numTileItems, 0u);

  unsigned fragmentNation[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cNation + tileOffset, fragmentNation, numTileItems, 0u);

  hashTableC.tiledInsert2<BlockDim, ItemsPerThread>(selected, fragmentCustkey,
                                                    fragmentNation);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ31HashTableS(const unsigned *__restrict__ sRegion,
                                      const unsigned *__restrict__ sSuppkey,
                                      const unsigned *__restrict__ sNation,
                                      HashTable hashTableS, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragment[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sRegion + tileOffset, fragment, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragment, [](unsigned region) { return region == kQ31TargetRegion; });

  unsigned fragmentSuppkey[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sSuppkey + tileOffset, fragmentSuppkey, numTileItems, 0u);

  unsigned fragmentNation[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sNation + tileOffset, fragmentNation, numTileItems, 0u);

  hashTableS.tiledInsert2<BlockDim, ItemsPerThread>(selected, fragmentSuppkey,
                                                    fragmentNation);
}

Q31Workspace prepareSSBQ31(casdec::runtime::Allocator &allocator,
                           size_t numRowsD, size_t numRowsC, size_t numRowsS,
                           cudaStream_t stream) {
  auto hashTableStorageD = casdec::runtime::Storage(
      allocator,
      (kQ31DDatekeyMax - kQ31DDatekeyMin + 1) * sizeof(HashTable::Entry),
      stream);
  auto hashTableStorageC = casdec::runtime::Storage(
      allocator, numRowsC * sizeof(HashTable::Entry), stream);
  auto hashTableStorageS = casdec::runtime::Storage(
      allocator, numRowsS * sizeof(HashTable::Entry), stream);
  return {
      std::move(hashTableStorageD),
      std::move(hashTableStorageC),
      std::move(hashTableStorageS),
  };
}

casdec::plan::LaunchPlan
getQuerySSBQ31LaunchPlan(const casdec::plan::MultiColumnPlan &plan) {
  return plan.getLaunchPlan((const void *)querySSBQ31Kernel,
                            /*numRepetitions=*/1);
}

void querySSBQ31(const casdec::plan::MultiColumnPlan &plan,  //
                 const casdec::plan::LaunchPlan &launchPlan, //
                 const std::byte *compressedLoOrderdate,     //
                 const std::byte *compressedLoCustkey,       //
                 const std::byte *compressedLoSuppkey,       //
                 const unsigned *uncompressedLoRevenue,      //
                 const unsigned *uncompressedDDatekey,       //
                 const unsigned *uncompressedDYear,          //
                 size_t numRowsD,                            //
                 const unsigned *uncompressedCCustkey,       //
                 const unsigned *uncompressedCNation,        //
                 const unsigned *uncompressedCRegion,        //
                 size_t numRowsC,                            //
                 const unsigned *uncompressedSSuppkey,       //
                 const unsigned *uncompressedSNation,        //
                 const unsigned *uncompressedSRegion,        //
                 size_t numRowsS,                            //
                 const Q31Workspace &workspace,              //
                 std::span<Q31Result> result,                //
                 cudaStream_t stream) {
  constexpr auto kBlockDim = casdec::plan::kLaunchBoundsBlockDim;
  constexpr auto kItemsPerThread = 8;
  constexpr auto kTileSize = kBlockDim * kItemsPerThread;

  workspace.hashTableStorageD.zero(stream);
  HashTable hashTableD =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageD.get());
  buildSSBQ31HashTableD<kBlockDim, kItemsPerThread>
      <<<(numRowsD + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedDDatekey, uncompressedDYear, hashTableD, numRowsD);

  workspace.hashTableStorageC.zero(stream);
  HashTable hashTableC =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageC.get());
  buildSSBQ31HashTableC<kBlockDim, kItemsPerThread>
      <<<(numRowsC + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedCRegion, uncompressedCCustkey, uncompressedCNation,
          hashTableC, numRowsC);

  workspace.hashTableStorageS.zero(stream);
  HashTable hashTableS =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageS.get());
  buildSSBQ31HashTableS<kBlockDim, kItemsPerThread>
      <<<(numRowsS + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedSRegion, uncompressedSSuppkey, uncompressedSNation,
          hashTableS, numRowsS);

  CASDEC_CHECK_CUDA(
      cudaMemsetAsync(result.data(), 0, result.size_bytes(), stream));

  auto gridDim = launchPlan.gridDim(plan.column);
  auto blockDim = launchPlan.blockDim();
  querySSBQ31Kernel<<<gridDim, blockDim, plan.totalSharedMemory(), stream>>>(
      plan.column,           //
      compressedLoOrderdate, //
      plan.sharedMemory[0],  //
      compressedLoCustkey,   //
      plan.sharedMemory[1],  //
      compressedLoSuppkey,   //
      plan.sharedMemory[2],  //
      uncompressedLoRevenue, //
      hashTableD,            //
      hashTableC,            //
      hashTableS,            //
      result.data(),         //
      launchPlan.numBatchesPerThreadBlock);
}
