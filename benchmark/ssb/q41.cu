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
  CASDEC_BITPACK_BIT_WIDTH_CASE(17)                                            \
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

#include "./q41.hpp"

using HashTable = casdec::runtime::HashTable<unsigned, unsigned>;
inline constexpr unsigned kYearSpan = kDYearMax - kDYearMin + 1;

__global__ void
querySSBQ41Kernel(__grid_constant__ const casdec::column::Column column, //
                  const std::byte *__restrict__ compressedLoOrderdate,   //
                  unsigned smemLoOrderdate,                              //
                  const std::byte *__restrict__ compressedLoPartkey,     //
                  unsigned smemLoPartkey,                                //
                  const std::byte *__restrict__ compressedLoCustkey,     //
                  unsigned smemLoCustkey,                                //
                  const std::byte *__restrict__ compressedLoSuppkey,     //
                  unsigned smemLoSuppkey,                                //
                  const std::byte *__restrict__ compressedLoSupplycost,  //
                  unsigned smemLoSupplycost,                             //
                  const unsigned *__restrict__ uncompressedLoRevenue,    //
                  HashTable hashTableD, HashTable hashTableP,            //
                  HashTable hashTableS, HashTable hashTableC,            //
                  Q41Result *__restrict__ result,                        //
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

  auto programLoPartkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoPartkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoPartkey;

  auto programLoCustkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoCustkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoCustkey;

  auto programLoSuppkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoSuppkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoSuppkey;

  auto programLoSupplycost = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoSupplycost),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoSupplycost;

  const unsigned *pLoRevenue = cuda::associate_access_property(
      uncompressedLoRevenue +
          (chunkId * casdec::CompressionDefaults::kNumBatchesPerChunk +
           batchIdBegin) *
              Layout::kBatchSize,
      cuda::access_property::streaming{});

  for (; it;) {
    HashTable::Entry entries[Layout::kNumIterations] = {};
    casdec::Fragment<Layout> fragmentCNation;
    casdec::Fragment<Layout> fragmentLoRevenue;

    auto vm = casdec::runtime::VirtualMachine(
        casdec::runtime::LoadedProgram<Layout>(),
        casdec::FragmentOutputFunctor<Layout>());

    vm.reload(programLoCustkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      entries[i] = hashTableC.lookup(vm->fragment[i]);
    }

    vm.reload(programLoSuppkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        fragmentCNation[i] = entries[i].value;
        entries[i].key = hashTableS.lookup(vm->fragment[i]).key;
        entries[i].value = {};
      } else {
        fragmentCNation[i] = 0;
        entries[i] = {};
      }
    }

    vm.reload(programLoPartkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        entries[i].key = hashTableP.lookup(vm->fragment[i]).key;
      }
    }

    vm.reload(programLoOrderdate);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        entries[i] = hashTableD.lookup(vm->fragment[i], kDDatekeyMin);
      } else {
        entries[i] = {};
      }
    }

    vm.reload(programLoSupplycost);
    vm();

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto logicalIndex = Layout::logicalIndex(threadIdx.x, i);
        fragmentLoRevenue[i] = pLoRevenue[logicalIndex];
      } else {
        fragmentLoRevenue[i] = 0;
      }
    }

    it.increment(programLoOrderdate, programLoPartkey, programLoCustkey,
                 programLoSuppkey, programLoSupplycost);

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto cNation = fragmentCNation[i];
        auto dYear = entries[i].value;
        auto loRevenue = fragmentLoRevenue[i];
        auto loSupplyCost = vm->fragment[i];
        auto hash = cNation * kYearSpan + (dYear - kDYearMin);
        result[hash].dYear = dYear;
        result[hash].cNation = cNation;
      }
    }
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (entries[i].key) {
        auto cNation = fragmentCNation[i];
        auto dYear = entries[i].value;
        auto loRevenue = fragmentLoRevenue[i];
        auto loSupplyCost = vm->fragment[i];
        auto hash = cNation * kYearSpan + (dYear - kDYearMin);
        atomicAdd(&result[hash].sumProfit, loRevenue - loSupplyCost);
      }
    }
    pLoRevenue += Layout::kBatchSize;
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ41HashTableD(const unsigned *__restrict__ dDatekey,
                                      const unsigned *__restrict__ dYear,
                                      HashTable hashTableD, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  auto selected =
      casdec::runtime::tiledGuard<BlockDim, ItemsPerThread>(numTileItems);

  unsigned fragmentDDatekey[ItemsPerThread];
  unsigned fragmentDYear[ItemsPerThread];

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dDatekey + tileOffset, fragmentDDatekey, numTileItems, 0u);
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dYear + tileOffset, fragmentDYear, numTileItems, 0u);

  hashTableD.tiledInsert2<BlockDim, ItemsPerThread>(
      selected, fragmentDDatekey, fragmentDYear, kDDatekeyMin);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ41HashTableP(const unsigned *__restrict__ pMfgr,
                                      const unsigned *__restrict__ pPartkey,
                                      HashTable hashTableP, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragmentMfgr[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      pMfgr + tileOffset, fragmentMfgr, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragmentMfgr, [](unsigned mfgr) { return mfgr <= kPMfgrMax; });

  unsigned fragmentPartkey[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      pPartkey + tileOffset, fragmentPartkey, numTileItems, 0u);

  hashTableP.tiledInsert1<BlockDim, ItemsPerThread>(selected, fragmentPartkey);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ41HashTableS(const unsigned *__restrict__ sRegion,
                                      const unsigned *__restrict__ sSuppkey,
                                      HashTable hashTableS, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragmentRegion[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sRegion + tileOffset, fragmentRegion, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragmentRegion,
      [](unsigned region) { return region == kSRegionFilterValue; });

  unsigned fragmentSuppkey[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sSuppkey + tileOffset, fragmentSuppkey, numTileItems, 0u);

  hashTableS.tiledInsert1<BlockDim, ItemsPerThread>(selected, fragmentSuppkey);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ41HashTableC(const unsigned *__restrict__ cRegion,
                                      const unsigned *__restrict__ cCustkey,
                                      const unsigned *__restrict__ cNation,
                                      HashTable hashTableC, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragmentRegion[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cRegion + tileOffset, fragmentRegion, numTileItems, 0u);

  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragmentRegion,
      [](unsigned region) { return region == kCRegionFilterValue; });

  unsigned fragmentCustkey[ItemsPerThread];
  unsigned fragmentNation[ItemsPerThread];
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cCustkey + tileOffset, fragmentCustkey, numTileItems, 0u);
  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      cNation + tileOffset, fragmentNation, numTileItems, 0u);

  hashTableC.tiledInsert2<BlockDim, ItemsPerThread>(selected, fragmentCustkey,
                                                    fragmentNation);
}

Q41Workspace prepareSSBQ41(casdec::runtime::Allocator &allocator,
                           size_t numRowsD, size_t numRowsP, size_t numRowsS,
                           size_t numRowsC, cudaStream_t stream) {
  auto hashTableStorageD = casdec::runtime::Storage(
      allocator, (kDDatekeyMax - kDDatekeyMin + 1) * sizeof(HashTable::Entry),
      stream);
  auto hashTableStorageP = casdec::runtime::Storage(
      allocator, numRowsP * sizeof(HashTable::Entry), stream);
  auto hashTableStorageS = casdec::runtime::Storage(
      allocator, numRowsS * sizeof(HashTable::Entry), stream);
  auto hashTableStorageC = casdec::runtime::Storage(
      allocator, numRowsC * sizeof(HashTable::Entry), stream);
  return {
      std::move(hashTableStorageD),
      std::move(hashTableStorageP),
      std::move(hashTableStorageS),
      std::move(hashTableStorageC),
  };
}

casdec::plan::LaunchPlan
getQuerySSBQ41LaunchPlan(const casdec::plan::MultiColumnPlan &plan) {
  return plan.getLaunchPlan((const void *)querySSBQ41Kernel,
                            /*numRepetitions=*/1);
}

void querySSBQ41(const casdec::plan::MultiColumnPlan &plan,  //
                 const casdec::plan::LaunchPlan &launchPlan, //
                 const std::byte *compressedLoOrderdate,     //
                 const std::byte *compressedLoPartkey,       //
                 const std::byte *compressedLoCustkey,       //
                 const std::byte *compressedLoSuppkey,       //
                 const std::byte *compressedLoSupplycost,    //
                 const unsigned *uncompressedLoRevenue,      //
                 const unsigned *uncompressedDDatekey,       //
                 const unsigned *uncompressedDYear,          //
                 size_t numRowsD,                            //
                 const unsigned *uncompressedPPartkey,       //
                 const unsigned *uncompressedPMfgr,          //
                 size_t numRowsP,                            //
                 const unsigned *uncompressedSSuppkey,       //
                 const unsigned *uncompressedSRegion,        //
                 size_t numRowsS,                            //
                 const unsigned *uncompressedCCustkey,       //
                 const unsigned *uncompressedCRegion,        //
                 const unsigned *uncompressedCNation,        //
                 size_t numRowsC,                            //
                 const Q41Workspace &workspace,              //
                 std::span<Q41Result> result,                //
                 cudaStream_t stream) {
  constexpr auto kBlockDim = casdec::plan::kLaunchBoundsBlockDim;
  constexpr auto kItemsPerThread = 8;
  constexpr auto kTileSize = kBlockDim * kItemsPerThread;

  workspace.hashTableStorageD.zero(stream);
  HashTable hashTableD =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageD.get());
  buildSSBQ41HashTableD<kBlockDim, kItemsPerThread>
      <<<(numRowsD + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedDDatekey, uncompressedDYear, hashTableD, numRowsD);

  workspace.hashTableStorageP.zero(stream);
  HashTable hashTableP =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageP.get());
  buildSSBQ41HashTableP<kBlockDim, kItemsPerThread>
      <<<(numRowsP + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedPMfgr, uncompressedPPartkey, hashTableP, numRowsP);

  workspace.hashTableStorageS.zero(stream);
  HashTable hashTableS =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageS.get());
  buildSSBQ41HashTableS<kBlockDim, kItemsPerThread>
      <<<(numRowsS + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedSRegion, uncompressedSSuppkey, hashTableS, numRowsS);

  workspace.hashTableStorageC.zero(stream);
  HashTable hashTableC =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageC.get());
  buildSSBQ41HashTableC<kBlockDim, kItemsPerThread>
      <<<(numRowsC + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedCRegion, uncompressedCCustkey, uncompressedCNation,
          hashTableC, numRowsC);

  CASDEC_CHECK_CUDA(
      cudaMemsetAsync(result.data(), 0, result.size_bytes(), stream));

  auto gridDim = launchPlan.gridDim(plan.column);
  auto blockDim = launchPlan.blockDim();
  querySSBQ41Kernel<<<gridDim, blockDim, plan.totalSharedMemory(), stream>>>(
      plan.column,            //
      compressedLoOrderdate,  //
      plan.sharedMemory[0],   //
      compressedLoPartkey,    //
      plan.sharedMemory[1],   //
      compressedLoCustkey,    //
      plan.sharedMemory[2],   //
      compressedLoSuppkey,    //
      plan.sharedMemory[3],   //
      compressedLoSupplycost, //
      plan.sharedMemory[4],   //
      uncompressedLoRevenue,  //
      hashTableD, hashTableP, hashTableS, hashTableC, result.data(),
      launchPlan.numBatchesPerThreadBlock);
}
