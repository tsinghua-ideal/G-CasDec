// Assertions cause register usage to double
#ifdef __CUDA_ARCH__
#ifndef NDEBUG
#define NDEBUG
#endif
#endif

// This is for compile time optimization.
#define CASDEC_OP_FUSION_LIST_SLIM                                             \
  CASDEC_OP_FUSION_ITEM(BitPacking, FFOR, Transpose)                           \
  CASDEC_OP_FUSION_ITEM(BitPacking, RLE)                                       \
  // End of list

// This is for compile time optimization.
#define CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED                       \
  CASDEC_BITPACK_BIT_WIDTH_CASE(1)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(15)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(16)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(18)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(20)                                            \
  // End of CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/runtime/hash.cuh"
#include "casdec/runtime/tiled.cuh"
#include "casdec/runtime/vm.cuh"
#include "casdec/util/cuda.hpp"

#include "./q21.hpp"

using HashTable = casdec::runtime::HashTable<unsigned, unsigned>;

__global__ void
querySSBQ21Kernel(__grid_constant__ const casdec::column::Column column, //
                  const std::byte *__restrict__ compressedLoOrderdate,   //
                  unsigned smemLoOrderdate,                              //
                  const std::byte *__restrict__ compressedLoPartkey,     //
                  unsigned smemLoPartkey,                                //
                  const std::byte *__restrict__ compressedLoSuppkey,     //
                  unsigned smemLoSuppkey,                                //
                  const unsigned *__restrict__ uncompressedLoRevenue,    //
                  HashTable hashTableD,                                  //
                  HashTable hashTableP,                                  //
                  HashTable hashTableS,                                  //
                  Q21Result *__restrict__ result,                        //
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

  auto programLoSuppkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoSuppkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoSuppkey;

  auto programLoPartkey = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoPartkey),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoPartkey;

  const unsigned *pLoRevenue = cuda::associate_access_property(
      uncompressedLoRevenue +
          (chunkId * casdec::CompressionDefaults::kNumBatchesPerChunk +
           batchIdBegin) *
              Layout::kBatchSize,
      cuda::access_property::streaming{});

  for (; it;) {
    // where lo_orderdate = d_datekey
    //   and lo_partkey = p_partkey
    //   and lo_suppkey = s_suppkey
    //   and p_category = 1
    //   and s_region = 1

    casdec::Fragment<Layout> fragmentLoPBrand1;
    casdec::Fragment<Layout> fragmentLoRevenue;

    auto vm = casdec::runtime::VirtualMachine(
        casdec::runtime::LoadedProgram<Layout>(),
        casdec::FragmentOutputFunctor<Layout>());

    vm.reload(programLoPartkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      auto &loPartkey = vm->fragment[i];
      fragmentLoPBrand1[i] = hashTableP.lookup(loPartkey).value;
    }

    vm.reload(programLoSuppkey);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      auto &loSuppkey = vm->fragment[i];
      if (fragmentLoPBrand1[i]) {
        fragmentLoRevenue[i] = hashTableS.lookup(loSuppkey).key;
      } else {
        fragmentLoRevenue[i] = 0;
      }
    }

    vm.reload(programLoOrderdate);
    vm();
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (fragmentLoRevenue[i]) {
        auto &loOrderdate = vm->fragment[i];
        vm->fragment[i] = hashTableD.lookup(loOrderdate, kDDatekeyMin).value;
      } else {
        vm->fragment[i] = 0;
      }
    }

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (vm->fragment[i]) {
        fragmentLoRevenue[i] = pLoRevenue[Layout::logicalIndex(threadIdx.x, i)];
      } else {
        fragmentLoRevenue[i] = 0;
      }
    }

    // Overlap.
    it.increment(programLoSuppkey, programLoPartkey, programLoOrderdate);

    // TODO: if we are out-of-bounds, filter the values.
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (fragmentLoRevenue[i]) {
        auto &pBrand1 = fragmentLoPBrand1[i];
        auto &dYear = vm->fragment[i];
        auto &loRevenue = fragmentLoRevenue[i];
        auto hash = pBrand1 * (kDYearMax - kDYearMin + 1) + (dYear - kDYearMin);
        result[hash].dYear = dYear;
        result[hash].pBrand1 = pBrand1;
      }
    }
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (fragmentLoRevenue[i]) {
        auto &pBrand1 = fragmentLoPBrand1[i];
        auto &dYear = vm->fragment[i];
        auto &loRevenue = fragmentLoRevenue[i];
        auto hash = pBrand1 * (kDYearMax - kDYearMin + 1) + (dYear - kDYearMin);
        atomicAdd(&result[hash].sumLoRevenue, loRevenue);
      }
    }
    pLoRevenue += Layout::kBatchSize;
  }
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ21HashTableD(const unsigned *__restrict__ dDatekey,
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

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dDatekey + tileOffset, fragmentDDatekey, numTileItems, 0u);

  unsigned fragmentDYear[ItemsPerThread];

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      dYear + tileOffset, fragmentDYear, numTileItems, 0u);

  hashTableD.tiledInsert2<BlockDim, ItemsPerThread>(
      selected, fragmentDDatekey, fragmentDYear, kDDatekeyMin);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ21HashTableP(const unsigned *__restrict__ pCategory,
                                      const unsigned *__restrict__ pPartkey,
                                      const unsigned *__restrict__ pBrand1,
                                      HashTable hashTableP, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragment[ItemsPerThread];

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      pCategory + tileOffset, fragment, numTileItems, 0u);

  // Since we have filled out-of-bounds with 0, no need to check bounds here.
  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragment, [](unsigned category) { return category == 1u; });

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      pPartkey + tileOffset, fragment, numTileItems, 0u);

  unsigned fragmentPBrand1[ItemsPerThread];

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      pBrand1 + tileOffset, fragmentPBrand1, numTileItems, 0u);

  hashTableP.tiledInsert2<BlockDim, ItemsPerThread>(selected, fragment,
                                                    fragmentPBrand1);
}

template <unsigned BlockDim, unsigned ItemsPerThread>
__global__ void buildSSBQ21HashTableS(const unsigned *__restrict__ sRegion,
                                      const unsigned *__restrict__ sSuppkey,
                                      HashTable hashTableS, size_t numRows) {
  constexpr unsigned kTileSize = BlockDim * ItemsPerThread;

  const unsigned tileOffset = blockIdx.x * kTileSize;
  unsigned numTiles = (numRows + kTileSize - 1) / kTileSize;
  unsigned numTileItems =
      (blockIdx.x == numTiles - 1) ? (numRows - tileOffset) : kTileSize;

  unsigned fragment[ItemsPerThread];

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sRegion + tileOffset, fragment, numTileItems, 0u);

  // Since we have filled out-of-bounds with 0, no need to check bounds here.
  auto selected = casdec::runtime::tiledPredDirect<BlockDim, ItemsPerThread>(
      fragment, [](unsigned region) { return region == 1u; });

  casdec::runtime::tiledLoad<BlockDim, ItemsPerThread>(
      sSuppkey + tileOffset, fragment, numTileItems, 0u);

  hashTableS.tiledInsert1<BlockDim, ItemsPerThread>(selected, fragment);
}

Q21Workspace prepareSSBQ21(casdec::runtime::Allocator &allocator,
                           [[maybe_unused]] size_t numRowsD, size_t numRowsP,
                           size_t numRowsS, cudaStream_t stream) {
  auto hashTableStorageD = casdec::runtime::Storage(
      allocator, (kDDatekeyMax - kDDatekeyMin + 1) * sizeof(HashTable::Entry),
      stream);
  auto hashTableStorageP = casdec::runtime::Storage(
      allocator, numRowsP * sizeof(HashTable::Entry), stream);
  auto hashTableStorageS = casdec::runtime::Storage(
      allocator, numRowsS * sizeof(HashTable::Entry), stream);
  return {
      std::move(hashTableStorageD),
      std::move(hashTableStorageP),
      std::move(hashTableStorageS),
  };
}

casdec::plan::LaunchPlan
getQuerySSBQ21LaunchPlan(const casdec::plan::MultiColumnPlan &plan) {
  return plan.getLaunchPlan((const void *)querySSBQ21Kernel,
                            /*numRepetitions=*/1);
}

void querySSBQ21(const casdec::plan::MultiColumnPlan &plan,  //
                 const casdec::plan::LaunchPlan &launchPlan, //
                 const std::byte *compressedLoOrderdate,     //
                 const std::byte *compressedLoPartkey,       //
                 const std::byte *compressedLoSuppkey,       //
                 const unsigned *uncompressedLoRevenue,      //
                 const unsigned *uncompressedDDatekey,       //
                 const unsigned *uncompressedDYear,          //
                 size_t numRowsD,                            //
                 const unsigned *uncompressedPPartkey,       //
                 const unsigned *uncompressedPBrand1,        //
                 const unsigned *uncompressedPCategory,      //
                 size_t numRowsP,                            //
                 const unsigned *uncompressedSSuppkey,       //
                 const unsigned *uncompressedSRegion,        //
                 size_t numRowsS,                            //
                 const Q21Workspace &workspace,              //
                 std::span<Q21Result> result,                //
                 cudaStream_t stream) {
  // Build hash tables.
  constexpr auto kBlockDim = casdec::plan::kLaunchBoundsBlockDim;
  constexpr auto kItemsPerThread = 8;
  constexpr auto kTileSize = kBlockDim * kItemsPerThread;

  workspace.hashTableStorageD.zero(stream);
  HashTable hashTableD =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageD.get());
  buildSSBQ21HashTableD<kBlockDim, kItemsPerThread>
      <<<(numRowsD + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedDDatekey, uncompressedDYear, hashTableD, numRowsD);

  workspace.hashTableStorageP.zero(stream);
  HashTable hashTableP =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageP.get());
  buildSSBQ21HashTableP<kBlockDim, kItemsPerThread>
      <<<(numRowsP + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedPCategory, uncompressedPPartkey, uncompressedPBrand1,
          hashTableP, numRowsP);

  workspace.hashTableStorageS.zero(stream);
  HashTable hashTableS =
      static_cast<HashTable::Entry *>(workspace.hashTableStorageS.get());
  buildSSBQ21HashTableS<kBlockDim, kItemsPerThread>
      <<<(numRowsS + kTileSize - 1) / kTileSize, kBlockDim, 0, stream>>>(
          uncompressedSRegion, uncompressedSSuppkey, hashTableS, numRowsS);

  CASDEC_CHECK_CUDA(
      cudaMemsetAsync(result.data(), 0, result.size_bytes(), stream));

  auto gridDim = launchPlan.gridDim(plan.column);
  auto blockDim = launchPlan.blockDim();
  querySSBQ21Kernel<<<gridDim, blockDim, plan.totalSharedMemory(), stream>>>(
      plan.column,           //
      compressedLoOrderdate, //
      plan.sharedMemory[0],  //
      compressedLoPartkey,   //
      plan.sharedMemory[1],  //
      compressedLoSuppkey,   //
      plan.sharedMemory[2],  //
      uncompressedLoRevenue, //
      hashTableD,            //
      hashTableP,            //
      hashTableS,            //
      result.data(),         //
      launchPlan.numBatchesPerThreadBlock);
}
