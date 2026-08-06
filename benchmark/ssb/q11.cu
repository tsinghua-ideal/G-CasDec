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
  CASDEC_BITPACK_BIT_WIDTH_CASE(4)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(6)                                             \
  CASDEC_BITPACK_BIT_WIDTH_CASE(16)                                            \
  CASDEC_BITPACK_BIT_WIDTH_CASE(25)                                            \
  // End of CASDEC_BITPACK_BIT_WIDTH_RUNTIME_POSSIBLY_SIGNED

#include <cub/cub.cuh>
#include <cuda/std/bitset>

#include "casdec/column.hpp"
#include "casdec/plan/launch.hpp"
#include "casdec/runtime/vm.cuh"
#include "casdec/util/cuda.hpp"

__global__ void
// __maxnreg__(80) // To increase occupancy.
querySSBQ11Kernel(__grid_constant__ const casdec::column::Column column,    //
                  const std::byte *__restrict__ compressedLoOrderdate,      //
                  unsigned smemLoOrderdate,                                 //
                  const std::byte *__restrict__ compressedLoDiscount,       //
                  unsigned smemLoDiscount,                                  //
                  const std::byte *__restrict__ compressedLoQuantity,       //
                  unsigned smemLoQuantity,                                  //
                  const unsigned *__restrict__ uncompressedLoExtendedPrice, //
                  unsigned long long *__restrict__ revenue,                 //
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

  auto programLoQuantity = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoQuantity),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoQuantity;

  auto programLoDiscount = casdec::runtime::loadProgram<Layout>(
      casdec::column::Decoder::getCurrentChunk(compressedLoDiscount),
      batchIdBegin, scratchpadPtr);
  scratchpadPtr += smemLoDiscount;

  const unsigned *ptrLoExtendedPrice = cuda::associate_access_property(
      uncompressedLoExtendedPrice +
          (chunkId * casdec::CompressionDefaults::kNumBatchesPerChunk +
           batchIdBegin) *
              Layout::kBatchSize,
      cuda::access_property::streaming{});

  unsigned long long threadRevenue = 0;

  for (; it;) {
    // where lo_orderdate >= 19930101
    //   and lo_orderdate < 19940101
    //   and lo_discount >= 1
    //   and lo_quantity <= 3
    //   and lo_quantity < 25;

    casdec::Fragment<Layout> items;

    auto vm = casdec::runtime::VirtualMachine(
        casdec::runtime::LoadedProgram<Layout>(),
        casdec::FragmentOutputFunctor<Layout>());

    // Use a loop to avoid code bloating.
#pragma unroll 1
    for (unsigned col = 0; col < 3; ++col) {
      switch (col) {
      case 0: {
        vm.reload(programLoOrderdate);
        break;
      }
      case 1: {
        vm.reload(programLoQuantity);
        break;
      }
      case 2: {
        vm.reload(programLoDiscount);
        break;
      }
      default:
        CASDEC_UNREACHABLE("Unexpected column index");
      }
      vm();
      switch (col) {
      case 0: {
#pragma unroll
        for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
          auto &loOrderdate = vm->fragment[i];
          items[i] = (loOrderdate >= 19930101u) && (loOrderdate < 19940101u);
        }
        break;
      }
      case 1: {
#pragma unroll
        for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
          auto &loQuantity = vm->fragment[i];
          items[i] &= (loQuantity < 25u);
        }
        break;
      }
      case 2: {
#pragma unroll
        for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
          auto &loDiscount = vm->fragment[i];
          items[i] &= (loDiscount >= 1u) && (loDiscount <= 3u);
        }
        break;
      }
      default:
        CASDEC_UNREACHABLE("Unexpected column index");
      }
    }

#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      if (items[i]) {
        items[i] = ptrLoExtendedPrice[Layout::logicalIndex(threadIdx.x, i)];
      }
    }

    // Overlap.
    it.increment(programLoOrderdate, programLoQuantity, programLoDiscount);

    // TODO: if we are out-of-bounds, filter the values.
#pragma unroll
    for (unsigned i = 0; i < Layout::kNumIterations; ++i) {
      auto &loDiscount = vm->fragment[i];
      auto &loExtendedPrice = items[i];
      // select sum(lo_extendedprice * lo_discount) as revenue
      threadRevenue += loExtendedPrice * loDiscount;
    }
    ptrLoExtendedPrice += Layout::kBatchSize;
  }

  using WarpReduce = cub::WarpReduce<unsigned long long>;
  __shared__ typename WarpReduce::TempStorage tempStorage;
  unsigned long long warpRevenue = WarpReduce(tempStorage).Sum(threadRevenue);
  __syncwarp();

  if (casdec::thread0()) {
    atomicAdd(revenue, warpRevenue);
  }
}

casdec::plan::LaunchPlan
getQuerySSBQ11LaunchPlan(const casdec::plan::MultiColumnPlan &plan) {
  return plan.getLaunchPlan((const void *)querySSBQ11Kernel,
                            /*numRepetitions=*/1);
}

void querySSBQ11(const casdec::plan::MultiColumnPlan &plan,   //
                 const casdec::plan::LaunchPlan &launchPlan,  //
                 const std::byte *compressedLoOrderdate,      //
                 const std::byte *compressedLoDiscount,       //
                 const std::byte *compressedLoQuantity,       //
                 const unsigned *uncompressedLoExtendedPrice, //
                 unsigned long long *revenue,                 //
                 cudaStream_t stream) {
  auto gridDim = launchPlan.gridDim(plan.column);
  auto blockDim = launchPlan.blockDim();
  querySSBQ11Kernel<<<gridDim, blockDim, plan.totalSharedMemory(), stream>>>(
      plan.column,                 //
      compressedLoOrderdate,       //
      plan.sharedMemory[0],        //
      compressedLoDiscount,        //
      plan.sharedMemory[1],        //
      compressedLoQuantity,        //
      plan.sharedMemory[2],        //
      uncompressedLoExtendedPrice, //
      revenue,                     //
      launchPlan.numBatchesPerThreadBlock);
}
