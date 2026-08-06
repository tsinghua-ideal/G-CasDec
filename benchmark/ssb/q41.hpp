#pragma once

#include <span>

#include "casdec/plan/launch.hpp"
#include "casdec/runtime/allocator.hpp"

inline constexpr unsigned kDDatekeyMin = 19920101u;
inline constexpr unsigned kDDatekeyMax = 19981230u;
inline constexpr unsigned kDYearMin = 1992u;
inline constexpr unsigned kDYearMax = 1998u;
inline constexpr unsigned kQ41NumYears = kDYearMax - kDYearMin + 1;
inline constexpr unsigned kCNationCardinality = 25u;
inline constexpr unsigned kSRegionFilterValue = 1u;
inline constexpr unsigned kCRegionFilterValue = 1u;
inline constexpr unsigned kPMfgrMax = 1u;

struct Q41Result {
  unsigned dYear;
  unsigned cNation;
  unsigned long long sumProfit;
};

struct Q41Workspace {
  casdec::runtime::Storage hashTableStorageD;
  casdec::runtime::Storage hashTableStorageP;
  casdec::runtime::Storage hashTableStorageS;
  casdec::runtime::Storage hashTableStorageC;
};

Q41Workspace prepareSSBQ41(casdec::runtime::Allocator &allocator, //
                           size_t numRowsD, size_t numRowsP, size_t numRowsS,
                           size_t numRowsC, cudaStream_t stream);

casdec::plan::LaunchPlan
getQuerySSBQ41LaunchPlan(const casdec::plan::MultiColumnPlan &plan);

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
                 cudaStream_t stream);
