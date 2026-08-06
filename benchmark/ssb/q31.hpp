#pragma once

#include <span>

#include "casdec/plan/launch.hpp"
#include "casdec/runtime/allocator.hpp"

inline constexpr unsigned kQ31DDatekeyMin = 19920101u;
inline constexpr unsigned kQ31DDatekeyMax = 19981230u;
inline constexpr unsigned kQ31DYearMin = 1992u;
inline constexpr unsigned kQ31DYearMax = 1998u;
inline constexpr unsigned kQ31NumYears = kQ31DYearMax - kQ31DYearMin + 1;
inline constexpr unsigned kQ31NationCardinality = 25u;
inline constexpr unsigned kQ31TargetRegion = 2u;

struct Q31Result {
  unsigned dYear;
  unsigned cNation;
  unsigned sNation;
  unsigned long long sumLoRevenue;
};

struct Q31Workspace {
  casdec::runtime::Storage hashTableStorageD;
  casdec::runtime::Storage hashTableStorageC;
  casdec::runtime::Storage hashTableStorageS;
};

Q31Workspace prepareSSBQ31(casdec::runtime::Allocator &allocator,
                           size_t numRowsD, size_t numRowsC, size_t numRowsS,
                           cudaStream_t stream);

casdec::plan::LaunchPlan
getQuerySSBQ31LaunchPlan(const casdec::plan::MultiColumnPlan &plan);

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
                 cudaStream_t stream);
