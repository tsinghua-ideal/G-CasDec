#pragma once

#include <span>

#include "casdec/plan/launch.hpp"
#include "casdec/runtime/allocator.hpp"

inline constexpr unsigned kDDatekeyMin = 19920101u;
inline constexpr unsigned kDDatekeyMax = 19981230u;
inline constexpr unsigned kDYearMin = 1992u;
inline constexpr unsigned kDYearMax = 1998u;
inline constexpr unsigned kPBrand1Max = 1000u;

struct Q21Result {
  unsigned dYear;
  unsigned pBrand1;
  unsigned long long sumLoRevenue;
};

struct Q21Workspace {
  casdec::runtime::Storage hashTableStorageD;
  casdec::runtime::Storage hashTableStorageP;
  casdec::runtime::Storage hashTableStorageS;
};

Q21Workspace prepareSSBQ21(casdec::runtime::Allocator &allocator,
                           size_t numRowsD, size_t numRowsP, size_t numRowsS,
                           cudaStream_t stream);

casdec::plan::LaunchPlan
getQuerySSBQ21LaunchPlan(const casdec::plan::MultiColumnPlan &plan);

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
                 cudaStream_t stream                         //
);
