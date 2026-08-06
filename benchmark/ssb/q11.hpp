#pragma once

#include "casdec/plan/launch.hpp"

casdec::plan::LaunchPlan
getQuerySSBQ11LaunchPlan(const casdec::plan::MultiColumnPlan &plan);

void querySSBQ11(const casdec::plan::MultiColumnPlan &plan,   //
                 const casdec::plan::LaunchPlan &launchPlan,  //
                 const std::byte *compressedLoOrderdate,      //
                 const std::byte *compressedLoDiscount,       //
                 const std::byte *compressedLoQuantity,       //
                 const unsigned *uncompressedLoExtendedPrice, //
                 unsigned long long *revenue,                 //
                 cudaStream_t stream);
