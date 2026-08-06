#pragma once

#include "casdec/plan/launch.hpp"

casdec::plan::LaunchPlan
getAggregateLaunchPlan(const casdec::plan::ColumnPlan &columnPlan,
                       unsigned numRepetitions);
casdec::plan::LaunchPlan
getAggregateLaunchPlanFloat(const casdec::plan::ColumnPlan &columnPlan,
                            unsigned numRepetitions);

void aggregate(const casdec::plan::ColumnPlan &plan,
               const casdec::plan::LaunchPlan &launchPlan,
               const std::byte *compressed, size_t compressedSize,
               unsigned long long *result, cudaStream_t stream);
void aggregateFloat(const casdec::plan::ColumnPlan &plan,
                    const casdec::plan::LaunchPlan &launchPlan,
                    const std::byte *compressed, size_t compressedSize,
                    unsigned long long *result, cudaStream_t stream);
