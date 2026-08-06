#pragma once

#include <optional>

#include "casdec/plan.hpp"

namespace casdec::chunk {
class Encoder;
} // namespace casdec::chunk

namespace casdec::plan {

// Takes in the decision tree of a compressed chunk, and compiles it into a
// plan.
// This is the real run: you attach that plan to the metadata.
Plan compile(const std::byte *raw);
// Speculatively compile. Failure is acceptable.
std::optional<Plan> speculativelyCompile(const chunk::Encoder &encoder);

// Compile into a plan and attach it to the metadata section of the raw data.
void attachPlan(std::byte *raw);

// attachPlan for all the chunks in the column.
void attachPlanToColumn(std::byte *rawColumn);

} // namespace casdec::plan
