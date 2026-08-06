#include "casdec/scheme/bitpack/runtime_full_width.hpp"

#define CASDEC_OP_FUSION_LIST_SLIM CASDEC_OP_FUSION_LIST_FLOAT
#define CASDEC_AGGREGATE_KERNEL_NAME aggregateKernelFloat
#define CASDEC_GET_AGGREGATE_LAUNCH_PLAN_NAME getAggregateLaunchPlanFloat
#define CASDEC_AGGREGATE_FUNCTION_NAME aggregateFloat
#define CASDEC_AGGREGATE_SUM_TYPE unsigned

#include "./aggregate.cu"
