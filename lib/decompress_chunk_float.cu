#include "casdec/scheme/bitpack/runtime_full_width.hpp"

#define CASDEC_OP_FUSION_LIST_SLIM CASDEC_OP_FUSION_LIST_FLOAT
#define CASDEC_DECOMPRESS_CHUNK_KERNEL_NAME decompressChunkKernelFloat
#define CASDEC_DECOMPRESS_CHUNK_FUNCTION_NAME decompressChunkFloat

#include "./decompress_chunk.cu"
