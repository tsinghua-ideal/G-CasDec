add_library(casdec STATIC
    casdec.cpp
    decompress_chunk.cu
    decompress_chunk_float.cu
    decompress_column.cu
    decompress_column_float.cu
    plan.cpp
    plan/compile.cpp
    plan/launch.cpp
    plan/op.cpp
    postprocess.cu
    runtime/allocator.cu
    util/ssb.cpp
)
target_link_libraries(casdec PUBLIC OpenMP::OpenMP_CXX)
