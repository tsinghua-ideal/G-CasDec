add_library(galp_codec STATIC
  codec.cpp
  alp/alp-bindings.cu
  alp/falp.cpp
  fls/ffor.cpp
)
set_source_files_properties(codec.cpp PROPERTIES LANGUAGE CUDA)
target_include_directories(galp_codec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(galp_codec PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-w>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-w>
)

add_executable(galp_compress compress.cpp)
target_link_libraries(galp_compress PRIVATE galp_codec ${Boost_LIBRARIES})

add_executable(galp_decompress decompress.cu)
target_link_libraries(galp_decompress PRIVATE galp_codec ${Boost_LIBRARIES})
target_compile_options(galp_decompress PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-w>
)

add_executable(galp_aggregate aggregate.cu)
target_link_libraries(galp_aggregate PRIVATE galp_codec ${Boost_LIBRARIES})
target_compile_options(galp_aggregate PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-w>
)
