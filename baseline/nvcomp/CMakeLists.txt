add_executable(nvcomp_compress compress.cpp)
target_include_directories(nvcomp_compress PRIVATE ${nvcomp_INCLUDE_DIR})
target_link_libraries(nvcomp_compress PRIVATE ${Boost_LIBRARIES} nvcomp CUDA::cudart_static)

add_executable(nvcomp_decompress decompress.cpp)
target_include_directories(nvcomp_decompress PRIVATE ${nvcomp_INCLUDE_DIR})
target_link_libraries(nvcomp_decompress PRIVATE ${Boost_LIBRARIES} nvcomp CUDA::cudart_static)
