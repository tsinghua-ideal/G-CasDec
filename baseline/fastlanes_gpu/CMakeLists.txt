add_executable(fastlanes_gpu_aggregate aggregate.cu)
target_link_libraries(fastlanes_gpu_aggregate PRIVATE fastlanes_gpu ${Boost_LIBRARIES})

add_executable(fastlanes_gpu_compress compress.cpp)
target_link_libraries(fastlanes_gpu_compress PRIVATE fastlanes_gpu ${Boost_LIBRARIES})

add_executable(fastlanes_gpu_decompress decompress.cu)
target_link_libraries(fastlanes_gpu_decompress PRIVATE fastlanes_gpu ${Boost_LIBRARIES})
