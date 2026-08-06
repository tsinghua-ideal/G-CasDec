add_executable(tile_based_aggregate aggregate.cu)
target_link_libraries(tile_based_aggregate PRIVATE tile_based ${Boost_LIBRARIES})

add_executable(tile_based_compress compress.cpp)
target_link_libraries(tile_based_compress PRIVATE tile_based ${Boost_LIBRARIES})

add_executable(tile_based_decompress decompress.cu)
target_link_libraries(tile_based_decompress PRIVATE tile_based ${Boost_LIBRARIES})
