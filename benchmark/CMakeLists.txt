function(add_casdec_benchmark BENCHMARK_NAME BENCHMARK_ENTRY_PATH)
    add_executable(${BENCHMARK_NAME} ${BENCHMARK_ENTRY_PATH})
    target_link_libraries(${BENCHMARK_NAME}
            casdec ${Boost_LIBRARIES} ${ARGN})
endfunction()

add_subdirectory(ssb)
