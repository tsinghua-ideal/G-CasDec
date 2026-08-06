function(add_casdec_tool TOOL_NAME TOOL_ENTRY_PATH)
    add_executable(${TOOL_NAME} ${TOOL_ENTRY_PATH})
    target_link_libraries(${TOOL_NAME}
            casdec ${Boost_LIBRARIES} ${ARGN})
endfunction()

add_casdec_tool(aggregate "aggregate.cpp;aggregate.cu;aggregate_float.cu")
# To see register spilling info, uncomment the following line
casdec_ptxas_verbose(aggregate)

add_casdec_tool(aggregate_unaligned aggregate_unaligned.cu)
add_casdec_tool(compress compress.cpp)
add_casdec_tool(decompress decompress.cpp)
add_casdec_tool(decompress_unaligned decompress_unaligned.cu)
add_casdec_tool(extract_column extract_column.cpp)
add_casdec_tool(merge_statistics merge_statistics.cpp)
add_casdec_tool(utilities utilities.cpp TBB::tbb)
