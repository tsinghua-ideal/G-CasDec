function(add_casdec_test TEST_NAME TEST_ENTRY_PATH)
    add_executable(${TEST_NAME} ${TEST_ENTRY_PATH})
    cmake_parse_arguments(ADD_TEST "" "" "DEPENDS" ${ARGN})
    target_link_libraries(${TEST_NAME}
            gtest_main gtest casdec ${ADD_TEST_DEPENDS})
    add_test(${TEST_NAME} ${TEST_NAME})
endfunction()

add_subdirectory(scheme)
add_subdirectory(util)

add_casdec_test(test_end_to_end end2end.cpp)
add_casdec_test(test_fragment fragment.cu)
add_casdec_test(test_layout layout.cpp)
add_casdec_test(test_metadata metadata.cpp)
