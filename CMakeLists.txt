cmake_minimum_required(VERSION 3.22)
project(CascadingDecompGPU LANGUAGES C CXX CUDA)

option(CASDEC_ENABLE_CCACHE "Enable ccache" ON)
if(CASDEC_ENABLE_CCACHE)
    find_program(CCACHE "ccache")
    if(CCACHE)
        set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE}")
    endif()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Werror")
# set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)

option(CASDEC_BUILD_WITH_ASSERTS "Build with assertions enabled, when RelWithDebInfo is enabled" ON)
if(CASDEC_BUILD_WITH_ASSERTS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
        string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
        string(REPLACE "-DNDEBUG" "" CMAKE_CUDA_FLAGS_RELWITHDEBINFO "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        string(REPLACE "/DNDEBUG" "" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
        string(REPLACE "/DNDEBUG" "" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
        string(REPLACE "/DNDEBUG" "" CMAKE_CUDA_FLAGS_RELWITHDEBINFO "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
    endif()
endif()

# add_compile_options(-fsanitize=undefined)
# add_link_options(-fsanitize=undefined)

# add_compile_options(-fsanitize=address)
# add_link_options(-fsanitize=address)

set(CMAKE_CUDA_ARCHITECTURES "native")
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
# set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

# if debug enabled, add debug flags
# if(CMAKE_BUILD_TYPE STREQUAL "Debug")
#     set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G")
# endif()

# add a series of debug options.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=--warn-on-double-precision-use,--warn-on-spills,--warning-as-error")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=--warn-on-local-memory-usage")

# if line info is needed, add -lineinfo
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --generate-line-info")

include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

option(CASDEC_ENABLE_OP_FUSION "Enable operator fusion" ON)
if(CASDEC_ENABLE_OP_FUSION)
    add_compile_definitions(CASDEC_ENABLE_OP_FUSION)
endif()

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()
find_package(Boost COMPONENTS program_options REQUIRED)
include_directories(${Boost_INCLUDE_DIRS})

find_package(OpenMP REQUIRED)
find_package(TBB REQUIRED)

find_package(fmt REQUIRED)
link_libraries(fmt::fmt)

find_package(spdlog REQUIRED)
link_libraries(spdlog::spdlog)

enable_testing()
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

include_directories(include)

add_subdirectory(external)

function(casdec_ptxas_verbose TARGET_NAME)
    target_compile_options(${TARGET_NAME} PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
endfunction()

add_subdirectory(lib)

# baseline
find_package(nvcomp REQUIRED)
add_subdirectory(baseline)

add_subdirectory(tool)

add_subdirectory(test)

add_subdirectory(example)

add_subdirectory(benchmark)
