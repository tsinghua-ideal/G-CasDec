add_library(fastlanes_gpu STATIC src/pack.cpp src/transpose.cpp src/unrsum.cpp)

# Make the "include" directory available to consumers of fastlanes_gpu
target_include_directories(fastlanes_gpu INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
