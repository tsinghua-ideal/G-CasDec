add_library(tile_based STATIC src/binpack.cpp src/deltabinpack.cpp src/rlebinpack.cpp)

# Make the "include" directory available to consumers of tile_based
target_include_directories(tile_based PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
