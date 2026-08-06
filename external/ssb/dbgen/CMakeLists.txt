cmake_minimum_required(VERSION 3.22)

project(ssb_dbgen LANGUAGES C)

set(DBGEN_COMMON_SOURCES
  build.c
  bm_utils.c
  rnd.c
  bcd2.c
  speed_seed.c
  text.c
  permute.c
)

set(DBGEN_COMMON_DEFINITIONS
  _POSIX_C_SOURCE
  DBNAME="dss"
  LINUX
  DB2
  SSBM
)

add_executable(dbgen
  ${DBGEN_COMMON_SOURCES}
  driver.c
  print.c
  load_stub.c
)

add_executable(qgen
  ${DBGEN_COMMON_SOURCES}
  qgen.c
  varsub.c
)

foreach(DBGEN_TARGET dbgen qgen)
  target_compile_definitions(${DBGEN_TARGET} PRIVATE ${DBGEN_COMMON_DEFINITIONS})
  target_include_directories(${DBGEN_TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${DBGEN_TARGET} PRIVATE m)
  set_target_properties(${DBGEN_TARGET}
    PROPERTIES
      C_STANDARD 17
      C_STANDARD_REQUIRED ON
      C_EXTENSIONS ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
endforeach()
