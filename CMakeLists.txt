cmake_minimum_required(VERSION 3.20)

project(pitstore
  VERSION 0.1.0
  DESCRIPTION "Bitemporal point-in-time time-series store"
  LANGUAGES CXX)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not supported. Use a preset, e.g. `cmake --preset release`.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PITSTORE_BUILD_TESTS "Build the C++ test suite" ON)
option(PITSTORE_BUILD_BENCH "Build the benchmark binary" ON)
option(PITSTORE_BUILD_PYTHON "Build the Python extension module (needs pybind11)" OFF)
option(PITSTORE_WERROR "Treat compiler warnings as errors" OFF)
set(PITSTORE_SANITIZE "" CACHE STRING
  "Comma separated sanitizer list passed to -fsanitize, e.g. address,undefined or thread")

if(PITSTORE_SANITIZE)
  add_compile_options(-fsanitize=${PITSTORE_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${PITSTORE_SANITIZE})
  if(PITSTORE_SANITIZE MATCHES "undefined")
    add_compile_options(-fno-sanitize-recover=undefined)
  endif()
endif()

find_package(Threads REQUIRED)

# Warning flags shared by every target in this project.
add_library(pitstore_warnings INTERFACE)
target_compile_options(pitstore_warnings INTERFACE
  -Wall -Wextra -Wpedantic
  -Wshadow -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual
  -Wimplicit-fallthrough -Wmissing-declarations)
if(PITSTORE_WERROR)
  target_compile_options(pitstore_warnings INTERFACE -Werror)
endif()

add_library(pitstore STATIC
  src/crc32c.cpp
  src/error.cpp
  src/file_util.cpp
  src/manifest.cpp
  src/memtable.cpp
  src/min_tree.cpp
  src/segment.cpp
  src/snapshot.cpp
  src/store.cpp
  src/wal.cpp)
add_library(pitstore::pitstore ALIAS pitstore)
target_include_directories(pitstore
  PUBLIC  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(pitstore
  PUBLIC  Threads::Threads
  PRIVATE $<BUILD_INTERFACE:pitstore_warnings>)
set_target_properties(pitstore PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(PITSTORE_BUILD_TESTS)
  enable_testing()
  add_executable(pitstore_tests
    tests/main.cpp
    tests/test_concurrency.cpp
    tests/test_crc32c.cpp
    tests/test_differential.cpp
    tests/test_memtable.cpp
    tests/test_min_tree.cpp
    tests/test_query.cpp
    tests/test_segment.cpp
    tests/test_store.cpp
    tests/test_wal.cpp)
  target_include_directories(pitstore_tests PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(pitstore_tests PRIVATE pitstore pitstore_warnings)
  # One CTest entry per test group; the harness runs every case whose name has the prefix.
  foreach(group crc32c wal segment min_tree memtable store query differential concurrency)
    add_test(NAME ${group} COMMAND pitstore_tests ${group}_)
  endforeach()
endif()

if(PITSTORE_BUILD_BENCH)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _pitstore_bt)
  set(PITSTORE_EFFECTIVE_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_pitstore_bt}} -std=c++20")
  string(STRIP "${PITSTORE_EFFECTIVE_FLAGS}" PITSTORE_EFFECTIVE_FLAGS)
  configure_file(bench/build_info.hpp.in ${PROJECT_BINARY_DIR}/generated/build_info.hpp @ONLY)
  add_executable(pitstore_bench bench/pitstore_bench.cpp)
  target_include_directories(pitstore_bench PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_BINARY_DIR}/generated)
  target_link_libraries(pitstore_bench PRIVATE pitstore pitstore_warnings)
endif()

if(PITSTORE_BUILD_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT pybind11_DIR)
    execute_process(
      COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(pitstore_python python/pitstore_module.cpp)
  set_target_properties(pitstore_python PROPERTIES OUTPUT_NAME pitstore)
  target_link_libraries(pitstore_python PRIVATE pitstore pitstore_warnings)
endif()
