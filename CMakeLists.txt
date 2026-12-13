cmake_minimum_required(VERSION 3.26)
project(stride LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(STRIDE_BUILD_PYTHON "Build the Python extension" ON)
option(STRIDE_BUILD_TESTS "Build the native test program" OFF)
option(STRIDE_POISON_RELEASED_MEMORY "Fill released scratch memory with NaN" OFF)
option(STRIDE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(STRIDE_SANITIZE "" CACHE STRING "Value passed to -fsanitize")

add_library(stride_core STATIC
    native/core/arena.cpp
    native/core/model.cpp
    native/core/weights.cpp
    native/cpu/attention.cpp
    native/cpu/ops.cpp)
target_include_directories(stride_core PUBLIC native/include)
target_compile_options(stride_core PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
if(STRIDE_WARNINGS_AS_ERRORS)
    target_compile_options(stride_core PRIVATE -Werror)
endif()
if(STRIDE_POISON_RELEASED_MEMORY)
    target_compile_definitions(stride_core PRIVATE STRIDE_POISON_RELEASED_MEMORY)
endif()
if(STRIDE_SANITIZE)
    target_compile_options(stride_core PUBLIC -fsanitize=${STRIDE_SANITIZE} -fno-omit-frame-pointer)
    target_link_options(stride_core PUBLIC -fsanitize=${STRIDE_SANITIZE})
endif()
if(APPLE)
    target_compile_definitions(stride_core PRIVATE STRIDE_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(stride_core PRIVATE "-framework Accelerate")
endif()

if(STRIDE_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_native native/core/bindings.cpp)
    target_link_libraries(_native PRIVATE stride_core)
    install(TARGETS _native DESTINATION stride)
endif()

if(STRIDE_BUILD_TESTS)
    enable_testing()
    add_executable(native_tests tests/native/test_core.cpp)
    target_link_libraries(native_tests PRIVATE stride_core)
    add_test(NAME native_tests COMMAND native_tests)
endif()
