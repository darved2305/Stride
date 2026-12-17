cmake_minimum_required(VERSION 3.26)
project(stride LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(STRIDE_BUILD_PYTHON "Build the Python extension" ON)
option(STRIDE_BUILD_TESTS "Build the native test program" OFF)
option(STRIDE_POISON_RELEASED_MEMORY "Fill released scratch memory with NaN" OFF)
option(STRIDE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(STRIDE_SANITIZE "" CACHE STRING "Value passed to -fsanitize")

add_library(stride_core STATIC
    native/core/arena.cpp
    native/core/cache.cpp
    native/core/model.cpp
    native/core/pages.cpp
    native/core/prefix.cpp
    native/core/weights.cpp
    native/cpu/attention.cpp
    native/cpu/ops.cpp
    native/cpu/sampling.cpp)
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

    enable_language(OBJCXX)
    set(shader_files common reductions elementwise quantized cache attention)
    set(STRIDE_SHADER_SOURCE "")
    foreach(shader_file IN LISTS shader_files)
        set(shader_path "${CMAKE_CURRENT_SOURCE_DIR}/native/metal/${shader_file}.metal")
        file(READ "${shader_path}" shader_text)
        string(APPEND STRIDE_SHADER_SOURCE "${shader_text}\n")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_path}")
    endforeach()
    set(common_path "${CMAKE_CURRENT_SOURCE_DIR}/native/metal/common.metal")
    set(accelerated_path "${CMAKE_CURRENT_SOURCE_DIR}/native/metal/accelerated.metal")
    set(gated_path "${CMAKE_CURRENT_SOURCE_DIR}/native/metal/gated.metal")
    file(READ "${common_path}" common_text)
    file(READ "${accelerated_path}" accelerated_text)
    file(READ "${gated_path}" gated_text)
    set(rotary_path "${CMAKE_CURRENT_SOURCE_DIR}/native/metal/rotary.metal")
    file(READ "${rotary_path}" rotary_text)
    set(STRIDE_ACCELERATED_SOURCE "${common_text}\n${accelerated_text}\n${gated_text}\n")
    set(STRIDE_ROTARY_SOURCE "${rotary_text}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${accelerated_path}"
                 "${gated_path}" "${rotary_path}")
    configure_file(native/metal/shaders.hpp.in generated/shaders.hpp @ONLY)
    target_sources(stride_core PRIVATE native/metal/backend.mm)
    set_source_files_properties(native/metal/backend.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_include_directories(stride_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(stride_core PUBLIC STRIDE_USE_METAL)
    target_link_libraries(stride_core PRIVATE
        "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders")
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
    foreach(test_name IN ITEMS core pages prefix cache sampling)
        add_executable(test_${test_name} tests/native/test_${test_name}.cpp)
        target_link_libraries(test_${test_name} PRIVATE stride_core)
        add_test(NAME ${test_name} COMMAND test_${test_name})
    endforeach()
endif()
