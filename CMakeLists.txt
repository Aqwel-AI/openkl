cmake_minimum_required(VERSION 3.20)
project(openkl VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization and compiler options
if(MSVC)
    add_compile_options(/O2 /W4)
else()
    add_compile_options(-O3 -Wall -Wextra)
endif()

# ==============================================================================
# Platform & Accelerator Detection
# ==============================================================================
option(OPENKL_ENABLE_METAL "Enable Apple Metal GPU acceleration" OFF)
option(OPENKL_ENABLE_CUDA  "Enable NVIDIA CUDA GPU acceleration" OFF)

if(APPLE)
    enable_language(OBJCXX)
    set(OPENKL_ENABLE_METAL ON)
    message(STATUS "[OpenKL] Apple Silicon / macOS detected. Enabling Metal acceleration.")
endif()

# ==============================================================================
# Core Library Sources
# ==============================================================================
set(OPENKL_CORE_SOURCES
    src/core/buffer.cpp
    src/core/column.cpp
    src/core/cpu_engine.cpp
    src/core/engine.cpp
    src/core/table.cpp
)

set(OPENKL_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(OPENKL_ENABLE_METAL)
    list(APPEND OPENKL_CORE_SOURCES src/metal/metal_engine.mm)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
endif()

add_library(openkl_core STATIC ${OPENKL_CORE_SOURCES})
target_include_directories(openkl_core PUBLIC ${OPENKL_INCLUDE_DIRS})

if(OPENKL_ENABLE_METAL)
    target_compile_definitions(openkl_core PUBLIC OPENKL_ENABLE_METAL)
    target_link_libraries(openkl_core PUBLIC ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    # Enable ARC for Objective-C++ files
    set_source_files_properties(src/metal/metal_engine.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

if(OPENKL_ENABLE_CUDA)
    target_compile_definitions(openkl_core PUBLIC OPENKL_ENABLE_CUDA)
endif()

# ==============================================================================
# Python Bindings (pybind11)
# ==============================================================================
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Attempt to locate pybind11 via CMake config or Python module
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(pybind11_DIR)
        find_package(pybind11 CONFIG REQUIRED PATHS "${pybind11_DIR}")
    else()
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG        v2.13.6
        )
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()

message(STATUS "[OpenKL] Using pybind11 version: ${pybind11_VERSION}")

# Build Python C++ extension module
pybind11_add_module(_openkl python/bindings.cpp)
target_link_libraries(_openkl PRIVATE openkl_core)
target_include_directories(_openkl PRIVATE ${OPENKL_INCLUDE_DIRS})

# Place the shared library directly inside python/openkl for in-tree imports
set_target_properties(_openkl PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
)

# ==============================================================================
# Testing Targets
# ==============================================================================
enable_testing()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_main.cpp")
    add_executable(openkl_cpp_tests tests/cpp/test_main.cpp)
    target_link_libraries(openkl_cpp_tests PRIVATE openkl_core)
    add_test(NAME CppTests COMMAND openkl_cpp_tests)
endif()
