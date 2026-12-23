cmake_minimum_required(VERSION 3.24)

project(GlyphshellRuntimeTensorRtBridge LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

set(TENSORRT_ROOT "" CACHE PATH "TensorRT SDK root containing include, lib, and bin")
set(CUDAToolkit_ROOT "" CACHE PATH "CUDA Toolkit root")

if(NOT EXISTS "${TENSORRT_ROOT}/include/NvInfer.h")
    message(FATAL_ERROR "TENSORRT_ROOT must identify a native TensorRT SDK")
endif()

if(WIN32)
    set(TENSORRT_LIBRARY "${TENSORRT_ROOT}/lib/nvinfer_10.lib")
    set(TENSORRT_PLUGIN_LIBRARY "${TENSORRT_ROOT}/lib/nvinfer_plugin_10.lib")
else()
    find_library(TENSORRT_LIBRARY nvinfer HINTS "${TENSORRT_ROOT}/lib" REQUIRED)
    find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin HINTS "${TENSORRT_ROOT}/lib" REQUIRED)
endif()

if(NOT EXISTS "${TENSORRT_LIBRARY}")
    message(FATAL_ERROR "TensorRT import/runtime library was not found: ${TENSORRT_LIBRARY}")
endif()
if(NOT EXISTS "${TENSORRT_PLUGIN_LIBRARY}")
    message(FATAL_ERROR "TensorRT plugin import/runtime library was not found: ${TENSORRT_PLUGIN_LIBRARY}")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(glyphshell_tensorrt_bridge SHARED
    glyphshell_tensorrt_bridge.cpp
    glyphshell_matmul_nbits_plugin.cu
    glyphshell_matmul_nbits_plugin_v3.cu)

target_compile_features(glyphshell_tensorrt_bridge PRIVATE cxx_std_20)
set_target_properties(glyphshell_tensorrt_bridge PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
target_compile_definitions(glyphshell_tensorrt_bridge PRIVATE
    GLYPHSHELL_TENSORRT_BRIDGE_BUILD
    NOMINMAX
    WIN32_LEAN_AND_MEAN)
target_include_directories(glyphshell_tensorrt_bridge PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../abi")
target_include_directories(glyphshell_tensorrt_bridge SYSTEM PRIVATE
    "${TENSORRT_ROOT}/include")
target_link_libraries(glyphshell_tensorrt_bridge PRIVATE
    "${TENSORRT_LIBRARY}"
    "${TENSORRT_PLUGIN_LIBRARY}"
    CUDA::cudart)

if(MSVC)
    target_compile_options(glyphshell_tensorrt_bridge PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4;/WX;/EHsc;/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4;-Xcompiler=/wd4996>)
    target_link_options(glyphshell_tensorrt_bridge PRIVATE /Brepro)
else()
    target_compile_options(glyphshell_tensorrt_bridge PRIVATE -Wall -Wextra -Werror)
endif()

set_target_properties(glyphshell_tensorrt_bridge PROPERTIES
    OUTPUT_NAME "glyphshell_tensorrt_bridge"
    WINDOWS_EXPORT_ALL_SYMBOLS ON)

option(GLYPHSHELL_TENSORRT_BUILD_SPECIFICATIONS "Build focused GPU plugin specifications" OFF)
if(GLYPHSHELL_TENSORRT_BUILD_SPECIFICATIONS)
    add_executable(glyphshell_matmul_nbits_specifications tests/matmul_nbits_specifications.cu)
    set_target_properties(glyphshell_matmul_nbits_specifications PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)
    target_include_directories(glyphshell_matmul_nbits_specifications PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../abi"
        "${TENSORRT_ROOT}/include")
    target_link_libraries(glyphshell_matmul_nbits_specifications PRIVATE
        glyphshell_tensorrt_bridge "${TENSORRT_LIBRARY}" CUDA::cudart)
endif()
