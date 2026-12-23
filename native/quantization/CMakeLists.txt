cmake_minimum_required(VERSION 3.24)
project(GlyphshellQuantization LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)
add_library(glyphshell_quant_cuda SHARED grouped_qgemv.cu grouped_qgemv_cpu.cpp)
target_include_directories(glyphshell_quant_cuda PRIVATE ../common)
target_compile_features(glyphshell_quant_cuda PRIVATE cxx_std_17)
target_link_libraries(glyphshell_quant_cuda PRIVATE CUDA::cublas)
set_target_properties(glyphshell_quant_cuda PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)

if(MSVC)
    target_compile_options(glyphshell_quant_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
endif()
