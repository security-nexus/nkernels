cmake_minimum_required(VERSION 3.24)
project(GlyphshellAttention LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)
add_library(glyphshell_attention SHARED src/inference_exact_attention.cu)
target_include_directories(glyphshell_attention PRIVATE ../common)
set_source_files_properties(src/inference_exact_attention.cu PROPERTIES
    COMPILE_OPTIONS "-ftz=false;-prec-div=true;-prec-sqrt=true;-fmad=false")
target_compile_features(glyphshell_attention PRIVATE cxx_std_17)
target_link_libraries(glyphshell_attention PRIVATE CUDA::cudart)
set_target_properties(glyphshell_attention PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
