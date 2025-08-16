cmake_minimum_required(VERSION 3.22)

# set(CUDAToolkit_ROOT "/usr/local/cuda")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
set(CMAKE_CUDA_STANDARD 20)

project(untitled CUDA CXX)

find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/MatrixMults
)

set(SOURCE_FILES
        main.cpp
        MatrixMults/Multv1.cu
        MatrixMults/Multv2.cu
        MatrixMults/MultCPU.cu
)

add_executable(untitled ${SOURCE_FILES})

target_link_libraries(untitled PRIVATE CUDA::cudart)


set_target_properties(untitled PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
