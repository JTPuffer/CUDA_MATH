cmake_minimum_required(VERSION 3.22)

set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
set(CMAKE_CUDA_STANDARD 20)

project(untitled CUDA)


add_executable(untitled main.cu
        Math.h)

set_target_properties(untitled PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
