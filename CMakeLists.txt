cmake_minimum_required(VERSION 3.22)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Compile for the T4 (Turing, sm_75) unless another GPU was asked for with
# -DCMAKE_CUDA_ARCHITECTURES=... This has to come before project().
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
project(cuda_kernels_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS src/*/*.cu src/*/*.cpp)
add_library(labkernels STATIC ${KERNEL_SOURCES})
target_include_directories(labkernels PUBLIC include)
target_link_libraries(labkernels PUBLIC CUDA::cudart)

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE labkernels CUDA::cublas)

add_executable(bench bench/bench_main.cu)
target_link_libraries(bench PRIVATE labkernels CUDA::cublas)

add_executable(profile_kernels bench/profile_main.cu)
target_link_libraries(profile_kernels PRIVATE labkernels)

enable_testing()
add_test(NAME kernels COMMAND test_kernels)
