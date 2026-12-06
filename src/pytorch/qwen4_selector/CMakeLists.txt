# Copyright (c) OpenMMLab. All rights reserved.
cmake_minimum_required(VERSION 3.22)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(lmdeploy_qwen4_selector LANGUAGES NONE)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    return()
  endif()
  enable_language(CUDA)
endif()

find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.0")
  return()
endif()
find_path(QWEN4_CUB_INCLUDE cub/block/block_scan.cuh
  PATHS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl NO_DEFAULT_PATH)
if(NOT QWEN4_CUB_INCLUDE)
  return()
endif()

add_library(lmdeploy_qwen4_sampled_topk MODULE qwen4_sampled_topk.cu)
set_target_properties(lmdeploy_qwen4_sampled_topk PROPERTIES
  CUDA_ARCHITECTURES 90-real
  CUDA_RUNTIME_LIBRARY Static
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
target_include_directories(lmdeploy_qwen4_sampled_topk PRIVATE "${QWEN4_CUB_INCLUDE}")
target_compile_options(lmdeploy_qwen4_sampled_topk PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>)
target_link_options(lmdeploy_qwen4_sampled_topk PRIVATE "LINKER:--version-script,${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
install(TARGETS lmdeploy_qwen4_sampled_topk LIBRARY DESTINATION lib)
install(FILES NOTICE DESTINATION lib RENAME lmdeploy_qwen4_selector.NOTICE)
