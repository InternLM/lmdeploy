# Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.25)

add_library(ban_bad_words STATIC ban_bad_words.cu)
set_property(TARGET ban_bad_words PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET ban_bad_words PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(stop_criteria STATIC stop_criteria_kernels.cu)
set_property(TARGET stop_criteria PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET stop_criteria PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(activation_kernels STATIC activation_kernels.cu)
set_property(TARGET activation_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET activation_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(activation STATIC activation.cu)
set_property(TARGET activation PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET activation PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)

add_library(quantization_kernels STATIC quantization.cu)
set_property(TARGET quantization_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET quantization_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

if (BUILD_TEST)
add_executable(test_quantization test_quantization.cc gemm/test/test_utils.cu)
target_link_libraries(test_quantization PRIVATE quantization_kernels core)
endif ()

add_library(cross_entropy_kernels STATIC cross_entropy_kernels.cu)
set_property(TARGET cross_entropy_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET cross_entropy_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

if (BUILD_TEST)
add_executable(test_cross_entropy test_cross_entropy.cu)
set_property(TARGET test_cross_entropy PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(test_cross_entropy PRIVATE cross_entropy_kernels core)
endif ()

add_library(unfused_attention_kernels STATIC unfused_attention_kernels.cu)
set_property(TARGET unfused_attention_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET unfused_attention_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(decoding_kernels STATIC decoding_kernels.cu)
set_property(TARGET decoding_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET decoding_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(gpt_kernels STATIC gpt_kernels.cu)
set_property(TARGET gpt_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET gpt_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(sampling_topk_kernels STATIC sampling_topk_kernels.cu)
set_property(TARGET sampling_topk_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET sampling_topk_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(sampling_topp_kernels STATIC sampling_topp_kernels.cu)
set_property(TARGET sampling_topp_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET sampling_topp_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(sampling_penalty_kernels STATIC sampling_penalty_kernels.cu)
set_property(TARGET sampling_penalty_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET sampling_penalty_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(sampling_kernels STATIC sampling_kernels.cu)
set_property(TARGET sampling_kernels PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET sampling_kernels PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_library(speculative_sampling_kernels STATIC
    speculative_sampling_kernels.cu)
set_property(TARGET speculative_sampling_kernels
    PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET speculative_sampling_kernels
    PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(speculative_sampling_kernels PRIVATE
    core
    CUDA::curand)

add_library(draft_carry_kernels STATIC
    draft_carry_kernels.cu)
set_property(TARGET draft_carry_kernels
    PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET draft_carry_kernels
    PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(draft_carry_kernels PRIVATE
    core)

add_library(dflash2_kernels STATIC
    dflash2/dflash2_kernels.cu
    block_attn/block_attn.cu)
set_property(TARGET dflash2_kernels
    PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET dflash2_kernels
    PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(dflash2_kernels PRIVATE
    core)

add_library(speculative_sequence_kernels STATIC
    speculative_sequence_kernels.cu)
set_property(TARGET speculative_sequence_kernels
    PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET speculative_sequence_kernels
    PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(speculative_sequence_kernels PRIVATE
    core)

add_library(apply_token_bitmask_inplace_cuda STATIC apply_token_bitmask_inplace_cuda.cu)
set_property(TARGET apply_token_bitmask_inplace_cuda PROPERTY POSITION_INDEPENDENT_CODE  ON)
set_property(TARGET apply_token_bitmask_inplace_cuda PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS  ON)

add_subdirectory(attention)
add_subdirectory(gemm)
add_subdirectory(norm)
add_subdirectory(copy)
add_subdirectory(linear_attn)
