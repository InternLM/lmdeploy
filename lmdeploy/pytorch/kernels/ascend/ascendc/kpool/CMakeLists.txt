cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(lmdeploy_glm53_kpool_encode LANGUAGES ASC CXX)

add_library(glm53_kpool_encode SHARED kpool_encode.asc)
target_compile_options(glm53_kpool_encode PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
