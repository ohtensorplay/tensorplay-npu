cmake_minimum_required(VERSION 3.16)
project(tp_ascendc CXX C)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set; source the CANN toolkit first")
endif()
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
include($ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

# Fused kernels: one device image per operator, launched from the host below.
ascendc_library(tpk_kernels STATIC
    kernels/prelu_bwd.cpp
    kernels/chunked_fused_ce.cpp
    kernels/mhc_residual.cpp
    kernels/mhc_residual_bf16.cpp
    kernels/rope_kv_cache_bf16.cpp
)

add_library(tp_ascendc SHARED
    host/prelu_bwd.cpp
    host/chunked_fused_ce.cpp
    host/mhc_residual.cpp
    host/mhc_residual_bf16.cpp
    host/rope_kv_cache_bf16.cpp
)
target_link_libraries(tp_ascendc PRIVATE tpk_kernels ascendcl)
# The launch stubs are generated into the build tree, one directory per library.
target_include_directories(tp_ascendc PRIVATE ${CMAKE_BINARY_DIR}/include/tpk_kernels)
add_dependencies(tp_ascendc tpk_kernels)
set_target_properties(tp_ascendc PROPERTIES
                      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../tensorplay_npu/lib)
