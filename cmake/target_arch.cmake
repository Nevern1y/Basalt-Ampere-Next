# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  86 (Ampere, RTX 30-series default; 89 Ada also supported).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
endif()

set(_basalt_first_cc "")
set(_basalt_archs_a "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 86-real / 89-real -> 86 / 89
  if(NOT (_base STREQUAL "86" OR _base STREQUAL "89"))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': this fork builds for sm_86 (Ampere RTX 30-series) and sm_89 (Ada RTX 40-series)")
  endif()
  if(_basalt_first_cc STREQUAL "")
    set(_basalt_first_cc "${_base}")
  endif()
  list(APPEND _basalt_archs_a "${_base}-real")
endforeach()
set(BASALT_CUDA_CC ${_basalt_first_cc})
set(BASALT_CUDA_ARCH_A "${_basalt_first_cc}-real")
set(BASALT_CUDA_ARCHS_A "${_basalt_archs_a}")
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
