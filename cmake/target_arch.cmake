# cmake/target_arch.cmake - the CPU architecture and GPU compute capabilities of this build.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_ARCHS_A  SASS targets for kernels that do not ship PTX.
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

set(BASALT_CUDA_ARCHS_A "")
set(_basalt_caps "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _a MATCHES "^(86|89)(-real)?$")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': use 86, 89 or 86;89 (optional -real; virtual-only builds are unsupported)")
  endif()
  list(APPEND _basalt_caps "${CMAKE_MATCH_1}")
  list(APPEND BASALT_CUDA_ARCHS_A "${CMAKE_MATCH_1}-real")
endforeach()
list(REMOVE_DUPLICATES BASALT_CUDA_ARCHS_A)
list(REMOVE_DUPLICATES _basalt_caps)
list(JOIN _basalt_caps "," _basalt_arch_list)
add_compile_definitions(BASALT_CUDA_ARCHS="${_basalt_arch_list}")
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
