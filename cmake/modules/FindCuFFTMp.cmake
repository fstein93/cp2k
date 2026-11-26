#!-------------------------------------------------------------------------------------------------!
#!   CP2K: A general program to perform molecular dynamics simulations                             !
#!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                  !
#!                                                                                                 !
#!   SPDX-License-Identifier: GPL-2.0-or-later                                                     !
#!-------------------------------------------------------------------------------------------------!

# Find cuFFTMp (the distributed FFT library from the NVIDIA HPC SDK).
#
# The header is found as <prefix>/include/cufftmp/cufftMp.h and the library as
# <prefix>/lib/libcufftMp.so.  cuFFTMp needs the special NVSHMEM build shipped
# as "nvshmem_cufftmp_compat" in the HPC SDK.  It can be located automatically
# relative to CP2K_CUFFTMP_ROOT or given explicitly via
# CP2K_CUFFTMP_NVSHMEM_ROOT.
#
# Sets:
#   CP2K_CUFFTMP_INCLUDE_DIRS
#   CP2K_CUFFTMP_LINK_LIBRARIES
#   CP2K_CUFFTMP_NVSHMEM_INCLUDE_DIRS
#   CP2K_CUFFTMP_NVSHMEM_LINK_LIBRARIES
#   CP2K_CUFFTMP_FOUND
# and the imported target cp2k::CUFFTMP::cufftmp

include(FindPackageHandleStandardArgs)
include(cp2k_utils)

cp2k_set_default_paths(CUFFTMP "CUFFTMP")
cp2k_find_libraries(CUFFTMP "cufftMp")
cp2k_include_dirs(CUFFTMP "cufftmp/cufftMp.h")

# Locate the cuFFTMp compatible NVSHMEM build.
if(NOT CP2K_CUFFTMP_NVSHMEM_ROOT AND CP2K_CUFFTMP_ROOT)
  # CP2K_CUFFTMP_ROOT normally points to
  # .../hpc_sdk/Linux_x86_64/<ver>/math_libs/<cuda>/targets/x86_64-linux
  file(
    GLOB
    _nvshmem_candidates
    "${CP2K_CUFFTMP_ROOT}/../../../../comm_libs/*/nvshmem_cufftmp_compat"
    "${CP2K_CUFFTMP_ROOT}/../../../../REDIST/comm_libs/*/nvshmem_cufftmp_compat"
    "${CP2K_CUFFTMP_ROOT}/../../comm_libs/*/nvshmem_cufftmp_compat")
  foreach(_candidate ${_nvshmem_candidates})
    if(EXISTS "${_candidate}/lib/libnvshmem_host.so"
       AND EXISTS "${_candidate}/include/nvshmem.h")
      set(CP2K_CUFFTMP_NVSHMEM_ROOT "${_candidate}")
      break()
    endif()
  endforeach()
endif()

if(CP2K_CUFFTMP_NVSHMEM_ROOT)
  set(CP2K_CUFFTMP_NVSHMEM_ROOT
      "${CP2K_CUFFTMP_NVSHMEM_ROOT}"
      CACHE PATH "Location of the NVSHMEM build compatible with cuFFTMp")
  cp2k_find_libraries(CUFFTMP_NVSHMEM "nvshmem_host")
  cp2k_include_dirs(CUFFTMP_NVSHMEM "nvshmem.h")
endif()

find_package_handle_standard_args(
  CuFFTMp
  DEFAULT_MSG
  CP2K_CUFFTMP_LINK_LIBRARIES
  CP2K_CUFFTMP_INCLUDE_DIRS
  CP2K_CUFFTMP_NVSHMEM_LINK_LIBRARIES
  CP2K_CUFFTMP_NVSHMEM_INCLUDE_DIRS)

if(NOT CP2K_CUFFTMP_FOUND)
  message(FATAL_ERROR "cuFFTMp requested, but not found")
endif()

if(NOT TARGET cp2k::CUFFTMP::cufftmp)
  add_library(cp2k::CUFFTMP::cufftmp INTERFACE IMPORTED)
  set_target_properties(
    cp2k::CUFFTMP::cufftmp
    PROPERTIES INTERFACE_LINK_LIBRARIES
               "${CP2K_CUFFTMP_LINK_LIBRARIES};${CP2K_CUFFTMP_NVSHMEM_LINK_LIBRARIES};CUDA::cudart;MPI::MPI_C"
  )
  set_target_properties(
    cp2k::CUFFTMP::cufftmp
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
               "${CP2K_CUFFTMP_INCLUDE_DIRS};${CP2K_CUFFTMP_NVSHMEM_INCLUDE_DIRS}"
  )
endif()

mark_as_advanced(CP2K_CUFFTMP_LINK_LIBRARIES)
mark_as_advanced(CP2K_CUFFTMP_INCLUDE_DIRS)
mark_as_advanced(CP2K_CUFFTMP_NVSHMEM_LINK_LIBRARIES)
mark_as_advanced(CP2K_CUFFTMP_NVSHMEM_INCLUDE_DIRS)
mark_as_advanced(CP2K_CUFFTMP_FOUND)
