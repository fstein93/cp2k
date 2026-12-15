#!-------------------------------------------------------------------------------------------------!
#!   CP2K: A general program to perform molecular dynamics simulations                             !
#!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                  !
#!                                                                                                 !
#!   SPDX-License-Identifier: GPL-2.0-or-later                                                     !
#!-------------------------------------------------------------------------------------------------!

# Find rocFFT with its MPI (distributed transform) interface enabled.
#
# The header is found as <prefix>/include/rocfft/rocfft.h and the library as
# <prefix>/lib/librocfft.so.  The library must have been built with
# ROCFFT_MPI_ENABLE=ON, otherwise rocfft_plan_description_set_comm() fails at
# runtime.  Since the exported symbols are identical in both builds, this is
# checked by linking and running a small probe at configure time that calls
# rocfft_plan_description_set_comm(desc, rocfft_comm_mpi, ...).
#
# Sets: CP2K_ROCFFTMP_INCLUDE_DIRS CP2K_ROCFFTMP_LINK_LIBRARIES
# CP2K_ROCFFTMP_MPI_INTERFACE_WORKS CP2K_ROCFFTMP_FOUND and the imported target
# cp2k::ROCFFTMP::rocfft

include(FindPackageHandleStandardArgs)
include(CheckCSourceRuns)
include(cp2k_utils)

cp2k_set_default_paths(ROCFFTMP "ROCFFTMP")
cp2k_find_libraries(ROCFFTMP "rocfft")
cp2k_include_dirs(ROCFFTMP "rocfft/rocfft.h")

find_package_handle_standard_args(
  rocFFTMP DEFAULT_MSG CP2K_ROCFFTMP_LINK_LIBRARIES CP2K_ROCFFTMP_INCLUDE_DIRS)

if(NOT CP2K_ROCFFTMP_FOUND)
  message(FATAL_ERROR "rocFFT requested, but not found")
endif()

# Verify that the found rocFFT was built with MPI support.  The packaged ROCm
# rocFFT exports rocfft_plan_description_set_comm() as well, but returns
# rocfft_status_invalid_arg_value ("MPI is not enabled") for it, so a runtime
# probe is the only reliable check.
if(CMAKE_CROSSCOMPILING)
  message(
    STATUS
      "rocFFT: cross-compiling, cannot verify that the MPI interface is enabled"
  )
elseif(NOT DEFINED CP2K_ROCFFTMP_MPI_INTERFACE_WORKS)
  set(_rocfftmp_mpi_probe_src
      "
#include <stddef.h>
#include <rocfft/rocfft.h>

int main(void) {
  rocfft_plan_description desc = NULL;
  if (rocfft_plan_description_create(&desc) != rocfft_status_success) {
    return 1;
  }
  /* rocFFT without MPI support rejects this with an error status.  rocFFT with
   * MPI support only records the communicator in the description, so no
   * initialized MPI runtime is needed for this probe. */
  int mpi_comm_placeholder = 0;
  const rocfft_status status = rocfft_plan_description_set_comm(
      desc, rocfft_comm_mpi, (void *)&mpi_comm_placeholder);
  rocfft_plan_description_destroy(desc);
  return (status == rocfft_status_success) ? 0 : 1;
}
")

  # Make the probed library win over any other librocfft.so.0 on the loader path
  # (e.g. the packaged /opt/rocm rocFFT, which has MPI disabled).  DT_RPATH
  # emitted via --disable-new-dtags is searched before LD_LIBRARY_PATH, while
  # DT_RUNPATH would not be.
  set(_rocfftmp_probe_link_options)
  foreach(_rocfftmp_lib IN LISTS CP2K_ROCFFTMP_LINK_LIBRARIES)
    if(IS_ABSOLUTE "${_rocfftmp_lib}")
      get_filename_component(_rocfftmp_lib_dir "${_rocfftmp_lib}" DIRECTORY)
      list(APPEND _rocfftmp_probe_link_options "-Wl,--disable-new-dtags"
           "-Wl,-rpath,${_rocfftmp_lib_dir}")
    endif()
  endforeach()

  set(_rocfftmp_saved_includes "${CMAKE_REQUIRED_INCLUDES}")
  set(_rocfftmp_saved_libraries "${CMAKE_REQUIRED_LIBRARIES}")
  set(_rocfftmp_saved_link_options "${CMAKE_REQUIRED_LINK_OPTIONS}")

  set(CMAKE_REQUIRED_INCLUDES "${CP2K_ROCFFTMP_INCLUDE_DIRS}")
  set(CMAKE_REQUIRED_LIBRARIES "${CP2K_ROCFFTMP_LINK_LIBRARIES}")
  set(CMAKE_REQUIRED_LINK_OPTIONS ${_rocfftmp_probe_link_options})
  check_c_source_runs("${_rocfftmp_mpi_probe_src}"
                      CP2K_ROCFFTMP_MPI_INTERFACE_WORKS)

  set(CMAKE_REQUIRED_INCLUDES "${_rocfftmp_saved_includes}")
  set(CMAKE_REQUIRED_LIBRARIES "${_rocfftmp_saved_libraries}")
  set(CMAKE_REQUIRED_LINK_OPTIONS "${_rocfftmp_saved_link_options}")
  unset(_rocfftmp_saved_includes)
  unset(_rocfftmp_saved_libraries)
  unset(_rocfftmp_saved_link_options)
  unset(_rocfftmp_probe_link_options)
  unset(_rocfftmp_mpi_probe_src)
  unset(_rocfftmp_lib_dir)
  unset(_rocfftmp_lib)
endif()

if(DEFINED CP2K_ROCFFTMP_MPI_INTERFACE_WORKS
   AND NOT CP2K_ROCFFTMP_MPI_INTERFACE_WORKS)
  message(
    FATAL_ERROR
      "rocFFT at ${CP2K_ROCFFTMP_LINK_LIBRARIES} was built without MPI support.\n"
      "The distributed FFT backend requires a rocFFT built with\n"
      "ROCFFT_MPI_ENABLE=ON (and against the same MPI as CP2K).\n"
      "Point CP2K_ROCFFTMP_ROOT at such an installation or delete the\n"
      "CP2K_ROCFFTMP_MPI_INTERFACE_WORKS cache entry to re-run the probe.")
endif()

if(NOT TARGET cp2k::ROCFFTMP::rocfft)
  add_library(cp2k::ROCFFTMP::rocfft INTERFACE IMPORTED)
  set_target_properties(
    cp2k::ROCFFTMP::rocfft
    PROPERTIES INTERFACE_LINK_LIBRARIES
               "${CP2K_ROCFFTMP_LINK_LIBRARIES};hip::host;MPI::MPI_C")
  set_target_properties(
    cp2k::ROCFFTMP::rocfft PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
                                      "${CP2K_ROCFFTMP_INCLUDE_DIRS}")
endif()

mark_as_advanced(CP2K_ROCFFTMP_LINK_LIBRARIES)
mark_as_advanced(CP2K_ROCFFTMP_INCLUDE_DIRS)
mark_as_advanced(CP2K_ROCFFTMP_MPI_INTERFACE_WORKS)
mark_as_advanced(CP2K_ROCFFTMP_FOUND)
