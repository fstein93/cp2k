/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_lib.h"
#include "../offload/offload_runtime.h"
#include "fft_lib_cufftmp_mpi.h"
#include "fft_lib_fftw.h"
#include "fft_timer.h"
#include "fft_utils.h"
#include "gpu/fft_gpu.h"

#include "../base/cp_assert.h"
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
const int fft_lib_default = FFT_LIB_GPU;
#elif defined(__FFTW3)
const int fft_lib_default = FFT_LIB_FFTW;
#else
#error "The FFT backend needs at least the FFTW3 backend."
const int fft_lib_default = -1; // No backend available
#endif
fft_lib fft_lib_choice = fft_lib_default;
bool fft_lib_initialized = false;

// The GPU backend uses cuFFTMp for the distributed transforms when an MPI
// backend is requested (analogous to the FFTW-MPI backend).  Local and serial
// transforms always run on the GPU.  Without an MPI backend the distributed
// transforms are performed by the device-resident GPU driver instead.
bool fft_lib_use_cufftmp = false;
static bool fft_lib_cufftmp_initialized = false;

double complex *buffer_1 = NULL;
double complex *buffer_2 = NULL;
int buffer_size = -1;
// Capacity of the host-side buffers (may exceed buffer_size when they were
// grown for host staging without touching the device buffers).
int host_buffer_size = -1;

/*******************************************************************************
 * \brief Start an FFT timer from a printf-style label.
 ******************************************************************************/
static int fft_timer_start(const char *format, ...) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  va_list arguments;
  va_start(arguments, format);
  vsnprintf(routine_name, sizeof(routine_name), format, arguments);
  va_end(arguments);
  return fft_start_timer(routine_name);
}

/*******************************************************************************
 * \brief Forward a void FFT call to the selected backend.
 ******************************************************************************/
#define FFT_DISPATCH_VOID(gpu_call, fftw_call)                                 \
  do {                                                                         \
    switch (fft_lib_choice) {                                                  \
    case FFT_LIB_GPU:                                                          \
      if (fft_lib_use_cufftmp) {                                               \
        fftw_call;                                                             \
      } else {                                                                 \
        gpu_call;                                                              \
      }                                                                        \
      break;                                                                   \
    case FFT_LIB_FFTW:                                                         \
      fftw_call;                                                               \
      break;                                                                   \
    default:                                                                   \
      cp_assert(0 && "Unknown FFT library.");                                  \
    }                                                                          \
  } while (0)

/*******************************************************************************
 * \brief Initialize the accelerated FFT library.
 * \author Frederick Stein
 ******************************************************************************/
int fft_init_acc_lib() {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  fft_gpu_init();
  return 0;
#else
  return 1;
#endif
}

/*******************************************************************************
 * \brief Initialize the FFT library (if not done externally).
 * \param lib FFT backend to use.
 * \param fftw_planning_flag FFTW planning mode.
 * \param use_guru_interface Whether the FFTW Guru interface may be used.
 * \param wisdom_file Path to the FFTW wisdom file.
 * \author Frederick Stein
 ******************************************************************************/
int fft_init_lib(const fft_lib lib, const int fftw_planning_flag,
                 const bool use_fft_mpi, const bool use_guru_interface,
                 const char *wisdom_file) {
  if (fft_lib_initialized) {
    return 0;
  }
  fft_lib_initialized = true;
  if (lib != FFT_LIB_DEFAULT)
    fft_lib_choice = lib;
  int status = 1;
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    status = fft_fftw_init_lib(fftw_planning_flag, use_fft_mpi,
                               use_guru_interface, wisdom_file);
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
    // Distributed FFTs always use the GPU backend, so it must be initialized
    // even when FFTW3 is selected for the local FFTs.
    if (status == 0) {
      status = fft_init_acc_lib();
    }
#endif
    break;
  case FFT_LIB_GPU:
#if defined(__CUFFTMP) && defined(__parallel) && defined(__FFTW3)
    // cuFFTMp is the distributed FFT backend of the GPU backend.  It is only
    // engaged when an MPI backend is requested, analogous to FFTW-MPI.  The
    // local transforms still use FFTW plans on host buffers, which is how the
    // cuFFTMp wrapper distributes and gathers its data.
    fft_lib_use_cufftmp = use_fft_mpi;
#else
    (void)use_fft_mpi;
    fft_lib_use_cufftmp = false;
#endif
    if (fft_lib_use_cufftmp) {
      status = fft_fftw_init_lib(fftw_planning_flag, true, use_guru_interface,
                                 wisdom_file);
      if (status == 0) {
        status = fft_cufftmp_mpi_init_lib();
      }
      if (status == 0) {
        fft_lib_cufftmp_initialized = true;
      }
    } else {
      status = 0;
    }
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
    // Local and serial transforms always use the GPU implementation.
    if (status == 0) {
      status = fft_init_acc_lib();
    }
#else
    // The GPU backend was requested but this build has no offload support.
    // Fail gracefully so callers (e.g. library tests) can skip it.
    (void)status;
    status = 1;
#endif
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  if (status == 0) {
    fft_allocate_complex(1, &buffer_1);
    fft_allocate_complex(1, &buffer_2);
    buffer_size = 1;
    host_buffer_size = 1;
  } else {
    fft_finalize_lib(NULL);
    return status;
  }
  fft_init_timer();
  return status;
}

/*******************************************************************************
 * \brief Finalize the accelerated FFT library.
 * \author Frederick Stein
 ******************************************************************************/
void fft_finalize_acc_lib() {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  fft_gpu_finalize();
#endif
}

/*******************************************************************************
 * \brief Finalize the FFT library (if not done externally).
 * \param wisdom_file Path to the FFTW wisdom file.
 * \author Frederick Stein
 ******************************************************************************/
void fft_finalize_lib(const char *wisdom_file) {
  if (buffer_1 != NULL)
    fft_free_complex(buffer_1);
  if (buffer_2 != NULL)
    fft_free_complex(buffer_2);
  buffer_1 = NULL;
  buffer_2 = NULL;
  buffer_size = -1;
  host_buffer_size = -1;
  if (fft_lib_choice == FFT_LIB_GPU && fft_lib_cufftmp_initialized) {
    fft_cufftmp_mpi_finalize_lib();
  }
  fft_fftw_finalize_lib(wisdom_file);
  fft_finalize_acc_lib();
  fft_lib_use_cufftmp = false;
  fft_lib_cufftmp_initialized = false;
  fft_lib_initialized = false;
}

bool fft_lib_cufftmp_supported(const int npts_global[3], int P) {
#if defined(__CUFFTMP) && defined(__parallel)
  for (int d = 0; d < 3; d++) {
    if (npts_global[d] > 0 && P > npts_global[d])
      return false;
    if (npts_global[d] > 0 && P > npts_global[d] / 2 + 1)
      return false;
  }
  return true;
#else
  (void)npts_global;
  (void)P;
  return false;
#endif
}

/*******************************************************************************
 * \brief Get the default library (GPU if offloading was enabled, else FFTW3).
 * \author Frederick Stein
 ******************************************************************************/
int fft_lib_default_library() { return fft_lib_default; }

/*******************************************************************************
 * \brief Whether a compound MPI implementation is available.
 * \author Frederick Stein
 ******************************************************************************/
int fft_lib_backend_in_use() { return fft_lib_choice; }

/*******************************************************************************
 * \brief Inquire the availability of a compound MPI implementation.
 * \author Frederick Stein
 ******************************************************************************/
bool fft_lib_use_mpi() {
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    return fft_fftw_lib_use_mpi();
  case FFT_LIB_GPU:
    return fft_lib_use_cufftmp;
  default:
    cp_assert(0 && "Unknown FFT library.");
    return false;
  }
}

bool fft_lib_uses_cufftmp() { return fft_lib_use_cufftmp; }

/*******************************************************************************
 * \brief Whether the device-resident GPU driver is the active FFT driver.
 * \author Frederick Stein
 ******************************************************************************/
bool fft_lib_use_gpu_driver() { return fft_lib_choice == FFT_LIB_GPU; }

/*******************************************************************************
 * \brief Inquire the availability of the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
bool fft_lib_has_guru_interface() {
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    return fft_fftw_lib_has_guru_interface();
  case FFT_LIB_GPU:
    return fft_lib_use_cufftmp ? fft_fftw_lib_has_guru_interface() : false;
  default:
    cp_assert(0 && "Unknown FFT library.");
    return false;
  }
}

/*******************************************************************************
 * \brief Ensure that buffers have a required size (in units of complex numbers)
 * \author Frederick Stein
 ******************************************************************************/
void ensure_buffer_size(const int size) {
  if (buffer_size < size) {
    if (buffer_1 != NULL) {
      fft_free_complex(buffer_1);
    }
    if (buffer_2 != NULL) {
      fft_free_complex(buffer_2);
    }
    buffer_1 = NULL;
    buffer_2 = NULL;
    fft_allocate_complex(size, &buffer_1);
    fft_allocate_complex(size, &buffer_2);
    buffer_size = size;
    host_buffer_size = size;
  }
  if (fft_lib_choice == FFT_LIB_GPU) {
    fft_gpu_ensure_buffer_size(size);
  }
}

/*******************************************************************************
 * \brief Get the first internal buffer
 * \author Frederick Stein
 ******************************************************************************/
/*******************************************************************************
 * \brief Ensure that the host-side buffers have a required size without
 *        touching the device buffers (used for host staging).
 * \author Frederick Stein
 ******************************************************************************/
void ensure_host_buffer_size(const int size) {
  if (host_buffer_size < size) {
    if (buffer_1 != NULL)
      fft_free_complex(buffer_1);
    if (buffer_2 != NULL)
      fft_free_complex(buffer_2);
    buffer_1 = NULL;
    buffer_2 = NULL;
    fft_allocate_complex(size, &buffer_1);
    fft_allocate_complex(size, &buffer_2);
    host_buffer_size = size;
  }
}

double complex *get_buffer_1() { return buffer_1; }

/*******************************************************************************
 * \brief Get the second internal buffer
 * \author Frederick Stein
 ******************************************************************************/
double complex *get_buffer_2() { return buffer_2; }

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_allocate_double(const int length, double **buffer) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    fft_fftw_allocate_double(length, buffer);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    fft_gpu_allocate_double(length, buffer);
  } else {
    cp_assert(0 && "Unknown FFT library.");
  }
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_allocate_complex(const int length, double complex **buffer) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    fft_fftw_allocate_complex(imax(1, length), buffer);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    fft_gpu_allocate_complex(imax(1, length), buffer);
  } else {
    cp_assert(0 && "Unknown FFT library.");
  }
}

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_free_double(double *buffer) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    fft_fftw_free_double(buffer);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    fft_gpu_free_double(buffer);
  } else {
    cp_assert(0 && "Unknown FFT library.");
  }
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
/*******************************************************************************
 * \brief Allocate an integer index buffer using the active backend's host
 *        allocator.
 * \author Frederick Stein
 ******************************************************************************/
void *fft_lib_allocate_int(const size_t size) {
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
#if defined(__FFTW3)
    return fftw_malloc(size);
#else
    cp_assert(0 && "FFTW backend not available.");
    return NULL;
#endif
  case FFT_LIB_GPU:
    // These integer index buffers are staged to the device by the GPU code;
    // keep them in pageable host memory (pinned memory is not beneficial here
    // and is incompatible with the mixed host/GPU access pattern).
    return malloc(size);
  default:
    cp_assert(0 && "Unknown FFT library.");
    return NULL;
  }
}

/*******************************************************************************
 * \brief Allocate a zero-initialized integer index buffer.
 * \author Frederick Stein
 ******************************************************************************/
void *fft_lib_allocate_int_zeroed(const size_t size) {
  void *ptr = fft_lib_allocate_int(size);
  memset(ptr, 0, size);
  return ptr;
}

/*******************************************************************************
 * \brief Free an integer index buffer allocated with fft_lib_allocate_int.
 * \author Frederick Stein
 ******************************************************************************/
void fft_lib_free_int(void *ptr) {
  if (ptr == NULL)
    return;
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
#if defined(__FFTW3)
    fftw_free(ptr);
    break;
#else
    cp_assert(0 && "FFTW backend not available.");
    break;
#endif
  case FFT_LIB_GPU:
    free(ptr);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
}

void fft_free_complex(double complex *buffer) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    fft_fftw_free_complex(buffer);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    fft_gpu_free_complex(buffer);
  } else {
    cp_assert(0 && "Unknown FFT library.");
  }
}

/*******************************************************************************
 * \brief Register a local 1D C2C FFT.
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_local(const bool dir, const int fft_size,
                           const int number_of_ffts, const bool transpose_in,
                           const bool transpose_out,
                           const int leading_dimension_in,
                           const int leading_dimension_out,
                           double complex *grid_in, double complex *grid_out) {
  const int handle = fft_timer_start("register_1d_local");
  const int handle2 = fft_timer_start(
      "register_1d_l_%s_%s_%i_%i", dir ? "fw" : "bw",
      grid_in == grid_out ? "i" : "o", fft_size, number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_1d_local(dir, fft_size, number_of_ffts, transpose_in,
                                 transpose_out, leading_dimension_in,
                                 leading_dimension_out, grid_in, grid_out)), (fft_fftw_register_1d_local(dir, fft_size, number_of_ffts, transpose_in,
                                  transpose_out, leading_dimension_in,
                                  leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 1D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_r2c_local(const int fft_size, const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               const int leading_dimension_in,
                               const int leading_dimension_out, double *grid_in,
                               double complex *grid_out) {
  const int handle = fft_timer_start("register_1d_r2c_local");
  const int handle2 = fft_timer_start("register_1d_r2c_l_%s_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size, number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_1d_r2c_local(fft_size, number_of_ffts, transpose_in,
                                     transpose_out, leading_dimension_in,
                                     leading_dimension_out, grid_in, grid_out)), (fft_fftw_register_1d_r2c_local(
          fft_size, number_of_ffts, transpose_in, transpose_out,
          leading_dimension_in, leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 1D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_c2r_local(const int fft_size, const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               const int leading_dimension_in,
                               const int leading_dimension_out,
                               double complex *grid_in, double *grid_out) {
  const int handle = fft_timer_start("register_1d_c2r_local");
  const int handle2 = fft_timer_start("register_1d_c2r_l_%s_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size, number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_1d_c2r_local(fft_size, number_of_ffts, transpose_in,
                                     transpose_out, leading_dimension_in,
                                     leading_dimension_out, grid_in, grid_out)), (fft_fftw_register_1d_c2r_local(
          fft_size, number_of_ffts, transpose_in, transpose_out,
          leading_dimension_in, leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 2D FFT.
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_local(const bool dir, const int fft_size[2],
                           const int number_of_ffts, const bool transpose_in,
                           const bool transpose_out, double complex *grid_in,
                           double complex *grid_out) {
  const int handle = fft_timer_start("register_2d_local");
  const int handle2 =
      fft_timer_start("register_2d_l_%s_%s_%i_%i_%i", dir ? "fw" : "bw",
                      grid_in == grid_out ? "i" : "o", fft_size[0], fft_size[1],
                      number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_2d_local(dir, fft_size, number_of_ffts, transpose_in,
                                 transpose_out, grid_in, grid_out)), (fft_fftw_register_2d_local(dir, fft_size, number_of_ffts, transpose_in,
                                  transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 2D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_r2c_local(const int fft_size[2], const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out, double *grid_in,
                               double complex *grid_out) {
  const int handle = fft_timer_start("register_2d_r2c_local");
  const int handle2 = fft_timer_start("register_2d_r2c_l_%s_%i_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_2d_r2c_local(true, fft_size, number_of_ffts,
                                     transpose_in, transpose_out,
                                     grid_in == (double *)grid_out)), (fft_fftw_register_2d_r2c_local(fft_size, number_of_ffts, transpose_in,
                                      transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 2D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_c2r_local(const int fft_size[2], const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in, double *grid_out) {
  const int handle = fft_timer_start("register_2d_c2r_local");
  const int handle2 = fft_timer_start("register_2d_c2r_l_%s_%i_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_register_2d_r2c_local(false, fft_size, number_of_ffts,
                                     transpose_in, transpose_out,
                                     grid_in == (double complex *)grid_out)), (fft_fftw_register_2d_c2r_local(fft_size, number_of_ffts, transpose_in,
                                      transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 3D FFT.
 * \note fft_3d_bw_local(grid_gs, grid_rs, n) is the reverse to
 * fft_3d_rw_local(grid_rs, grid_gs, n) (ignoring normalization).
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_local(const bool dir, const int fft_size[3],
                           const int number_of_ffts, const bool transpose_in,
                           const bool transpose_out, double complex *grid_in,
                           double complex *grid_out) {
  const int handle = fft_timer_start("register_3d_local");
  const int handle2 = fft_timer_start(
      "register_3d_l_%s_%s_%i_%i_%i", dir ? "fw" : "bw",
      grid_in == grid_out ? "i" : "o", fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_register_3d_local(dir, fft_size, number_of_ffts, transpose_in,
                                 transpose_out, grid_in, grid_out)), (fft_fftw_register_3d_local(dir, fft_size, number_of_ffts, transpose_in,
                                  transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 3D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_local(const int fft_size[3], const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out, double *grid_in,
                               double complex *grid_out) {
  const int handle = fft_timer_start("register_3d_r2c_local");
  const int handle2 = fft_timer_start("register_3d_r2c_l_%s_%i_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_register_3d_r2c_local(
          true, fft_size, grid_in == (double *)grid_out, number_of_ffts,
          transpose_in, transpose_out)), (fft_fftw_register_3d_r2c_local(fft_size, number_of_ffts, transpose_in,
                                      transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local 3D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_c2r_local(const int fft_size[3], const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in, double *grid_out) {
  const int handle = fft_timer_start("register_3d_c2r_local");
  const int handle2 = fft_timer_start("register_3d_c2r_l_%s_%i_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_register_3d_r2c_local(
          false, fft_size, grid_in == (double complex *)grid_out,
          number_of_ffts, transpose_in, transpose_out)), (fft_fftw_register_3d_c2r_local(fft_size, number_of_ffts, transpose_in,
                                      transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local C2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_guru(const bool dir, const int rank, const fft_iodim *dims,
                       int howmany_rank, const fft_iodim *howmany_dims,
                       const int number_of_threads, double complex *grid_in,
                       double complex *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru_%s_%s_%i_%i",
           dir ? "fw" : "bw", grid_in == grid_out ? "i" : "o", rank,
           howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_guru(dir, rank, dims, howmany_rank, howmany_dims,
                           number_of_threads, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_register_guru(dir, rank, dims, howmany_rank, howmany_dims,
                           number_of_threads, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local forward R2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_guru_r2c(int rank, const fft_iodim *dims, int howmany_rank,
                           const fft_iodim *howmany_dims,
                           const int number_of_threads, double *grid_in,
                           double complex *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru_r2c");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru_r2c_%s_%i_%i",
           grid_in == (double *)grid_out ? "i" : "o", rank, howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_r2c_guru(rank, dims, howmany_rank, howmany_dims,
                               number_of_threads, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_register_r2c_guru(rank, dims, howmany_rank, howmany_dims,
                               number_of_threads, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a local backwards R2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_guru_c2r(int rank, const fft_iodim *dims, int howmany_rank,
                           const fft_iodim *howmany_dims,
                           const int number_of_threads, double complex *grid_in,
                           double *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru_c2r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_guru_c2r_%s_%i_%i",
           (double *)grid_in == grid_out ? "i" : "o", rank, howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_c2r_guru(rank, dims, howmany_rank, howmany_dims,
                               number_of_threads, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_register_c2r_guru(rank, dims, howmany_rank, howmany_dims,
                               number_of_threads, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 2D FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_distributed(const bool dir, const int npts_global[2],
                                 const int number_of_ffts,
                                 const cp_mpi_comm_t comm,
                                 double complex *restrict grid_in,
                                 double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_2d_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_2d_distr_%s_%i_%i_%i",
           dir ? "fw" : "bw", npts_global[0], npts_global[1], number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_2d_distributed(dir, npts_global, number_of_ffts, comm,
                                     grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_2d_distributed(dir, npts_global, number_of_ffts, comm,
                                        grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 2D R2C FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_r2c_distributed(const int npts_global[2],
                                     const int number_of_ffts,
                                     const cp_mpi_comm_t comm,
                                     double *restrict grid_in,
                                     double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_2d_r2c_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH,
           "register_2d_r2c_distr_%i_%i_%i", npts_global[0], npts_global[1],
           number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_2d_r2c_distributed(npts_global, number_of_ffts, comm,
                                         grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_2d_r2c_distributed(npts_global, number_of_ffts, comm,
                                            grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 2D C2R FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_c2r_distributed(const int npts_global[2],
                                     const int number_of_ffts,
                                     const cp_mpi_comm_t comm,
                                     double complex *restrict grid_in,
                                     double *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_2d_c2r_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH,
           "register_2d_c2r_distr_%i_%i_%i", npts_global[0], npts_global[1],
           number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_2d_c2r_distributed(npts_global, number_of_ffts, comm,
                                         grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_2d_c2r_distributed(npts_global, number_of_ffts, comm,
                                            grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 3D FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_distributed(const bool dir, const int npts_global[3],
                                 const cp_mpi_comm_t comm,
                                 double complex *restrict grid_in,
                                 double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_3d_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_3d_distr_%s_%i_%i_%i",
           dir ? "fw" : "bw", npts_global[0], npts_global[1], npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_3d_distributed(dir, npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_3d_distributed(dir, npts_global, comm, grid_in,
                                        grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_distributed(const int npts_global[3],
                                     const cp_mpi_comm_t comm,
                                     double *restrict grid_in,
                                     double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_3d_r2c_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH,
           "register_3d_r2c_distr_%i_%i_%i", npts_global[0], npts_global[1],
           npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_3d_r2c_distributed(npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_3d_r2c_distributed(npts_global, comm, grid_in,
                                            grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Register a distributed 3D C2R FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_c2r_distributed(const int npts_global[3],
                                     const cp_mpi_comm_t comm,
                                     double complex *restrict grid_in,
                                     double *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "register_3d_c2r_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH,
           "register_3d_c2r_distr_%i_%i_%i", npts_global[0], npts_global[1],
           npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_register_3d_c2r_distributed(npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_register_3d_c2r_distributed(npts_global, comm, grid_in,
                                            grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 1D FFT.
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_local(const bool dir, const int fft_size, const int number_of_ffts,
                  const bool transpose_in, const bool transpose_out,
                  const int leading_dimension_in,
                  const int leading_dimension_out, double complex *grid_in,
                  double complex *grid_out) {
  const int handle = fft_timer_start("1d_local");
  const int handle2 = fft_timer_start("1d_l_%s_%s_%i_%i", dir ? "fw" : "bw",
                                      grid_in == grid_out ? "i" : "o", fft_size,
                                      number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_1d_local(dir, fft_size, number_of_ffts, transpose_in,
                        transpose_out, leading_dimension_in,
                        leading_dimension_out, grid_in, grid_out)), (fft_fftw_1d_local(dir, fft_size, number_of_ffts, transpose_in,
                         transpose_out, leading_dimension_in,
                         leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 1D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_r2c_local(const int fft_size, const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      const int leading_dimension_in,
                      const int leading_dimension_out, double *grid_in,
                      double complex *grid_out) {
  const int handle = fft_timer_start("1d_r2c_local");
  const int handle2 = fft_timer_start("1d_r2c_l_%s_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size, number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_1d_r2c_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, leading_dimension_in,
                            leading_dimension_out, grid_in, grid_out)), (fft_fftw_1d_r2c_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, leading_dimension_in,
                             leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 1D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_c2r_local(const int fft_size, const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      const int leading_dimension_in,
                      const int leading_dimension_out, double complex *grid_in,
                      double *grid_out) {
  const int handle = fft_timer_start("1d_c2r_local");
  const int handle2 = fft_timer_start("1d_c2r_l_%s_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size, number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_1d_c2r_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, leading_dimension_in,
                            leading_dimension_out, grid_in, grid_out)), (fft_fftw_1d_c2r_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, leading_dimension_in,
                             leading_dimension_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 2D FFT.
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_local(const bool dir, const int fft_size[2],
                  const int number_of_ffts, const bool transpose_in,
                  const bool transpose_out, double complex *grid_in,
                  double complex *grid_out) {
  const int handle = fft_timer_start("2d_local");
  const int handle2 = fft_timer_start("2d_l_%s_%s_%i_%i_%i", dir ? "fw" : "bw",
                                      grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_2d_local(dir, fft_size, number_of_ffts, transpose_in,
                        transpose_out, grid_in, grid_out)), (fft_fftw_2d_local(dir, fft_size, number_of_ffts, transpose_in,
                         transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 2D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_r2c_local(const int fft_size[2], const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      double *grid_in, double complex *grid_out) {
  const int handle = fft_timer_start("2d_r2c_local");
  const int handle2 = fft_timer_start("2d_r2c_l_%s_%i_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_2d_r2c_local((const double *)grid_in, (double *)grid_out, true,
                            fft_size, number_of_ffts, transpose_in,
                            transpose_out)), (fft_fftw_2d_r2c_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 2D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_c2r_local(const int fft_size[2], const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      double complex *grid_in, double *grid_out) {
  const int handle = fft_timer_start("2d_c2r_local");
  const int handle2 = fft_timer_start("2d_c2r_l_%s_%i_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], number_of_ffts);
  FFT_DISPATCH_VOID((fft_gpu_2d_r2c_local((const double *)grid_in, (double *)grid_out, false,
                            fft_size, number_of_ffts, transpose_in,
                            transpose_out)), (fft_fftw_2d_c2r_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 3D FFT.
 * \param dir FFT direction (forward or backward).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_local(const bool dir, const int fft_size[3],
                  const int number_of_ffts, const bool transpose_in,
                  const bool transpose_out, double complex *grid_in,
                  double complex *grid_out) {
  const int handle = fft_timer_start("3d_local");
  const int handle2 = fft_timer_start("3d_l_%s_%s_%i_%i_%i", dir ? "fw" : "bw",
                                      grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_3d_local(dir, fft_size, number_of_ffts, transpose_in,
                        transpose_out, grid_in, grid_out)), (fft_fftw_3d_local(dir, fft_size, number_of_ffts, transpose_in,
                         transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 3D R2C FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_r2c_local(const int fft_size[3], const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      double *grid_in, double complex *grid_out) {
  const int handle = fft_timer_start("3d_r2c_local");
  const int handle2 = fft_timer_start("3d_r2c_l_%s_%i_%i_%i",
                                      grid_in == (double *)grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_3d_r2c_local((const double *)grid_in, (double *)grid_out, true,
                            fft_size, number_of_ffts, transpose_in,
                            transpose_out)), (fft_fftw_3d_r2c_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local 3D C2R FFT.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_c2r_local(const int fft_size[3], const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      double complex *grid_in, double *grid_out) {
  const int handle = fft_timer_start("3d_c2r_local");
  const int handle2 = fft_timer_start("3d_c2r_l_%s_%i_%i_%i",
                                      (double *)grid_in == grid_out ? "i" : "o",
                                      fft_size[0], fft_size[1], fft_size[2]);
  FFT_DISPATCH_VOID((fft_gpu_3d_r2c_local((const double *)grid_in, (double *)grid_out, false,
                            fft_size, number_of_ffts, transpose_in,
                            transpose_out)), (fft_fftw_3d_c2r_local(fft_size, number_of_ffts, transpose_in,
                             transpose_out, grid_in, grid_out)));
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local C2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_guru(const bool dir, int rank, const fft_iodim *dims, int howmany_rank,
              const fft_iodim *howmany_dims, const int number_of_threads,
              double complex *grid_in, double complex *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru_%s_%s_%i_%i",
           dir ? "fw" : "bw", grid_in == grid_out ? "i" : "o", rank,
           howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_guru(dir, rank, dims, howmany_rank, howmany_dims,
                  number_of_threads, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_guru(dir, rank, dims, howmany_rank, howmany_dims,
                  number_of_threads, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local forward R2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_guru_r2c(int rank, const fft_iodim *dims, int howmany_rank,
                  const fft_iodim *howmany_dims, const int number_of_threads,
                  double *grid_in, double complex *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru_r2c");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru_r2c_%s_%i_%i",
           grid_in == (double *)grid_out ? "i" : "o", rank, howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_guru_r2c(rank, dims, howmany_rank, howmany_dims, number_of_threads,
                      grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_guru_r2c(rank, dims, howmany_rank, howmany_dims, number_of_threads,
                      grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a local backwards R2C FFT using the Guru interface.
 * \author Frederick Stein
 ******************************************************************************/
void fft_guru_c2r(int rank, const fft_iodim *dims, int howmany_rank,
                  const fft_iodim *howmany_dims, const int number_of_threads,
                  double complex *grid_in, double *grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru_c2r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "guru_c2r_%s_%i_%i",
           (double *)grid_in == grid_out ? "i" : "o", rank, howmany_rank);
  const int handle2 = fft_start_timer(routine_name);
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_guru_c2r(rank, dims, howmany_rank, howmany_dims, number_of_threads,
                      grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_fftw_guru_c2r(rank, dims, howmany_rank, howmany_dims, number_of_threads,
                      grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Unknown FFT library.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Return buffer size, local sizes and start for distributed 2D FFTs.
 * \author Frederick Stein
 ******************************************************************************/
int fft_2d_distributed_sizes(const int npts_global[2], const int number_of_ffts,
                             const cp_mpi_comm_t comm, int *local_n0,
                             int *local_n0_start, int *local_n1,
                             int *local_n1_start) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    return fft_fftw_2d_distributed_sizes(npts_global, number_of_ffts, comm,
                                         local_n0, local_n0_start, local_n1,
                                         local_n1_start);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    return fft_cufftmp_mpi_2d_distributed_sizes(npts_global, number_of_ffts, comm,
                                            local_n0, local_n0_start, local_n1,
                                            local_n1_start);
  } else {
    cp_assert(0 && "Unknown FFT library.");
    return -1;
  }
}

/*******************************************************************************
 * \brief Return buffer size, local sizes and start for distributed 2D FFTs.
 * \author Frederick Stein
 ******************************************************************************/
int fft_2d_distributed_sizes_r2c(const int npts_global[2],
                                 const int number_of_ffts,
                                 const cp_mpi_comm_t comm, int *local_n0,
                                 int *local_n0_start, int *local_n1,
                                 int *local_n1_start) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    return fft_fftw_2d_distributed_sizes_r2c(npts_global, number_of_ffts, comm,
                                             local_n0, local_n0_start, local_n1,
                                             local_n1_start);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    return fft_cufftmp_mpi_2d_distributed_sizes_r2c(
        npts_global, number_of_ffts, comm, local_n0, local_n0_start, local_n1,
        local_n1_start);
  } else {
    cp_assert(0 && "Unknown FFT library.");
    return -1;
  }
}

/*******************************************************************************
 * \brief Return buffer size, local sizes and start for distributed 3D FFTs.
 * \author Frederick Stein
 ******************************************************************************/
int fft_3d_distributed_sizes(const int npts_global[3], const cp_mpi_comm_t comm,
                             int *local_n2, int *local_n2_start, int *local_n1,
                             int *local_n1_start) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    return fft_fftw_3d_distributed_sizes(
        npts_global, comm, local_n2, local_n2_start, local_n1, local_n1_start);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    return fft_cufftmp_mpi_3d_distributed_sizes(npts_global, comm, local_n2,
                                            local_n2_start, local_n1,
                                            local_n1_start);
  } else {
    cp_assert(0 && "Unknown FFT library.");
    return -1;
  }
}

/*******************************************************************************
 * \brief Return buffer size, local sizes and start for distributed 3D FFTs.
 * \author Frederick Stein
 ******************************************************************************/
int fft_3d_distributed_sizes_r2c(const int npts_global[3],
                                 const cp_mpi_comm_t comm, int *local_n0,
                                 int *local_n0_start, int *local_n1,
                                 int *local_n1_start) {
  if (fft_lib_choice == FFT_LIB_FFTW) {
    return fft_fftw_3d_distributed_sizes_r2c(
        npts_global, comm, local_n0, local_n0_start, local_n1, local_n1_start);
  } else if (fft_lib_choice == FFT_LIB_GPU) {
    return fft_cufftmp_mpi_3d_distributed_sizes_r2c(
        npts_global, comm, local_n0, local_n0_start, local_n1, local_n1_start);
  } else {
    cp_assert(0 && "Unknown FFT library.");
    return -1;
  }
}

/*******************************************************************************
 * \brief Perform a distributed 2D FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_distributed(const bool dir, const int npts_global[2],
                        const int number_of_ffts, const cp_mpi_comm_t comm,
                        double complex *restrict grid_in,
                        double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_distributed_%s_%i_%i_%i",
           dir ? "fw" : "bw", npts_global[0], npts_global[1], number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_2d_distributed(dir, npts_global, number_of_ffts, comm, grid_in,
                            grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_2d_distributed(dir, npts_global, number_of_ffts, comm, grid_in,
                               grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a distributed R2C2D FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_r2c_distributed(const int npts_global[2], const int number_of_ffts,
                            const cp_mpi_comm_t comm, double *restrict grid_in,
                            double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_r2c_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_r2c_distributed_%i_%i_%i",
           npts_global[0], npts_global[1], number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_2d_r2c_distributed(npts_global, number_of_ffts, comm, grid_in,
                                grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_2d_r2c_distributed(npts_global, number_of_ffts, comm, grid_in,
                                   grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_c2r_distributed(const int npts_global[2], const int number_of_ffts,
                            const cp_mpi_comm_t comm,
                            double complex *restrict grid_in,
                            double *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_c2r_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "2d_c2r_distributed_%i_%i_%i",
           npts_global[0], npts_global[1], number_of_ffts);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_2d_c2r_distributed(npts_global, number_of_ffts, comm, grid_in,
                                grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_2d_c2r_distributed(npts_global, number_of_ffts, comm, grid_in,
                                   grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 2D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a distributed 3D FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_distributed(const bool dir, const int npts_global[3],
                        const cp_mpi_comm_t comm,
                        double complex *restrict grid_in,
                        double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_distributed");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_distributed_%s_%i_%i_%i",
           dir ? "fw" : "bw", npts_global[0], npts_global[1], npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_3d_distributed(dir, npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_3d_distributed(dir, npts_global, comm, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_r2c_distributed(const int npts_global[3], const cp_mpi_comm_t comm,
                            double *restrict grid_in,
                            double complex *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_r2c_distr");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_r2c_distr_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_3d_r2c_distributed(npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_3d_r2c_distributed(npts_global, comm, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_c2r_distributed(const int npts_global[3], const cp_mpi_comm_t comm,
                            double complex *restrict grid_in,
                            double *restrict grid_out) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_c2r_distr");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_c2r_distr_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2]);
  const int handle2 = fft_start_timer(routine_name);
  cp_assert(fft_lib_use_mpi());
  switch (fft_lib_choice) {
  case FFT_LIB_FFTW:
    fft_fftw_3d_c2r_distributed(npts_global, comm, grid_in, grid_out);
    break;
  case FFT_LIB_GPU:
    fft_cufftmp_mpi_3d_c2r_distributed(npts_global, comm, grid_in, grid_out);
    break;
  default:
    cp_assert(0 && "Distributed 3D FFT not available.");
  }
  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

// EOF
