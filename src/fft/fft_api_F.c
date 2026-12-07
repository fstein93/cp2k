/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_api_F.h"
#include "fft_grid_layout.h"
#include "fft_lib.h"
#include "fft_timer.h"

#include "../base/cp_assert.h"
#include <stdio.h>
#include <string.h>

/*******************************************************************************
 * \brief Fortran interface for fft_library_init.
 *
 * \param backend_F Fortran-side FFT backend selector.
 * \param fftw_plan FFTW planning mode.
 * \param use_fft_mpi Whether an MPI-capable FFT backend may be used.
 * \param use_guru_interface Whether the FFTW guru interface may be used.
 * \param wisdom_file Path to the FFTW wisdom file.
 * \param print_func Callback used to write FFT diagnostics.
 * \param output_unit Destination output unit for FFT diagnostics.
 * \param max_plan_time Upper limit in seconds for FFTW planning (0 = unlimited).
 * \author Frederick Stein
 ******************************************************************************/
int fft_library_init_F(const int backend_F, const int fftw_plan,
                       const bool use_fft_mpi, const bool use_guru_interface,
                       const char *wisdom_file, fft_print_func_t print_func,
                       const int output_unit, const double max_plan_time) {
  fft_log_set_print_func(print_func, output_unit);
  fft_lib backend;
  switch (backend_F) {
  case FFT_LIBRARY_BACKEND_DEFAULT:
    backend = FFT_LIB_DEFAULT;
    break;
  case FFT_LIBRARY_BACKEND_FFTW:
    backend = FFT_LIB_FFTW;
    break;
  case FFT_LIBRARY_BACKEND_GPU:
    backend = FFT_LIB_GPU;
    break;
  default:
    return 1;
  }
  fftw_plan_type plan_type;
  switch (fftw_plan) {
  case FFT_LIBRARY_FFTW_MODE_ESTIMATE:
    plan_type = FFT_ESTIMATE;
    break;
  case FFT_LIBRARY_FFTW_MODE_MEASURE:
    plan_type = FFT_MEASURE;
    break;
  case FFT_LIBRARY_FFTW_MODE_PATIENT:
    plan_type = FFT_PATIENT;
    break;
  case FFT_LIBRARY_FFTW_MODE_EXHAUSTIVE:
    plan_type = FFT_EXHAUSTIVE;
    break;
  default:
    return 1;
  }
  return fft_init_lib(backend, plan_type, use_fft_mpi, use_guru_interface,
                      wisdom_file, max_plan_time);
}

/*******************************************************************************
 * \brief Fortran interface for fft_library_finalize.
 *
 * \param wisdom_file Path to the FFTW wisdom file.
 * \author Frederick Stein
 ******************************************************************************/
void fft_library_finalize_F(const char *wisdom_file) {
  fft_finalize_lib(wisdom_file);
  fft_finalize_timer();
}

/*******************************************************************************
 * \brief Fortran interface for fft_print_timing_report.
 *
 * \param threshold Minimum relative timing value to report.
 * \param fortran_comm Fortran MPI communicator handle.
 * \author Frederick Stein
 ******************************************************************************/
void fft_print_timing_report_F(const double threshold, const int fortran_comm) {
  fft_print_timing_report(threshold, cp_mpi_comm_f2c(fortran_comm));
}

/*******************************************************************************
 * \brief Fortran interface for fft_print_timing_report_unit.
 *
 * \param threshold Minimum relative timing value to report.
 * \param print_func Callback used to write the timing report.
 * \param output_unit Fortran output unit for the timing report.
 * \param fortran_comm Fortran MPI communicator handle.
 * \author Frederick Stein
 ******************************************************************************/
void fft_print_timing_report_unit_F(const double threshold,
                                    fft_print_func_t print_func,
                                    const int output_unit,
                                    const int fortran_comm) {
  fft_print_timing_report_unit(threshold, print_func, output_unit,
                               cp_mpi_comm_f2c(fortran_comm));
}

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_allocate_double_F(const int length, double **buffer) {
  fft_allocate_double(length, buffer);
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_allocate_complex_F(const int length, double complex **buffer) {
  fft_allocate_complex(length, buffer);
}

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_free_double_F(double *buffer) { fft_free_double(buffer); }

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_free_complex_F(double complex *buffer) { fft_free_complex(buffer); }

/*******************************************************************************
 * \brief Fortran interface for fft_backend_in_use.
 *
 * \author Frederick Stein
 ******************************************************************************/
int fft_backend_in_use_F(void) {
  switch (fft_lib_backend_in_use()) {
  case FFT_LIB_FFTW:
    return FFT_LIBRARY_BACKEND_FFTW;
  case FFT_LIB_GPU:
    return FFT_LIBRARY_BACKEND_GPU;
  default:
    return FFT_LIBRARY_BACKEND_DEFAULT;
  }
}

/*******************************************************************************
 * \brief Fortran interface for fft_has_guru_interface.
 *
 * \author Frederick Stein
 ******************************************************************************/
bool fft_has_guru_interface_F(void) { return fft_lib_has_guru_interface(); }

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_local_F(const bool dir, const int fft_size,
                             const int number_of_ffts, const bool transpose_in,
                             const bool transpose_out,
                             const int leading_dimension_in,
                             const int leading_dimension_out,
                             double complex *grid_in,
                             double complex *grid_out) {
  fft_register_1d_local(dir, fft_size, number_of_ffts, transpose_in,
                        transpose_out, leading_dimension_in,
                        leading_dimension_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_local_F(const bool dir, const int fft_size[2],
                             const int number_of_ffts, const bool transpose_in,
                             const bool transpose_out, double complex *grid_in,
                             double complex *grid_out) {
  fft_register_2d_local(dir, (const int[]){fft_size[1], fft_size[0]},
                        number_of_ffts, transpose_in, transpose_out, grid_in,
                        grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_local_F(const bool dir, const int fft_size[3],
                             const int number_of_ffts, const bool transpose_in,
                             const bool transpose_out, double complex *grid_in,
                             double complex *grid_out) {
  fft_register_3d_local(
      dir, (const int[]){fft_size[2], fft_size[1], fft_size[0]}, number_of_ffts,
      transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_local_inplace_F(const bool dir, const int fft_size,
                                     const int number_of_ffts,
                                     const bool transpose,
                                     const int leading_dimension,
                                     double complex *grid) {
  fft_register_1d_local(dir, fft_size, number_of_ffts, transpose, transpose,
                        leading_dimension, leading_dimension, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_local_inplace_F(const bool dir, const int fft_size[2],
                                     const int number_of_ffts,
                                     const bool transpose,
                                     double complex *grid) {
  fft_register_2d_local(dir, (const int[]){fft_size[1], fft_size[0]},
                        number_of_ffts, transpose, transpose, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_local_inplace_F(const bool dir, const int fft_size[3],
                                     const int number_of_ffts,
                                     const bool transpose,
                                     double complex *grid) {
  fft_register_3d_local(dir,
                        (const int[]){fft_size[2], fft_size[1], fft_size[0]},
                        number_of_ffts, transpose, transpose, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_local_F(const bool dir, const int fft_size,
                    const int number_of_ffts, const bool transpose_in,
                    const bool transpose_out, const int leading_dimension_in,
                    const int leading_dimension_out, double complex *grid_in,
                    double complex *grid_out) {
  fft_1d_local(dir, fft_size, number_of_ffts, transpose_in, transpose_out,
               leading_dimension_in, leading_dimension_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_local_F(const bool dir, const int fft_size[2],
                    const int number_of_ffts, const bool transpose_in,
                    const bool transpose_out, double complex *grid_in,
                    double complex *grid_out) {
  fft_2d_local(dir, (const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
               transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_local.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_local_F(const bool dir, const int fft_size[3],
                    const int number_of_ffts, const bool transpose_in,
                    const bool transpose_out, double complex *grid_in,
                    double complex *grid_out) {
  fft_3d_local(dir, (const int[]){fft_size[2], fft_size[1], fft_size[0]},
               number_of_ffts, transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_local_inplace_F(const bool dir, const int fft_size,
                            const int number_of_ffts, const bool transpose,
                            const int leading_dimension, double complex *grid) {
  fft_1d_local(dir, fft_size, number_of_ffts, transpose, transpose,
               leading_dimension, leading_dimension, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_local_inplace_F(const bool dir, const int fft_size[2],
                            const int number_of_ffts, const bool transpose,
                            double complex *grid) {
  fft_2d_local(dir, (const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
               transpose, transpose, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_local_inplace.
 *
 * \param dir FFT direction: true for forward, false for backward.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_local_inplace_F(const bool dir, const int fft_size[3],
                            const int number_of_ffts, const bool transpose,
                            double complex *grid) {
  fft_3d_local(dir, (const int[]){fft_size[2], fft_size[1], fft_size[0]},
               number_of_ffts, transpose, transpose, grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_r2c_local_F(const int fft_size, const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out,
                                 const int leading_dimension_in,
                                 const int leading_dimension_out,
                                 double *grid_in, double complex *grid_out) {
  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, leading_dimension_in,
                            leading_dimension_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_c2r_local_F(const int fft_size, const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out,
                                 const int leading_dimension_in,
                                 const int leading_dimension_out,
                                 double complex *grid_in, double *grid_out) {
  fft_register_1d_c2r_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, leading_dimension_in,
                            leading_dimension_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_r2c_local_F(const int fft_size[2],
                                 const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out, double *grid_in,
                                 double complex *grid_out) {
  fft_register_2d_r2c_local((const int[]){fft_size[1], fft_size[0]},
                            number_of_ffts, transpose_in, transpose_out,
                            grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_c2r_local_F(const int fft_size[2],
                                 const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out,
                                 double complex *grid_in, double *grid_out) {
  fft_register_2d_c2r_local((const int[]){fft_size[1], fft_size[0]},
                            number_of_ffts, transpose_in, transpose_out,
                            grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_local_F(const int fft_size[3],
                                 const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out, double *grid_in,
                                 double complex *grid_out) {
  fft_register_3d_r2c_local(
      (const int[]){fft_size[2], fft_size[1], fft_size[0]}, number_of_ffts,
      transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_c2r_local_F(const int fft_size[3],
                                 const int number_of_ffts,
                                 const bool transpose_in,
                                 const bool transpose_out,
                                 double complex *grid_in, double *grid_out) {
  fft_register_3d_c2r_local(
      (const int[]){fft_size[2], fft_size[1], fft_size[0]}, number_of_ffts,
      transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_r2c_local_F(const int fft_size, const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        const int leading_dimension_in,
                        const int leading_dimension_out, double *grid_in,
                        double complex *grid_out) {
  fft_1d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out,
                   leading_dimension_in, leading_dimension_out, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param leading_dimension_in Leading dimension of the input buffer.
 * \param leading_dimension_out Leading dimension of the output buffer.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_c2r_local_F(const int fft_size, const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        const int leading_dimension_in,
                        const int leading_dimension_out,
                        double complex *grid_in, double *grid_out) {
  fft_1d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out,
                   leading_dimension_in, leading_dimension_out, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_r2c_local_F(const int fft_size[2], const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        double *grid_in, double complex *grid_out) {
  fft_2d_r2c_local((const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
                   transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_c2r_local_F(const int fft_size[2], const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        double complex *grid_in, double *grid_out) {
  fft_2d_c2r_local((const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
                   transpose_in, transpose_out, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_r2c_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_r2c_local_F(const int fft_size[3], const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        double *grid_in, double complex *grid_out) {
  fft_3d_r2c_local((const int[]){fft_size[2], fft_size[1], fft_size[0]},
                   number_of_ffts, transpose_in, transpose_out, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_c2r_local.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose_in Whether the input has the transposed layout.
 * \param transpose_out Whether the output has the transposed layout.
 * \param grid_in Input grid buffer.
 * \param grid_out Output grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_c2r_local_F(const int fft_size[3], const int number_of_ffts,
                        const bool transpose_in, const bool transpose_out,
                        double complex *grid_in, double *grid_out) {
  fft_3d_c2r_local((const int[]){fft_size[2], fft_size[1], fft_size[0]},
                   number_of_ffts, transpose_in, transpose_out, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_r2c_local_inplace_F(const int fft_size,
                                         const int number_of_ffts,
                                         const bool transpose,
                                         const int leading_dimension,
                                         double *grid) {
  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            leading_dimension, leading_dimension / 2, grid,
                            (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_1d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_1d_c2r_local_inplace_F(const int fft_size,
                                         const int number_of_ffts,
                                         const bool transpose,
                                         const int leading_dimension,
                                         double *grid) {
  fft_register_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            leading_dimension / 2, leading_dimension,
                            (double complex *)grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_r2c_local_inplace_F(const int fft_size[2],
                                         const int number_of_ffts,
                                         const bool transpose, double *grid) {
  fft_register_2d_r2c_local((const int[]){fft_size[1], fft_size[0]},
                            number_of_ffts, transpose, transpose, grid,
                            (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_2d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_2d_c2r_local_inplace_F(const int fft_size[2],
                                         const int number_of_ffts,
                                         const bool transpose, double *grid) {
  fft_register_2d_c2r_local((const int[]){fft_size[1], fft_size[0]},
                            number_of_ffts, transpose, transpose,
                            (double complex *)grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_local_inplace_F(const int fft_size[3],
                                         const int number_of_ffts,
                                         const bool transpose, double *grid) {
  fft_register_3d_r2c_local(
      (const int[]){fft_size[2], fft_size[1], fft_size[0]}, number_of_ffts,
      transpose, transpose, grid, (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_register_3d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_c2r_local_inplace_F(const int fft_size[3],
                                         const int number_of_ffts,
                                         const bool transpose, double *grid) {
  fft_register_3d_c2r_local(
      (const int[]){fft_size[2], fft_size[1], fft_size[0]}, number_of_ffts,
      transpose, transpose, (double complex *)grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_r2c_local_inplace_F(const int fft_size, const int number_of_ffts,
                                const bool transpose,
                                const int leading_dimension, double *grid) {
  fft_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                   leading_dimension, leading_dimension / 2, grid,
                   (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_1d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param leading_dimension Leading dimension of the in-place buffer.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_1d_c2r_local_inplace_F(const int fft_size, const int number_of_ffts,
                                const bool transpose,
                                const int leading_dimension, double *grid) {
  fft_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   leading_dimension / 2, leading_dimension,
                   (double complex *)grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_r2c_local_inplace_F(const int fft_size[2], const int number_of_ffts,
                                const bool transpose, double *grid) {
  fft_2d_r2c_local((const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
                   transpose, transpose, grid, (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_2d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_2d_c2r_local_inplace_F(const int fft_size[2], const int number_of_ffts,
                                const bool transpose, double *grid) {
  fft_2d_c2r_local((const int[]){fft_size[1], fft_size[0]}, number_of_ffts,
                   transpose, transpose, (double complex *)grid, grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_r2c_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_r2c_local_inplace_F(const int fft_size[3], const int number_of_ffts,
                                const bool transpose, double *grid) {
  fft_3d_r2c_local((const int[]){fft_size[2], fft_size[1], fft_size[0]},
                   number_of_ffts, transpose, transpose, grid,
                   (double complex *)grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_3d_c2r_local_inplace.
 *
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent transforms (batch size).
 * \param transpose Whether the in-place buffer has the transposed layout.
 * \param grid In-place grid buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_c2r_local_inplace_F(const int fft_size[3], const int number_of_ffts,
                                const bool transpose, double *grid) {
  fft_3d_c2r_local((const int[]){fft_size[2], fft_size[1], fft_size[0]},
                   number_of_ffts, transpose, transpose, (double complex *)grid,
                   grid);
}

/*******************************************************************************
 * \brief Create and fully distribute a grid in one call: process-grid choice,
 *        ray/blocked decision, creation, ray preparation, g-space distribution,
 *        cell update and g-array materialization.
 ******************************************************************************/
void fft_grid_create_extended_copy_F(fft_grid_layout **fft_grid,
                                     const fft_grid_layout *fft_grid_ref) {
  grid_create_extended_copy(fft_grid, fft_grid_ref);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_create_local.
 * \param fft_grid
 * \param comm_F
 * \param npts
 ******************************************************************************/
void fft_grid_create_local_F(fft_grid_layout **fft_grid, const int comm_F,
                             const int npts[3]) {
  grid_create_local_layout(fft_grid, cp_mpi_comm_f2c(comm_F),
                           (const int[3]){npts[2], npts[1], npts[0]});
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_create_distributed.
 * \param fft_grid
 * \param comm_F
 * \param npts
 * \param dh_inv
 * \param use_halfspace
 * \param spherical
 * \param cutoff
 * \param rs_dims
 * \param external_local_bounds
 * \param blocked_policy
 * \param ref
 * \param fft_usage
 * \param cell_hmat
 * \param cell_deth
 ******************************************************************************/
void fft_grid_create_distributed_F(
    fft_grid_layout **fft_grid, const int comm_F, const int npts[3],
    const double dh_inv[3][3], const bool use_halfspace, const bool spherical,
    const double cutoff, const int rs_dims[2], const int *external_local_bounds,
    const int blocked_policy, const fft_grid_layout *ref, const bool fft_usage,
    const double cell_hmat[3][3], const double cell_deth) {
  const int npts_c[3] = {npts[2], npts[1], npts[0]};

  int local_bounds[6];
  int *local_bounds_ptr = NULL;
  if (external_local_bounds != NULL) {
    local_bounds_ptr = local_bounds;
    local_bounds[0] = external_local_bounds[4];
    local_bounds[1] = external_local_bounds[5];
    local_bounds[2] = external_local_bounds[2];
    local_bounds[3] = external_local_bounds[3];
    local_bounds[4] = external_local_bounds[0];
    local_bounds[5] = external_local_bounds[1];
  }

  grid_create_fft_grid_layout_ex(fft_grid, cp_mpi_comm_f2c(comm_F), npts_c,
                                 dh_inv, cell_hmat, cell_deth, use_halfspace,
                                 spherical, cutoff, rs_dims, local_bounds_ptr,
                                 blocked_policy, ref, fft_usage);
}

/*******************************************************************************
 * \brief Get cell metrics in Fortran (column-major) convention.
 ******************************************************************************/
void fft_grid_get_cell_info_F(const fft_grid_layout *fft_grid, double *volume,
                              double *dvolume, double *dr, double *dh,
                              double *dh_inv, int *orthorhombic) {
  bool ortho = false;
  grid_get_cell_info(fft_grid, volume, dvolume, dr, dh, dh_inv, &ortho);
  *orthorhombic = ortho ? 1 : 0;
}

/*******************************************************************************
 * \brief Read the global bookkeeping of a grid layout in one go.
 ******************************************************************************/
int fft_grid_get_num_pe_F(const fft_grid_layout *fft_grid) {
  return grid_get_num_pe(fft_grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_has_z0_halfplane.
 * \param fft_grid
 * \return Return value.
 ******************************************************************************/
int fft_grid_has_z0_halfplane_F(const fft_grid_layout *fft_grid) {
  return grid_has_z0_halfplane(fft_grid) ? 1 : 0;
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_materialize_ghatmap.
 * \param fft_grid
 * \param npts
 * \param ghatmap
 * \param ng
 * \param nmaps
 ******************************************************************************/
void fft_grid_materialize_ghatmap_F(fft_grid_layout *fft_grid,
                                    const int npts[3], int **ghatmap, int *ng,
                                    int *nmaps) {
  grid_materialize_ghatmap(fft_grid, npts);
  grid_get_ghatmap_arrays(fft_grid, ghatmap, ng, nmaps);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_info.
 * \param fft_grid
 * \param npts
 * \param npts_gspace
 * \param use_halfspace
 * \param spherical
 * \param cutoff
 * \param proc_grid
 * \param ray_distribution
 * \param npts_gs_local
 * \param have_g0
 * \param first_gne0
 ******************************************************************************/
void fft_grid_get_info_F(const fft_grid_layout *fft_grid, int *npts,
                         int *npts_gspace, int *use_halfspace, int *spherical,
                         double *cutoff, int *proc_grid, int *ray_distribution,
                         int *npts_gs_local, int *have_g0, int *first_gne0) {
  bool half = false, sph = false, ray = false, hg = false;
  grid_get_info(fft_grid, npts, npts_gspace, &half, &sph, cutoff, proc_grid,
                &ray, npts_gs_local, &hg, first_gne0);
  *use_halfspace = half ? 1 : 0;
  *spherical = sph ? 1 : 0;
  *ray_distribution = ray ? 1 : 0;
  *have_g0 = hg ? 1 : 0;
}

/*******************************************************************************
 * \brief Materialize and expose the C-owned g-space arrays.
 ******************************************************************************/
void fft_grid_materialize_g_arrays_F(fft_grid_layout *fft_grid, double **g,
                                     double **gsq, int **g_hat, int *ng) {
  grid_materialize_g_arrays(fft_grid);
  grid_get_g_arrays(fft_grid, g, gsq, g_hat, ng);
}

/*******************************************************************************
 * \brief Update the cell and recompute the C-owned g-space arrays in place.
 ******************************************************************************/
void fft_grid_change_cell_F(fft_grid_layout *fft_grid,
                            const double dh_inv[3][3], const double hmat[3][3],
                            const double cell_deth, double **g, double **gsq,
                            int **g_hat, int *ng) {
  grid_change_cell(fft_grid, dh_inv);
  grid_set_cell_info_from_hmat(fft_grid, hmat, dh_inv, cell_deth);
  grid_get_g_arrays(fft_grid, g, gsq, g_hat, ng);
}

/*******************************************************************************
 * \brief Get the cartesian communicator of the FFT grid.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_get_comm_F(const fft_grid_layout *fft_grid, int *comm_handle) {
  cp_assert(fft_grid != NULL);
  *comm_handle = cp_mpi_comm_c2f(fft_grid->comm);
}

/*******************************************************************************
 * \brief Get the process-to-local-bounds mapping in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_get_proc2local_rs_F(const fft_grid_layout *fft_grid,
                                  int *proc2local_rs) {
  cp_assert(fft_grid != NULL);
  memcpy(proc2local_rs, fft_grid->proc2local_rs,
         6 * cp_mpi_comm_size(fft_grid->comm) * sizeof(int));
}

/*******************************************************************************
 * \brief Fetch the number of yz rays per process from the FFT grid layout.
 * \param fft_grid FFT grid layout.
 * \param rays Number of yz rays per process (output).
 * \return whether the layout provides a ray distribution.
 ******************************************************************************/

/*******************************************************************************
 * \brief Query the ray-distribution mode of a layout.
 ******************************************************************************/
int fft_grid_is_ray_distributed_F(const fft_grid_layout *fft_grid) {
  return grid_is_ray_distributed(fft_grid) ? 1 : 0;
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_enable_ray_distribution.
 * \param fft_grid
 * \param xy_to_process
 * \param nlocal
 * \param index_to_g
 * \param gsquared
 * \return Return value.
 ******************************************************************************/
int fft_grid_enable_ray_distribution_F(fft_grid_layout *fft_grid,
                                       const int *xy_to_process,
                                       const int nlocal, const int *index_to_g,
                                       const double *gsquared) {
  cp_assert(fft_grid != NULL);
  return grid_enable_ray_distribution(fft_grid, xy_to_process, nlocal,
                                      (const int (*)[3])index_to_g, gsquared);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_rays_per_process.
 * \param fft_grid
 * \param rays
 * \return Return value.
 ******************************************************************************/
int fft_grid_get_rays_per_process_F(const fft_grid_layout *fft_grid,
                                    int *rays) {
  cp_assert(fft_grid != NULL);
  if (fft_grid->rays_per_process == NULL)
    return 0;
  memcpy(rays, fft_grid->rays_per_process,
         cp_mpi_comm_size(fft_grid->comm) * sizeof(int));
  return 1;
}

/*******************************************************************************
 * \brief Fetch the map from yz-ray indices to processes.
 * \param fft_grid FFT grid layout.
 * \param xy_to_process Process owning each yz ray (output).
 * \return whether the layout provides a ray-distribution map.
 ******************************************************************************/
int fft_grid_get_yzp_max_F(const fft_grid_layout *fft_grid) {
  return grid_get_yzp_max(fft_grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_yzp.
 * \param fft_grid
 * \param yzp
 ******************************************************************************/
void fft_grid_get_yzp_F(const fft_grid_layout *fft_grid, int *yzp) {
  grid_get_yzp(fft_grid, yzp);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_npts_gs_local.
 * \param fft_grid
 * \return Return value.
 ******************************************************************************/
int fft_grid_get_npts_gs_local_F(const fft_grid_layout *fft_grid) {
  return grid_get_npts_gs_local(fft_grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_npts_gs_global.
 * \param fft_grid
 * \return Return value.
 ******************************************************************************/
int64_t fft_grid_get_npts_gs_global_F(const fft_grid_layout *fft_grid) {
  return grid_get_npts_gs_global(fft_grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_npts_local.
 * \param fft_grid
 * \return Return value.
 ******************************************************************************/
int64_t fft_grid_get_npts_local_F(const fft_grid_layout *fft_grid) {
  return grid_get_npts_local(fft_grid);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_local_index_to_ref_grid.
 * \param fft_grid
 * \param ref
 * \param g_hat
 * \param ref_g_hat
 * \param index_to_ref_grid
 ******************************************************************************/
void fft_grid_get_local_index_to_ref_grid_F(fft_grid_layout *fft_grid,
                                            const fft_grid_layout *ref,
                                            const int *g_hat,
                                            const int *ref_g_hat,
                                            int *index_to_ref_grid) {
  grid_get_local_index_to_ref_grid(fft_grid, ref, g_hat, ref_g_hat,
                                   index_to_ref_grid);
}

/*******************************************************************************
 * \brief Free a FFT grid layout.
 * \author Frederick Stein
 ******************************************************************************/
void fft_free_grid_F(fft_grid_layout *fft_grid) {
  grid_free_fft_grid_layout(fft_grid);
}

/*******************************************************************************
 * \brief FFT-friendly grid dimension selection wrappers.
 * \author Frederick Stein
 ******************************************************************************/
/*******************************************************************************
 * \brief Fortran interface for grid_dim_radix.
 * \param n Input FFT length.
 * \param operation Radix operation selector.
 * \return Selected FFT length.
 * \author Frederick Stein
 ******************************************************************************/
int fft_grid_dim_radix_F(const int n, const int operation) {
  return grid_dim_radix(n, operation);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_dim_n_for_fft.
 * \param n
 * \param odd
 * \param out
 ******************************************************************************/
void fft_grid_dim_n_for_fft_F(const int n[3], const bool odd, int out[3]) {
  grid_dim_n_for_fft(n, odd, out);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_dim_bounds_from_n.
 * \param npts
 * \param bounds
 ******************************************************************************/
void fft_grid_dim_bounds_from_n_F(const int npts[3], int *bounds) {
  grid_dim_bounds_from_n(npts, bounds);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_dim_find_cutoff.
 * \param npts
 * \param h_inv
 * \return Return value.
 ******************************************************************************/
double fft_grid_dim_find_cutoff_F(const int npts[3], const double *h_inv) {
  return grid_dim_find_cutoff(npts, h_inv);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_dim_init_setup.
 * \param hmat
 * \param cutoff
 * \param spherical
 * \param odd
 * \param fft_usage
 * \param ncommensurate
 * \param icommensurate
 * \param ref_npts
 * \param n_orig
 * \param n
 ******************************************************************************/
void fft_grid_dim_init_setup_F(const double *hmat, const double cutoff,
                               const bool spherical, const bool odd,
                               const bool fft_usage, const int ncommensurate,
                               const int icommensurate, const int *ref_npts,
                               const int *n_orig, int n[3]) {
  grid_dim_init_setup(hmat, cutoff, spherical, odd, fft_usage, ncommensurate,
                      icommensurate, ref_npts, n_orig, n);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_pos_of_x.
 * \param g
 * \param num_x
 * \param pos_of_x
 ******************************************************************************/
void fft_grid_get_pos_of_x_F(const fft_grid_layout *g, const int num_x,
                             int *pos_of_x) {
  grid_get_pos_of_x(g, num_x, pos_of_x);
}

/*******************************************************************************
 * \brief Fortran interface for fft_grid_get_ghatmap.
 * \param g
 * \param g_hat
 * \param npts
 * \param nmaps
 * \param ghatmap
 ******************************************************************************/
void fft_grid_get_ghatmap_F(const fft_grid_layout *g, const int *g_hat,
                            const int npts[3], const int nmaps, int *ghatmap) {
  grid_get_ghatmap(g, g_hat, npts, nmaps, ghatmap);
}

// EOF
