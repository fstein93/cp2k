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
 * \param use_guru_interface Whether the FFTW guru interface may be used.
 * \param wisdom_file Path to the FFTW wisdom file.
 * \author Frederick Stein
 ******************************************************************************/
int fft_library_init_F(const int backend_F, const int fftw_plan,
                       const bool use_fft_mpi, const bool use_guru_interface,
                       const char *wisdom_file) {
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
                      wisdom_file);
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
int fft_backend_in_use_F() {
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
bool fft_has_guru_interface_F() { return fft_lib_has_guru_interface(); }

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
 * \brief Create a FFT grid layout.
 * \author Frederick Stein
 ******************************************************************************/
void fft_create_grid_F(fft_grid_layout **fft_grid, const int comm_F,
                       const int npts_global[3], const double dh_inv[3][3],
                       const bool use_halfspace, const double cutoff,
                       const int *pgrid_guess, const int *external_local_bounds,
                       const bool use_ray_distribution) {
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
  grid_create_fft_grid_layout(
      fft_grid, cp_mpi_comm_f2c(comm_F),
      (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
      (const double[3][3]){{dh_inv[2][2], dh_inv[2][1], dh_inv[2][0]},
                           {dh_inv[1][2], dh_inv[1][1], dh_inv[1][0]},
                           {dh_inv[0][2], dh_inv[0][1], dh_inv[0][0]}},
      use_halfspace, cutoff, pgrid_guess, local_bounds_ptr,
      use_ray_distribution);
  // Keep the raw Fortran inverse cell matrix so that the C side can derive the
  // Cartesian g vectors with the exact same bytes as the legacy path.
  memcpy((*fft_grid)->h_inv_fortran, dh_inv, 9 * sizeof(double));
  (*fft_grid)->h_inv_fortran_set = true;
}

/*******************************************************************************
 * \brief Create a FFT grid layout from a reference grid layout.
 * \author Frederick Stein
 ******************************************************************************/
void fft_create_grid_from_reference_F(fft_grid_layout **fft_grid,
                                      const int npts_global[3],
                                      const double cutoff,
                                      const int *external_local_bounds,
                                      const fft_grid_layout *fft_grid_ref,
                                      const bool use_ray_distribution) {
  cp_assert(fft_grid_ref != NULL);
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
  grid_create_fft_grid_layout_from_reference(
      fft_grid, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
      cutoff, local_bounds_ptr, fft_grid_ref, use_ray_distribution);
  memcpy((*fft_grid)->h_inv_fortran, fft_grid_ref->h_inv_fortran,
         9 * sizeof(double));
  (*fft_grid)->h_inv_fortran_set = fft_grid_ref->h_inv_fortran_set;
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

void fft_grid_create_local_F(fft_grid_layout **fft_grid, const int comm_F,
                             const int npts[3]) {
  grid_create_local_layout(
      fft_grid, cp_mpi_comm_f2c(comm_F),
      (const int[3]){npts[2], npts[1], npts[0]});
}

void fft_grid_create_distributed_F(
    fft_grid_layout **fft_grid, const int comm_F, const int npts[3],
    const double dh_inv[3][3], const bool use_halfspace, const bool spherical,
    const double cutoff, const int rs_dims[2],
    const int *external_local_bounds, const int blocked_policy,
    const fft_grid_layout *ref, int *use_ray, int *blocked_out,
    int proc_grid_out[2], int *n_gs_local, int64_t *n_gs_global,
    int64_t *n_local, const bool fft_usage) {
  const cp_mpi_comm_t comm = cp_mpi_comm_f2c(comm_F);
  const int number_of_processes = cp_mpi_comm_size(comm);
  const int npts_c[3] = {npts[2], npts[1], npts[0]};

  int proc_grid[2];
  if (ref != NULL) {
    proc_grid[0] = ref->proc_grid[0];
    proc_grid[1] = ref->proc_grid[1];
  } else {
    fft_choose_proc_grid(number_of_processes, npts_c, rs_dims, proc_grid);
  }

  const bool ray = grid_use_ray_distribution(
      number_of_processes, proc_grid[0], proc_grid[1], spherical, use_halfspace,
      blocked_policy);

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

  grid_create_fft_grid_layout_ex(
      fft_grid, comm, npts_c,
      (const double[3][3]){{dh_inv[2][2], dh_inv[2][1], dh_inv[2][0]},
                           {dh_inv[1][2], dh_inv[1][1], dh_inv[1][0]},
                           {dh_inv[0][2], dh_inv[0][1], dh_inv[0][0]}},
      use_halfspace, cutoff, proc_grid, local_bounds_ptr, false, fft_usage);
  memcpy((*fft_grid)->h_inv_fortran, dh_inv, 9 * sizeof(double));
  (*fft_grid)->h_inv_fortran_set = true;

  grid_set_spherical(*fft_grid, spherical);
  if (ray)
    grid_prepare_ray_mapping(*fft_grid, ref);

  const bool is_local_mode = (number_of_processes == 1);
  grid_distribute_g_space(*fft_grid, is_local_mode, n_gs_local, n_gs_global,
                          n_local);
  grid_update_cell_info(*fft_grid, dh_inv);
  grid_materialize_g_arrays(*fft_grid);

  *use_ray = ray ? 1 : 0;
  *blocked_out = (number_of_processes > 1 && !ray) ? 1 : 0;
  proc_grid_out[0] = proc_grid[0];
  proc_grid_out[1] = proc_grid[1];
}

/*******************************************************************************
 * \brief Get the global number of points in each direction.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_get_npts_global_F(const fft_grid_layout *fft_grid,
                                int *npts_global) {
  cp_assert(fft_grid != NULL);
  memcpy(npts_global, fft_grid->npts_global, 3 * sizeof(int));
}

/*******************************************************************************
 * \brief Update the cell metrics of a grid layout from cell_h_inv.
 ******************************************************************************/
void fft_grid_update_cell_F(fft_grid_layout *fft_grid,
                            const double dh_inv[3][3]) {
  grid_update_cell_info(fft_grid, dh_inv);
}

/*******************************************************************************
 * \brief Set cell metrics directly from the cell matrix and its inverse.
 ******************************************************************************/
void fft_grid_set_cell_info_F(fft_grid_layout *fft_grid, const double hmat[3][3],
                              const double h_inv[3][3], const double cell_deth) {
  grid_set_cell_info_from_hmat(fft_grid, hmat, h_inv, cell_deth);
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

int fft_grid_has_z0_halfplane_F(const fft_grid_layout *fft_grid) {
  return grid_has_z0_halfplane(fft_grid) ? 1 : 0;
}

void fft_grid_materialize_ghatmap_F(fft_grid_layout *fft_grid,
                                    const int npts[3], int **ghatmap,
                                    int *ng, int *nmaps) {
  grid_materialize_ghatmap(fft_grid, npts);
  grid_get_ghatmap_arrays(fft_grid, ghatmap, ng, nmaps);
}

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
                            const double dh_inv[3][3], double **g,
                            double **gsq, int **g_hat, int *ng) {
  grid_change_cell(fft_grid, dh_inv);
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
 * \brief Get the process-to-local-bounds mapping in mixed space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_get_proc2local_ms_F(const fft_grid_layout *fft_grid,
                                  int *proc2local_ms) {
  cp_assert(fft_grid != NULL);
  memcpy(proc2local_ms, fft_grid->proc2local_ms,
         6 * cp_mpi_comm_size(fft_grid->comm) * sizeof(int));
}

/*******************************************************************************
 * \brief Get the process-to-local-bounds mapping in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_get_proc2local_gs_F(const fft_grid_layout *fft_grid,
                                  int *proc2local_gs) {
  cp_assert(fft_grid != NULL);
  memcpy(proc2local_gs, fft_grid->proc2local_gs,
         6 * cp_mpi_comm_size(fft_grid->comm) * sizeof(int));
}

/*******************************************************************************
 * \brief Fetch the number of yz rays per process from the FFT grid layout.
 * \param fft_grid FFT grid layout.
 * \param rays Number of yz rays per process (output).
 * \return whether the layout provides a ray distribution.
 ******************************************************************************/

/*******************************************************************************
 * \brief Choose the process grid used for a given global grid.
 ******************************************************************************/
void fft_choose_proc_grid_F(const int npts_global[3],
                            const int number_of_processes,
                            const int *pgrid_guess, int proc_grid[2]) {
  fft_choose_proc_grid(
      number_of_processes,
      (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
      pgrid_guess, proc_grid);
}

/*******************************************************************************
 * \brief Fetch the process grid of a layout.
 ******************************************************************************/
void fft_grid_get_proc_grid_F(const fft_grid_layout *fft_grid,
                              int proc_grid[2]) {
  cp_assert(fft_grid != NULL);
  proc_grid[0] = fft_grid->proc_grid[0];
  proc_grid[1] = fft_grid->proc_grid[1];
}

/*******************************************************************************
 * \brief Query the ray-distribution mode of a layout.
 ******************************************************************************/
int fft_grid_is_ray_distributed_F(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return fft_grid->ray_distribution ? 1 : 0;
}

int fft_grid_enable_ray_distribution_F(fft_grid_layout *fft_grid,
                                       const int *xy_to_process,
                                       const int nlocal, const int *index_to_g,
                                       const double *gsquared) {
  cp_assert(fft_grid != NULL);
  return grid_enable_ray_distribution(fft_grid, xy_to_process, nlocal,
                                      (const int (*)[3])index_to_g, gsquared);
}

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

void fft_grid_get_yzp_F(const fft_grid_layout *fft_grid, int *yzp) {
  grid_get_yzp(fft_grid, yzp);
}

int fft_grid_get_npts_gs_local_F(const fft_grid_layout *fft_grid) {
  return grid_get_npts_gs_local(fft_grid);
}

void fft_grid_get_index_to_g_F(const fft_grid_layout *fft_grid,
                               int *index_to_g) {
  grid_get_index_to_g(fft_grid, index_to_g);
}
void fft_grid_get_index_to_fft_F(const fft_grid_layout *fft_grid,
                                 const int *g_hat, int *index_to_fft) {
  grid_get_index_to_fft(fft_grid, g_hat, index_to_fft);
}

void fft_grid_get_local_index_to_ref_grid_F(fft_grid_layout *fft_grid,
                                            const fft_grid_layout *ref,
                                            const int *g_hat,
                                            const int *ref_g_hat,
                                            int *index_to_ref_grid) {
  grid_get_local_index_to_ref_grid(fft_grid, ref, g_hat, ref_g_hat,
                                   index_to_ref_grid);
}

void fft_grid_get_gsquared_F(const fft_grid_layout *fft_grid,
                             double *gsquared) {
  grid_get_gsquared(fft_grid, gsquared);
}

void fft_grid_get_g_hat_F(const fft_grid_layout *fft_grid, int *g_hat) {
  grid_get_g_hat(fft_grid, g_hat);
}

void fft_grid_compute_g_vectors_F(const int *g_hat, const int ng,
                                  const double *h_inv, double *g_out,
                                  double *gsquared_out) {
  grid_compute_g_vectors(g_hat, ng, h_inv, g_out, gsquared_out);
}

void fft_grid_get_local_ghatmap_F(const int *g_hat, const int ng,
                                  const int nmaps, const int *npts,
                                  int *ghatmap) {
  grid_get_local_ghatmap(g_hat, ng, nmaps, npts, ghatmap);
}

int fft_grid_generate_g_space_F(fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return grid_generate_g_space(fft_grid);
}
int fft_grid_generate_local_g_space_F(fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return grid_generate_local_g_space(fft_grid);
}

void fft_grid_prepare_ray_mapping_F(fft_grid_layout *fft_grid,
                                    const fft_grid_layout *ref) {
  cp_assert(fft_grid != NULL);
  grid_prepare_ray_mapping(fft_grid, ref);
}

void fft_grid_set_spherical_F(fft_grid_layout *fft_grid, const bool spherical) {
  cp_assert(fft_grid != NULL);
  grid_set_spherical(fft_grid, spherical);
}

void fft_grid_set_yz_mapping_F(fft_grid_layout *fft_grid,
                               const int *yz_to_process) {
  cp_assert(fft_grid != NULL && yz_to_process != NULL);
  grid_set_yz_mapping(fft_grid, yz_to_process);
}

int fft_grid_get_xy_to_process_F(const fft_grid_layout *fft_grid,
                                 int *xy_to_process) {
  cp_assert(fft_grid != NULL);
  if (fft_grid->xy_to_process == NULL)
    return 0;
  memcpy(xy_to_process, fft_grid->xy_to_process,
         fft_grid->npts_global_gspace[0] * fft_grid->npts_global_gspace[1] *
             sizeof(int));
  return 1;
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
void fft_grid_dim_n_for_fft_F(const int n[3], const bool odd, int out[3]) {
  grid_dim_n_for_fft(n, odd, out);
}

void fft_grid_dim_n_from_cutoff_F(const double *hmat, const double cutoff,
                                  int n[3]) {
  grid_dim_n_from_cutoff(hmat, cutoff, n);
}

void fft_grid_dim_bounds_from_n_F(const int npts[3], int *bounds) {
  grid_dim_bounds_from_n(npts, bounds);
}

double fft_grid_dim_find_cutoff_F(const int npts[3], const double *h_inv) {
  return grid_dim_find_cutoff(npts, h_inv);
}

void fft_grid_dim_init_setup_F(const double *hmat, const double cutoff,
                               const bool spherical, const bool odd,
                               const bool fft_usage, const int ncommensurate,
                               const int icommensurate, const int *ref_npts,
                               const int *n_orig, int n[3]) {
  grid_dim_init_setup(hmat, cutoff, spherical, odd, fft_usage, ncommensurate,
                      icommensurate, ref_npts, n_orig, n);
}

bool fft_grid_use_ray_distribution_F(const int num_pe, const int pgrid0,
                                     const int pgrid1, const bool spherical,
                                     const bool halfspace,
                                     const int blocked_policy) {
  return grid_use_ray_distribution(num_pe, pgrid0, pgrid1, spherical, halfspace,
                                   blocked_policy);
}

bool fft_grid_is_blocked_F(const int blocked_policy, const int cart0,
                           const int cart1, const int num_pe) {
  return grid_is_blocked(blocked_policy, cart0, cart1, num_pe);
}

void fft_grid_distribute_g_space_F(fft_grid_layout *g, const bool is_local_mode,
                                   int *n_gs_local, int64_t *n_gs_global,
                                   int64_t *n_local) {
  grid_distribute_g_space(g, is_local_mode, n_gs_local, n_gs_global, n_local);
}

void fft_grid_get_pos_of_x_F(const fft_grid_layout *g, const int num_x,
                             int *pos_of_x) {
  grid_get_pos_of_x(g, num_x, pos_of_x);
}

void fft_grid_get_g0_info_F(const fft_grid_layout *g, int *have_g0,
                            int *first_gne0) {
  grid_get_g0_info(g, have_g0, first_gne0);
}

void fft_grid_get_ghatmap_F(const fft_grid_layout *g, const int *g_hat,
                            const int npts[3], const int nmaps, int *ghatmap) {
  grid_get_ghatmap(g, g_hat, npts, nmaps, ghatmap);
}

// EOF
