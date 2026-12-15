/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_UTILS_H
#define FFT_UTILS_H

#include "fft_timer.h"

#include <complex.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>

#define FFT_FORWARD 1
#define FFT_BACKWARD -1
#define FFT_TRANSPOSE_TILE_SIZE 32

/*******************************************************************************
 * \brief Returns the number of threads used for FFT planning.
 *        Outside an OpenMP parallel region the maximum number of threads is
 *        used. Inside a parallel region a single thread is used to avoid
 *        nested parallelism and concurrently executed shared plans.
 * \author Frederick Stein
 ******************************************************************************/
static inline int fft_team_size(void) {
  return omp_in_parallel() ? 1 : omp_get_max_threads();
}

/*******************************************************************************
 * \brief Returns the smaller of two given integer (missing from the C standard)
 * \author Ole Schuett
 ******************************************************************************/
static inline int imin(int x, int y) { return (x < y ? x : y); }

/*******************************************************************************
 * \brief Returns the larger of two given integer (missing from the C standard)
 * \author Ole Schuett
 ******************************************************************************/
static inline int imax(int x, int y) { return (x > y ? x : y); }

/*******************************************************************************
 * \brief Returns the smaller of two given integer (missing from the C standard)
 * \author Frederick Stein
 ******************************************************************************/
static inline double dmin(double x, double y) { return (x < y ? x : y); }

/*******************************************************************************
 * \brief Returns the larger of two given integer (missing from the C standard)
 * \author Frederick Stein
 ******************************************************************************/
static inline double dmax(double x, double y) { return (x > y ? x : y); }

/*******************************************************************************
 * \brief Equivalent of Fortran's MODULO which always returns a positive number.
 *        https://gcc.gnu.org/onlinedocs/gfortran/MODULO.html
 * \author Ole Schuett
 ******************************************************************************/
static inline int modulo(int a, int m) { return ((a % m + m) % m); }

/*******************************************************************************
 * \brief Calculates the product of three numbers.
 * \author Frederick Stein
 ******************************************************************************/
static inline long int product3(const int array3[3]) {
  return (long int)array3[0] * array3[1] * array3[2];
}

/*******************************************************************************
 * \brief Local transposition.
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_local_complex(
    const double complex *restrict grid,
    double complex *restrict grid_transposed, const int number_of_columns_grid,
    const int number_of_rows_grid, const int total_number_of_columns_grid,
    const int total_number_of_columns_transposed) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "transpose_local_complex");
  const int handle = fft_start_timer(routine_name);

  /* Process the transpose in small tiles that fit into the cache: within a
   * tile, both the source and the destination are accessed mostly
   * sequentially.  A naive element-by-element transpose jumps by a whole
   * row stride for every element, which is extremely slow for the large
   * strides of the distributed FFT layouts (cache and TLB thrashing). */
#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, number_of_columns_grid, number_of_rows_grid, \
               total_number_of_columns_grid,                                   \
               total_number_of_columns_transposed)                             \
    collapse(2) if (omp_get_num_threads() == 1)
  for (int column_start = 0; column_start < number_of_columns_grid;
       column_start += FFT_TRANSPOSE_TILE_SIZE) {
    for (int row_start = 0; row_start < number_of_rows_grid;
         row_start += FFT_TRANSPOSE_TILE_SIZE) {
      double complex tile[FFT_TRANSPOSE_TILE_SIZE][FFT_TRANSPOSE_TILE_SIZE];
      const int column_end =
          imin(column_start + FFT_TRANSPOSE_TILE_SIZE, number_of_columns_grid);
      const int row_end =
          imin(row_start + FFT_TRANSPOSE_TILE_SIZE, number_of_rows_grid);
      for (int row_index = row_start; row_index < row_end; row_index++) {
        for (int column_index = column_start; column_index < column_end;
             column_index++) {
          tile[row_index - row_start][column_index - column_start] =
              grid[row_index * total_number_of_columns_grid + column_index];
        }
      }
      for (int column_index = column_start; column_index < column_end;
           column_index++) {
        double complex *restrict dst =
            &grid_transposed[column_index * total_number_of_columns_transposed +
                             row_start];
        for (int row_index = row_start; row_index < row_end; row_index++) {
          dst[row_index - row_start] =
              tile[row_index - row_start][column_index - column_start];
        }
      }
    }
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Local transposition.
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_local_double(
    const double *restrict grid, double *restrict grid_transposed,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int total_number_of_columns_grid,
    const int total_number_of_columns_transposed) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "transpose_local_double");
  const int handle = fft_start_timer(routine_name);

  /* See transpose_local_complex() for why the transpose is tiled. */
#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, number_of_columns_grid, number_of_rows_grid, \
               total_number_of_columns_grid,                                   \
               total_number_of_columns_transposed)                             \
    collapse(2) if (omp_get_num_threads() == 1)
  for (int column_start = 0; column_start < number_of_columns_grid;
       column_start += FFT_TRANSPOSE_TILE_SIZE) {
    for (int row_start = 0; row_start < number_of_rows_grid;
         row_start += FFT_TRANSPOSE_TILE_SIZE) {
      double tile[FFT_TRANSPOSE_TILE_SIZE][FFT_TRANSPOSE_TILE_SIZE];
      const int column_end =
          imin(column_start + FFT_TRANSPOSE_TILE_SIZE, number_of_columns_grid);
      const int row_end =
          imin(row_start + FFT_TRANSPOSE_TILE_SIZE, number_of_rows_grid);
      for (int row_index = row_start; row_index < row_end; row_index++) {
        for (int column_index = column_start; column_index < column_end;
             column_index++) {
          tile[row_index - row_start][column_index - column_start] =
              grid[row_index * total_number_of_columns_grid + column_index];
        }
      }
      for (int column_index = column_start; column_index < column_end;
           column_index++) {
        double *restrict dst =
            &grid_transposed[column_index * total_number_of_columns_transposed +
                             row_start];
        for (int row_index = row_start; row_index < row_end; row_index++) {
          dst[row_index - row_start] =
              tile[row_index - row_start][column_index - column_start];
        }
      }
    }
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Local transposition of blocks.
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_local_complex_block(
    const double complex *restrict grid,
    double complex *restrict grid_transposed, const int number_of_columns_grid,
    const int number_of_rows_grid, const int block_size,
    const int total_number_of_columns_grid, const int total_block_size_grid,
    const int total_number_of_columns_transposed,
    const int total_block_size_transp) {
  if (block_size == 1) {
    transpose_local_complex(grid, grid_transposed, number_of_columns_grid,
                            number_of_rows_grid, number_of_columns_grid,
                            number_of_rows_grid);
  } else {
    char routine_name[FFT_MAX_STRING_LENGTH + 1];
    memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
    snprintf(routine_name, FFT_MAX_STRING_LENGTH,
             "transpose_local_complex_block");
    const int handle = fft_start_timer(routine_name);
#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, number_of_columns_grid, number_of_rows_grid, \
               block_size, total_block_size_grid,                              \
               total_number_of_columns_transposed,                             \
               total_number_of_columns_grid, total_block_size_transp)          \
    collapse(2)
    for (int column_index = 0; column_index < number_of_columns_grid;
         column_index++) {
      for (int row_index = 0; row_index < number_of_rows_grid; row_index++) {
        memcpy(&grid_transposed[(column_index *
                                     total_number_of_columns_transposed +
                                 row_index) *
                                total_block_size_grid],
               &grid[(row_index * total_number_of_columns_grid + column_index) *
                     total_block_size_transp],
               block_size * sizeof(double complex));
      }
    }
    fft_stop_timer(handle);
  }
}

/*******************************************************************************
 * \brief Local transposition of blocks. (x,y,z) -> (y,z,x)
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_local_double_block(
    const double *restrict grid, double *restrict grid_transposed,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int block_size, const int total_number_of_columns_grid,
    const int total_block_size_grid,
    const int total_number_of_columns_transposed,
    const int total_block_size_transposed) {
  if (block_size == 1) {
    transpose_local_double(
        grid, grid_transposed, number_of_columns_grid, number_of_rows_grid,
        total_number_of_columns_grid * total_block_size_grid,
        total_number_of_columns_transposed * total_block_size_transposed);
  } else {
    char routine_name[FFT_MAX_STRING_LENGTH + 1];
    memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
    snprintf(routine_name, FFT_MAX_STRING_LENGTH,
             "transpose_local_double_block");
    const int handle = fft_start_timer(routine_name);
#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, number_of_columns_grid, number_of_rows_grid, \
               block_size, total_number_of_columns_transposed,                 \
               total_number_of_columns_grid, total_block_size_transposed,      \
               total_block_size_grid) collapse(2)
    for (int column_index = 0; column_index < number_of_columns_grid;
         column_index++) {
      for (int row_index = 0; row_index < number_of_rows_grid; row_index++) {
        memcpy(&grid_transposed[(column_index *
                                     total_number_of_columns_transposed +
                                 row_index) *
                                total_block_size_transposed],
               &grid[(row_index * total_number_of_columns_grid + column_index) *
                     total_block_size_grid],
               block_size * sizeof(double));
      }
    }
    fft_stop_timer(handle);
  }
}

/*******************************************************************************
 * \brief Local transposition of blocks. (x,y,z) -> (z,y,x)
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_xyz2zyx(const double complex *restrict grid,
                                     double complex *restrict grid_transposed,
                                     const int npts_0, const int npts_1,
                                     const int npts_2, const int local_dim_1,
                                     const int local_dim_2,
                                     const int local_dim_transposed_0,
                                     const int local_dim_transposed_2) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "transpose_xyz2zyx");
  const int handle = fft_start_timer(routine_name);

#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, npts_0, npts_1, npts_2, local_dim_1,         \
               local_dim_2, local_dim_transposed_0, local_dim_transposed_2)
  for (int index_y = 0; index_y < npts_1; index_y++) {
    transpose_local_complex(grid + index_y * local_dim_2,
                            grid_transposed + index_y * local_dim_transposed_2,
                            npts_2, npts_0, local_dim_1 * local_dim_2,
                            local_dim_transposed_0 * local_dim_transposed_2);
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Local transposition of blocks. (x,y,z) -> (z,y,x)
 * \author Frederick Stein
 ******************************************************************************/
static inline void transpose_xyz2zyx_double(
    const double *restrict grid, double *restrict grid_transposed,
    const int npts_0, const int npts_1, const int npts_2, const int local_dim_1,
    const int local_dim_2, const int local_dim_transposed_0,
    const int local_dim_transposed_2) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "transpose_xyz2zyx_double");
  const int handle = fft_start_timer(routine_name);

#pragma omp parallel for default(none)                                         \
    shared(grid, grid_transposed, npts_0, npts_1, npts_2, local_dim_1,         \
               local_dim_2, local_dim_transposed_0, local_dim_transposed_2)
  for (int index_y = 0; index_y < npts_1; index_y++) {
    transpose_local_double(grid + index_y * local_dim_2,
                           grid_transposed + index_y * local_dim_transposed_2,
                           npts_2, npts_0, local_dim_1 * local_dim_2,
                           local_dim_transposed_0 * local_dim_transposed_2);
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Convert between C indices (0...n-1) and shifted indices (-n/2...n/2).
 * \author Frederick Stein
 ******************************************************************************/
inline int convert_c_index_to_shifted_index(const int c_index, const int npts) {
  return (c_index >= (npts + 1) / 2 ? c_index - npts : c_index);
}

/*******************************************************************************
 * \brief Convert between shifted indices (-n/2...n/2) and C indices (0...n-1).
 * \author Frederick Stein
 ******************************************************************************/
inline int convert_shifted_index_to_c_index(const int shifted_index,
                                            const int npts) {
  return (shifted_index < 0 ? npts + shifted_index : shifted_index);
}

void dscal_(const int *n, const double *da, double *dx, const int *incx);

void zdscal_(const int *n, const double *da, double complex *za,
             const int *incx);

void dcopy_(const int *n, const double *dx, const int *incx, double *dy,
            const int *incy);

void zcopy_(const int *n, const double complex *zx, const int *incx,
            double complex *zy, const int *incy);

#endif /* FFT_UTILS_H */

// EOF
