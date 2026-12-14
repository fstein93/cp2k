/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_lib_test.h"
#include "fft_utils.h"

#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "../offload/offload_runtime.h"
#include "fft_lib.h"
#include "fft_lib_cufftmp_mpi.h"

#include "../base/cp_assert.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*******************************************************************************
 * \brief Compute the linear index of a point in a batched 3D grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index(const int fft_size[3], const int x, const int y,
                              const int z, const int batch,
                              const int number_of_ffts, const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * fft_size[2] + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (fft_size[0] * fft_size[1] * fft_size[2]) + spatial;
}

/*******************************************************************************
 * \brief Compute the linear index of a point in a batched 3D complex
 * half-spectrum grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index_complex(const int fft_size[3], const int x,
                                      const int y, const int z, const int batch,
                                      const int number_of_ffts,
                                      const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * (fft_size[2] / 2 + 1) + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1)) +
                   spatial;
}

/*******************************************************************************
 * \brief Compute the linear index of a point in a padded batched 3D grid.
 * \param fft_size Size of the transform in each dimension.
 * \param x Index along the first dimension.
 * \param y Index along the second dimension.
 * \param z Index along the third dimension.
 * \param batch Index of the transform batch.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \return Linear index into the grid buffer.
 ******************************************************************************/
static inline int fft3d_index_padded(const int fft_size[3], const int x,
                                     const int y, const int z, const int batch,
                                     const int number_of_ffts,
                                     const bool transpose) {
  const int spatial = (x * fft_size[1] + y) * 2 * (fft_size[2] / 2 + 1) + z;
  return transpose
             ? spatial * number_of_ffts + batch
             : batch * (2 * fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1)) +
                   spatial;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_low(const int fft_size, const int number_of_ffts,
                          const int transpose_rs, const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(fft_size * number_of_ffts, &input_array);
  fft_allocate_complex(fft_size * number_of_ffts, &output_array);

  fft_register_1d_local(true, fft_size, number_of_ffts, transpose_rs,
                        transpose_gs, transpose_rs ? number_of_ffts : fft_size,
                        transpose_gs ? number_of_ffts : fft_size, input_array,
                        output_array);
  fft_register_1d_local(false, fft_size, number_of_ffts, transpose_gs,
                        transpose_rs, transpose_gs ? number_of_ffts : fft_size,
                        transpose_rs ? number_of_ffts : fft_size, output_array,
                        input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_local(true, fft_size, number_of_ffts, transpose_rs, transpose_gs,
               transpose_rs ? number_of_ffts : fft_size,
               transpose_gs ? number_of_ffts : fft_size, input_array,
               output_array);

  double max_error = 0.0;
  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            output_array[number_of_fft * fft_size + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-4) {
    if (my_process == 0) {
      printf("The fw 1D-FFT does not work correctly (%i %i): %f!\n", fft_size,
             number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft + number_of_fft % fft_size * number_of_ffts] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * fft_size + number_of_fft % fft_size] = 1.0;
    }
  }

  fft_1d_local(false, fft_size, number_of_ffts, transpose_gs, transpose_rs,
               transpose_gs ? number_of_ffts : fft_size,
               transpose_rs ? number_of_ffts : fft_size, output_array,
               input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index + number_of_fft * fft_size];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 1D FFT does not work correctly (%i %i): %f!\n", fft_size,
             number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 1D FFT does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend (inplace).
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_inplace_low(const int fft_size,
                                         const int number_of_ffts,
                                         const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL;
  fft_allocate_complex(fft_size * number_of_ffts, &input_array);

  fft_register_1d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        transpose ? number_of_ffts : fft_size,
                        transpose ? number_of_ffts : fft_size, input_array,
                        input_array);
  fft_register_1d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        transpose ? number_of_ffts : fft_size,
                        transpose ? number_of_ffts : fft_size, input_array,
                        input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_local(true, fft_size, number_of_ffts, transpose, transpose,
               transpose ? number_of_ffts : fft_size,
               transpose ? number_of_ffts : fft_size, input_array, input_array);

  double max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[number_of_fft * fft_size + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-4)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-4) {
    if (my_process == 0) {
      printf("The fw 1D-FFT (inplace) does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft + number_of_fft % fft_size * number_of_ffts] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft * fft_size + number_of_fft % fft_size] = 1.0;
    }
  }

  fft_1d_local(false, fft_size, number_of_ffts, transpose, transpose,
               transpose ? number_of_ffts : fft_size,
               transpose ? number_of_ffts : fft_size, input_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double complex my_value =
            input_array[index + number_of_fft * fft_size];
        const double complex ref_value =
            cexp(2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1.0e-12)
          printf("ERROR %i %i/%i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 1D FFT (inplace) does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 1D FFT (inplace) does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_r2c_low(const int fft_size,
                                     const int number_of_ffts,
                                     const int transpose_rs,
                                     const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *input_array = NULL;
  double complex *output_array = NULL;
  fft_allocate_double(2 * (fft_size / 2 + 1) * number_of_ffts, &input_array);
  fft_allocate_complex((fft_size / 2 + 1) * number_of_ffts + 4, &output_array);

  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose_rs,
                            transpose_gs,
                            transpose_rs ? number_of_ffts : fft_size,
                            transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                            input_array, output_array);
  fft_register_1d_c2r_local(
      fft_size, number_of_ffts, transpose_gs, transpose_rs,
      transpose_gs ? number_of_ffts : fft_size / 2 + 1,
      transpose_rs ? number_of_ffts : fft_size, output_array, input_array);

  memset(input_array, 0, fft_size * number_of_ffts * sizeof(double));
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) + number_of_fft * fft_size] = 1.0;
    }
  }

  fft_1d_r2c_local(fft_size, number_of_ffts, transpose_rs, transpose_gs,
                   transpose_rs ? number_of_ffts : fft_size,
                   transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                   input_array, output_array);

  double max_error = 0.0;
  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft * (fft_size / 2 + 1) + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-8) {
    if (my_process == 0) {
      printf("The fw R2C 1D-FFT does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         (fft_size / 2 + 1) * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none) collapse(2)                             \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft + index * number_of_ffts] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft * (fft_size / 2 + 1) + index] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  }

  fft_1d_c2r_local(fft_size, number_of_ffts, transpose_gs, transpose_rs,
                   transpose_gs ? number_of_ffts : fft_size / 2 + 1,
                   transpose_rs ? number_of_ffts : fft_size, output_array,
                   input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value = input_array[index + number_of_fft * fft_size];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R-1D FFT does not work correctly (%i %i): %f!\n",
             fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  fft_free_double(input_array);
  fft_free_complex(output_array);

  if (errors == 0 && my_process == 0)
    printf("The 1D R/C FFT does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_r2c_inplace_low(const int fft_size,
                                      const int number_of_ffts,
                                      const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *input_array = NULL;
  fft_allocate_double(2 * (fft_size / 2 + 1) * number_of_ffts, &input_array);
  double complex *output_array = (double complex *)input_array;

  fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                            transpose ? number_of_ffts : fft_size / 2 + 1,
                            input_array, output_array);
  fft_register_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            transpose ? number_of_ffts : fft_size / 2 + 1,
                            transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                            output_array, input_array);

  memset(input_array, 0,
         2 * (fft_size / 2 + 1) * number_of_ffts * sizeof(double));
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) * number_of_ffts + number_of_fft] =
          1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[(number_of_fft % fft_size) +
                  number_of_fft * 2 * (fft_size / 2 + 1)] = 1.0;
    }
  }

  fft_1d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                   transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                   transpose ? number_of_ffts : fft_size / 2 + 1, input_array,
                   output_array);

  double max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft + index * number_of_ffts];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        const double complex my_value =
            output_array[number_of_fft * (fft_size / 2 + 1) + index];
        const double complex ref_value =
            cexp(-2.0 * I * pi * (number_of_fft % fft_size) * index / fft_size);
        const double current_error = cabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-12)
          printf("Error %i %i / %i %i: (%f %f) (%f %f)\n", index, number_of_fft,
                 fft_size, number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-8) {
    if (my_process == 0) {
      printf(
          "The fw R2C 1D-FFT (inplace) does not work correctly (%i %i): %f!\n",
          fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         (fft_size / 2 + 1) * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none) collapse(2)                             \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft + index * number_of_ffts] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size / 2 + 1; index++) {
        output_array[number_of_fft * (fft_size / 2 + 1) + index] =
            cexp(-2.0 * I * acos(-1) * index * number_of_fft / fft_size);
      }
    }
  }

  fft_1d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   transpose ? number_of_ffts : fft_size / 2 + 1,
                   transpose ? number_of_ffts : 2 * (fft_size / 2 + 1),
                   output_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index * number_of_ffts + number_of_fft];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, my_process)                  \
    reduction(max : max_error) collapse(2)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index = 0; index < fft_size; index++) {
        const double my_value =
            input_array[index + number_of_fft * 2 * (fft_size / 2 + 1)];
        const double ref_value =
            (number_of_fft % fft_size == index ? (double)fft_size : 0.0);
        const double current_error = fabs(my_value - ref_value);
        if (my_process == 0 && current_error > 1e-4)
          printf("ERROR %i %i / %i %i : %f %f\n", number_of_fft, index,
                 number_of_ffts, fft_size, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf(
          "The bw C2R-1D FFT (inplace) does not work correctly (%i %i): %f!\n",
          fft_size, number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  fft_free_double(input_array);

  if (errors == 0 && my_process == 0)
    printf("The 1D R2C FFT (inplace) does work correctly (%i %i)!\n", fft_size,
           number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_low(const int fft_size[2],
                                 const int number_of_ffts,
                                 const int transpose_rs,
                                 const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL, *output_array = NULL;
  const int elements_per_fft = fft_size[0] * fft_size[1];
  fft_allocate_complex(elements_per_fft * number_of_ffts, &input_array);
  fft_allocate_complex(elements_per_fft * number_of_ffts, &output_array);

  fft_register_2d_local(true, fft_size, number_of_ffts, transpose_rs,
                        transpose_gs, input_array, output_array);
  fft_register_2d_local(false, fft_size, number_of_ffts, transpose_gs,
                        transpose_rs, output_array, input_array);

  memset(input_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));
  double max_error = 0.0;
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft * number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft +
                  number_of_fft * elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(true, fft_size, number_of_ffts, transpose_rs, transpose_gs,
               input_array, output_array);

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[number_of_fft +
                           (index_0 * fft_size[1] + index_1) * number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-4)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[(number_of_fft * fft_size[0] + index_0) *
                               fft_size[1] +
                           index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-3)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-3) {
    if (my_process == 0) {
      printf("The fw 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft +
                   (number_of_fft % elements_per_fft) * number_of_ffts] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * elements_per_fft +
                   number_of_fft % elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(false, fft_size, number_of_ffts, transpose_gs, transpose_rs,
               output_array, input_array);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D FFT does work correctly (%i %i/%i)!\n", fft_size[0],
           fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_inplace_low(const int fft_size[2],
                                  const int number_of_ffts,
                                  const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double complex *input_array = NULL;
  const int elements_per_fft = fft_size[0] * fft_size[1];
  fft_allocate_complex(elements_per_fft * number_of_ffts, &input_array);
  double complex *output_array = input_array;

  fft_register_2d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        input_array, output_array);
  fft_register_2d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        output_array, input_array);

  memset(input_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));
  double max_error = 0.0;
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft * number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      input_array[number_of_fft % elements_per_fft +
                  number_of_fft * elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(true, fft_size, number_of_ffts, transpose, transpose,
               input_array, output_array);

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[number_of_fft +
                           (index_0 * fft_size[1] + index_1) * number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-4)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, my_process)             \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              output_array[(number_of_fft * fft_size[0] + index_0) *
                               fft_size[1] +
                           index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1.0e-3)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-3) {
    if (my_process == 0) {
      printf(
          "The fw 2D-FFT (inplace) does not work correctly (%i %i/%i): %f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(output_array, 0,
         elements_per_fft * number_of_ffts * sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft +
                   (number_of_fft % elements_per_fft) * number_of_ffts] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(output_array, elements_per_fft, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      output_array[number_of_fft * elements_per_fft +
                   number_of_fft % elements_per_fft] = 1.0;
    }
  }

  fft_2d_local(false, fft_size, number_of_ffts, transpose, transpose,
               output_array, input_array);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double complex my_value =
              input_array[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double complex ref_value = cexp(
              2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-12)
            printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                   number_of_fft, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf(
          "The bw 2D-FFT (inplace) does not work correctly (%i %i/%i): %f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D FFT (inplace) does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_rs Whether the real-space array uses the transposed layout.
 * \param transpose_gs Whether the reciprocal-space array uses the transposed
 * layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_r2c_low(const int fft_size[2],
                                     const int number_of_ffts,
                                     const int transpose_rs,
                                     const int transpose_gs) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *real_buffer = NULL;
  double complex *complex_buffer = NULL;
  fft_allocate_double(2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                      &real_buffer);
  fft_allocate_complex((fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                       &complex_buffer);

  fft_register_2d_r2c_local(fft_size, number_of_ffts, transpose_rs,
                            transpose_gs, real_buffer, complex_buffer);
  fft_register_2d_c2r_local(fft_size, number_of_ffts, transpose_gs,
                            transpose_rs, complex_buffer, real_buffer);

  memset(real_buffer, 0,
         2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts *
             sizeof(double));

  double max_error = 0.0;
  // Check the forward FFT
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * fft_size[1] +
                   number_of_fft % fft_size[1]) *
                      number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * fft_size[1] +
                   number_of_fft % fft_size[1]) +
                  number_of_fft * (fft_size[0] * fft_size[1])] = 1.0;
    }
  }

  fft_2d_r2c_local(fft_size, number_of_ffts, transpose_rs, transpose_gs,
                   real_buffer, complex_buffer);

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft +
                             (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                                 number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft * fft_size[0] *
                                 (fft_size[1] / 2 + 1) +
                             index_0 * (fft_size[1] / 2 + 1) + index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw R2C 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(complex_buffer, 0,
         fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts *
             sizeof(double complex));

  if (transpose_gs) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft +
                         (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                             number_of_ffts] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft * fft_size[0] * (fft_size[1] / 2 + 1) +
                         index_0 * (fft_size[1] / 2 + 1) + index_1] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  }

  fft_2d_c2r_local(fft_size, number_of_ffts, transpose_gs, transpose_rs,
                   complex_buffer, real_buffer);

  max_error = 0.0;
  if (transpose_rs) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
        for (int number_of_fft = 0; number_of_fft < number_of_ffts;
             number_of_fft++) {
          const double my_value =
              real_buffer[(index_0 * fft_size[1] + index_1) * number_of_ffts +
                          number_of_fft];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          const double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double my_value =
              real_buffer[index_0 * fft_size[1] + index_1 +
                          number_of_fft * fft_size[0] * fft_size[1]];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(real_buffer);
  fft_free_complex(complex_buffer);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R 2D-FFT does not work correctly (%i %i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D R2C/C2R FFT does work correctly (%i %i/%i)!\n", fft_size[0],
           fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_r2c_inplace_low(const int fft_size[2],
                                      const int number_of_ffts,
                                      const int transpose) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);

  double *real_buffer = NULL;
  fft_allocate_double(2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts,
                      &real_buffer);
  double complex *complex_buffer = (double complex *)real_buffer;

  fft_register_2d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            real_buffer, complex_buffer);
  fft_register_2d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            complex_buffer, real_buffer);

  memset(real_buffer, 0,
         2 * (fft_size[1] / 2 + 1) * fft_size[0] * number_of_ffts *
             sizeof(double));

  double max_error = 0.0;
  // Check the forward FFT
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * 2 *
                       (fft_size[1] / 2 + 1) +
                   number_of_fft % fft_size[1]) *
                      number_of_ffts +
                  number_of_fft] = 1.0;
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      real_buffer[(number_of_fft / fft_size[1] % fft_size[0] * 2 *
                       (fft_size[1] / 2 + 1) +
                   number_of_fft % fft_size[1]) +
                  number_of_fft * (fft_size[0] * 2 * (fft_size[1] / 2 + 1))] =
          1.0;
    }
  }

  fft_2d_r2c_local(fft_size, number_of_ffts, transpose, transpose, real_buffer,
                   complex_buffer);

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft +
                             (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                                 number_of_ffts];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi, my_process)           \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          const double complex my_value =
              complex_buffer[number_of_fft * fft_size[0] *
                                 (fft_size[1] / 2 + 1) +
                             index_0 * (fft_size[1] / 2 + 1) + index_1];
          const double complex ref_value = cexp(
              -2.0 * I * pi *
              ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
               (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
          double current_error = cabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_0,
                   index_1, number_of_fft, fft_size[0], fft_size[1],
                   number_of_ffts, creal(my_value), cimag(my_value),
                   creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw R2C 2D-FFT (inplace) does not work correctly (%i %i/%i): "
             "%f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  // Check the backward FFT
  memset(complex_buffer, 0,
         fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts *
             sizeof(double complex));

  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft +
                         (index_0 * (fft_size[1] / 2 + 1) + index_1) *
                             number_of_ffts] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, number_of_ffts, pi)                       \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1] / 2 + 1; index_1++) {
          complex_buffer[number_of_fft * fft_size[0] * (fft_size[1] / 2 + 1) +
                         index_0 * (fft_size[1] / 2 + 1) + index_1] =
              cexp(-2.0 * I * pi *
                   ((double)(number_of_fft / fft_size[1]) * index_0 /
                        fft_size[0] +
                    (double)(number_of_fft % fft_size[1]) * index_1 /
                        fft_size[1]));
        }
      }
    }
  }

  fft_2d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   complex_buffer, real_buffer);

  max_error = 0.0;
  if (transpose) {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
        for (int number_of_fft = 0; number_of_fft < number_of_ffts;
             number_of_fft++) {
          const double my_value =
              real_buffer[(index_0 * 2 * (fft_size[1] / 2 + 1) + index_1) *
                              number_of_ffts +
                          number_of_fft];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          const double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  } else {
#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, number_of_ffts, pi, my_process)              \
    reduction(max : max_error) collapse(3)
    for (int number_of_fft = 0; number_of_fft < number_of_ffts;
         number_of_fft++) {
      for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
        for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
          const double my_value =
              real_buffer[index_0 * 2 * (fft_size[1] / 2 + 1) + index_1 +
                          number_of_fft * fft_size[0] * 2 *
                              (fft_size[1] / 2 + 1)];
          const double ref_value =
              index_0 == number_of_fft / fft_size[1] % fft_size[0] &&
                      index_1 == number_of_fft % fft_size[1]
                  ? (double)(fft_size[0] * fft_size[1])
                  : 0.0;
          double current_error = fabs(my_value - ref_value);
          if (my_process == 0 && current_error > 1e-6)
            printf("Error %i %i %i/%i %i %i: %f %f\n", index_0, index_1,
                   number_of_fft, fft_size[0], fft_size[1], number_of_ffts,
                   my_value, ref_value);
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(real_buffer);

  if (max_error > 1e-8) {
    if (my_process == 0) {
      printf("The bw C2R 2D-FFT (inplace) does not work correctly (%i %i/%i): "
             "%f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 2D R2C/C2R FFT (inplace) does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_low(const int fft_size[3], const int test_every,
                          const bool transpose_in, const bool transpose_out) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(volume * number_of_ffts, &input_array);
  fft_allocate_complex(volume * number_of_ffts, &output_array);

  fft_register_3d_local(true, fft_size, number_of_ffts, transpose_in,
                        transpose_out, input_array, output_array);
  fft_register_3d_local(false, fft_size, number_of_ffts, transpose_out,
                        transpose_in, output_array, input_array);

  double max_error = 0.0;
  memset(input_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        input_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                transpose_in)] = 1.0;
      }
    }
  }
  fft_3d_local(true, fft_size, number_of_ffts, transpose_in, transpose_out,
               input_array, output_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(output_array, fft_size, pi, my_process, volume, number_of_ffts)     \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = output_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_out)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf("The fw 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
  memset(output_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        output_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                 transpose_out)] = 1.0;
      }
    }
  }
  fft_3d_local(false, fft_size, number_of_ffts, transpose_out, transpose_in,
               output_array, input_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(input_array, fft_size, pi, my_process, volume, number_of_ffts)      \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = input_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_in)];
              const double complex ref_value =
                  cexp(2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("Error %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf("The bw 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT does work correctly (%i %i %i)!\n", fft_size[0],
           fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_inplace_low(const int fft_size[3],
                                         const int test_every,
                                         const bool transpose) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double complex *input_array = NULL;
  fft_allocate_complex(volume * number_of_ffts, &input_array);
  double complex *output_array = input_array;

  fft_register_3d_local(true, fft_size, number_of_ffts, transpose, transpose,
                        input_array, output_array);
  fft_register_3d_local(false, fft_size, number_of_ffts, transpose, transpose,
                        output_array, input_array);

  double max_error = 0.0;
  memset(input_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        input_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                transpose)] = 1.0;
      }
    }
  }
  fft_3d_local(true, fft_size, number_of_ffts, transpose, transpose,
               input_array, output_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(output_array, fft_size, pi, volume, number_of_ffts)                 \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = output_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              max_error = fmax(max_error, cabs(my_value - ref_value));
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-12) {
    if (my_process == 0) {
      printf(
          "The fw 3D-FFT (inplace) does not work correctly (%i %i %i): %f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
  memset(output_array, 0, volume * number_of_ffts * sizeof(double complex));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        output_array[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                 transpose)] = 1.0;
      }
    }
  }
  fft_3d_local(false, fft_size, number_of_ffts, transpose, transpose,
               output_array, input_array);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(input_array, fft_size, pi, volume, number_of_ffts)                  \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value = input_array[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              max_error = fmax(max_error, cabs(my_value - ref_value));
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_complex(input_array);

  if (max_error > 1e-12) {
    if (my_process == 0) {
      printf(
          "The bw 3D-FFT (inplace) does not work correctly (%i %i %i): %f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT (inplace) does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_r2c_low(const int fft_size[3],
                                     const int test_every,
                                     const bool transpose_in,
                                     const bool transpose_out) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int complex_volume = fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1);
  const int number_of_ffts = (volume + test_every - 1) / test_every;

  double *double_buffer = NULL;
  double complex *complex_buffer = NULL;
  fft_allocate_double(volume * number_of_ffts, &double_buffer);
  fft_allocate_complex(complex_volume * number_of_ffts, &complex_buffer);

  fft_register_3d_r2c_local(fft_size, number_of_ffts, transpose_in,
                            transpose_out, double_buffer, complex_buffer);
  fft_register_3d_c2r_local(fft_size, number_of_ffts, transpose_out,
                            transpose_in, complex_buffer, double_buffer);

  double max_error = 0.0;
  memset(double_buffer, 0, volume * number_of_ffts * sizeof(double));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int index = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (index % test_every != 0)
          continue;
        const int batch = index / test_every;
        double_buffer[fft3d_index(fft_size, mx, my, mz, batch, number_of_ffts,
                                  transpose_in)] = 1.0;
      }
    }
  }
  fft_3d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out,
                   double_buffer, complex_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(complex_buffer, fft_size, pi, my_process, volume, complex_volume,   \
               number_of_ffts) reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              const double complex my_value =
                  complex_buffer[fft3d_index_complex(fft_size, nx, ny, nz,
                                                     batch, number_of_ffts,
                                                     transpose_out)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-6) {
    if (my_process == 0) {
      printf("The fw R2C 3D-FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250200 &&     \
    __INTEL_LLVM_COMPILER < 20260200
            // Affected icx versions can overwrite kz=0 when vectorizing.
#pragma clang loop vectorize(disable)
#endif
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              complex_buffer[fft3d_index_complex(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_out)] =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
            }
          }
        }
      }
    }
  }
  fft_3d_c2r_local(fft_size, number_of_ffts, transpose_out, transpose_in,
                   complex_buffer, double_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose_in, transpose_out)                                  \
    shared(double_buffer, fft_size, volume, number_of_ffts, my_process)        \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double my_value = double_buffer[fft3d_index(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose_in)];
              const double ref_value =
                  (nx == mx && ny == my && nz == mz) ? (double)volume : 0.0;
              const double current_error = fabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: %f %f\n", nx, ny, nz, mx, my,
                       mz, my_value, ref_value);
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(double_buffer);
  fft_free_complex(complex_buffer);

  if (max_error > 1e-6) {
    if (my_process == 0) {
      printf("The bw 3D C2R FFT does not work correctly (%i %i %i): %f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C/C2R FFT does work correctly (%i %i %i)!\n", fft_size[0],
           fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \param fft_size Size of the transform in each dimension.
 * \param test_every Stride selecting the basis vectors to test.
 * \param transpose Whether the array uses the transposed layout.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_r2c_inplace_low(const int fft_size[3],
                                      const int test_every,
                                      const bool transpose) {
  cp_assert(test_every > 0);
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  const double pi = acos(-1);
  const int volume = product3(fft_size);
  const int complex_volume = fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1);
  const int number_of_ffts = (volume + test_every - 1) / test_every;
  const int buffer_size = complex_volume * number_of_ffts;
  double *double_buffer = NULL;
  fft_allocate_double(2 * buffer_size, &double_buffer);
  double complex *complex_buffer = (double complex *)double_buffer;

  fft_register_3d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                            double_buffer, complex_buffer);
  fft_register_3d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                            complex_buffer, double_buffer);

  double max_error = 0.0;
  memset(double_buffer, 0, 2 * buffer_size * sizeof(double));
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        double_buffer[fft3d_index_padded(fft_size, mx, my, mz, batch,
                                         number_of_ffts, transpose)] = 1.0;
      }
    }
  }
  fft_3d_r2c_local(fft_size, number_of_ffts, transpose, transpose,
                   double_buffer, complex_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose) shared(complex_buffer, fft_size, pi, my_process,   \
                                       complex_volume, number_of_ffts)         \
    reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              const double complex my_value =
                  complex_buffer[fft3d_index_complex(
                      fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              const double current_error = cabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", nx, ny, nz,
                       mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  if (max_error > 1.0e-6) {
    if (my_process == 0) {
      printf("The fw R2C 3D-FFT (inplace) does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  max_error = 0.0;
#pragma omp parallel for collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20250200 &&     \
    __INTEL_LLVM_COMPILER < 20260200
            // Affected icx versions can overwrite kz=0 when vectorizing.
#pragma clang loop vectorize(disable)
#endif
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              complex_buffer[fft3d_index_complex(fft_size, nx, ny, nz, batch,
                                                 number_of_ffts, transpose)] =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
            }
          }
        }
      }
    }
  }
  fft_3d_c2r_local(fft_size, number_of_ffts, transpose, transpose,
                   complex_buffer, double_buffer);

#pragma omp parallel for default(none) firstprivate(test_every)                \
    firstprivate(transpose)                                                    \
    shared(double_buffer, fft_size, volume, complex_volume, number_of_ffts,    \
               my_process) reduction(max : max_error) collapse(3)
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        const int basis = (mx * fft_size[1] + my) * fft_size[2] + mz;
        if (basis % test_every != 0)
          continue;
        const int batch = basis / test_every;
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double my_value = double_buffer[fft3d_index_padded(
                  fft_size, nx, ny, nz, batch, number_of_ffts, transpose)];
              const double ref_value =
                  (nx == mx && ny == my && nz == mz) ? (double)volume : 0.0;
              const double current_error = fabs(my_value - ref_value);
              if (my_process == 0 && current_error > 1e-6)
                printf("ERROR %i %i %i/%i %i %i: %f %f\n", nx, ny, nz, mx, my,
                       mz, my_value, ref_value);
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);

  fft_free_double(double_buffer);

  if (max_error > 1e-6) {
    if (my_process == 0) {
      printf("The bw 3D C2R FFT (inplace) does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
      fflush(stdout);
    }
    errors++;
  }

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C/C2R FFT (inplace) does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 1D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_omp(void) {
  const int fft_size = 15;
  const int number_of_ffts = 2;
  int errors = 0;

#pragma omp parallel default(none) shared(errors, fft_size, number_of_ffts)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(fft_size * number_of_ffts, &input);
    fft_allocate_complex(fft_size * number_of_ffts, &output);
    fft_allocate_complex(fft_size * number_of_ffts, &reference);
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      input[i] = cexp(I * (0.11 * (i + 1) + 0.37 * thread_id));
    memcpy(reference, input,
           fft_size * number_of_ffts * sizeof(double complex));

    fft_register_1d_local(true, fft_size, number_of_ffts, false, false,
                          fft_size, fft_size, input, output);
    fft_register_1d_local(false, fft_size, number_of_ffts, false, false,
                          fft_size, fft_size, output, input);
    memcpy(input, reference,
           fft_size * number_of_ffts * sizeof(double complex));
    fft_1d_local(true, fft_size, number_of_ffts, false, false, fft_size,
                 fft_size, input, output);
    fft_1d_local(false, fft_size, number_of_ffts, false, false, fft_size,
                 fft_size, output, input);

    int thread_errors = 0;
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      if (cabs(input[i] - (double)fft_size * reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 1D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_1d_local_omp_r2c(void) {
  const int fft_size = 15;
  const int number_of_ffts = 2;
  const int complex_size = fft_size / 2 + 1;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(fft_size * number_of_ffts, &input);
    fft_allocate_double(fft_size * number_of_ffts, &reference);
    fft_allocate_complex(complex_size * number_of_ffts, &output);
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      input[i] = sin(0.13 * (i + 1) + 0.29 * thread_id);
    memcpy(reference, input, fft_size * number_of_ffts * sizeof(double));

    fft_register_1d_r2c_local(fft_size, number_of_ffts, false, false, fft_size,
                              complex_size, input, output);
    fft_register_1d_c2r_local(fft_size, number_of_ffts, false, false,
                              complex_size, fft_size, output, input);
    memcpy(input, reference, fft_size * number_of_ffts * sizeof(double));
    fft_1d_r2c_local(fft_size, number_of_ffts, false, false, fft_size,
                     complex_size, input, output);
    fft_1d_c2r_local(fft_size, number_of_ffts, false, false, complex_size,
                     fft_size, output, input);

    int thread_errors = 0;
    for (int i = 0; i < fft_size * number_of_ffts; i++)
      if (fabs(input[i] - (double)fft_size * reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 2D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_omp(void) {
  const int fft_size[2] = {8, 9};
  const int number_of_ffts = 2;
  const int total_size = fft_size[0] * fft_size[1] * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, total_size)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(total_size, &input);
    fft_allocate_complex(total_size, &output);
    fft_allocate_complex(total_size, &reference);
    for (int i = 0; i < total_size; i++)
      input[i] = cexp(I * (0.09 * (i + 1) + 0.31 * thread_id));
    memcpy(reference, input, total_size * sizeof(double complex));

    fft_register_2d_local(true, fft_size, number_of_ffts, false, false, input,
                          output);
    fft_register_2d_local(false, fft_size, number_of_ffts, false, false, output,
                          input);
    memcpy(input, reference, total_size * sizeof(double complex));
    fft_2d_local(true, fft_size, number_of_ffts, false, false, input, output);
    fft_2d_local(false, fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < total_size; i++)
      if (cabs(input[i] - (double)(fft_size[0] * fft_size[1]) * reference[i]) >
          1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 2D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_local_omp_r2c(void) {
  const int fft_size[2] = {8, 9};
  const int number_of_ffts = 2;
  const int real_size = fft_size[0] * fft_size[1] * number_of_ffts;
  const int complex_size = fft_size[0] * (fft_size[1] / 2 + 1) * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, real_size, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(real_size, &input);
    fft_allocate_double(real_size, &reference);
    fft_allocate_complex(complex_size, &output);
    for (int i = 0; i < real_size; i++)
      input[i] = cos(0.08 * (i + 1) + 0.23 * thread_id);
    memcpy(reference, input, real_size * sizeof(double));

    fft_register_2d_r2c_local(fft_size, number_of_ffts, false, false, input,
                              output);
    fft_register_2d_c2r_local(fft_size, number_of_ffts, false, false, output,
                              input);
    memcpy(input, reference, real_size * sizeof(double));
    fft_2d_r2c_local(fft_size, number_of_ffts, false, false, input, output);
    fft_2d_c2r_local(fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < real_size; i++)
      if (fabs(input[i] - (double)(fft_size[0] * fft_size[1]) * reference[i]) >
          1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 3D C2C FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_omp(void) {
  const int fft_size[3] = {5, 4, 6};
  const int number_of_ffts = 2;
  const int total_size =
      fft_size[0] * fft_size[1] * fft_size[2] * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, total_size)
  {
    const int thread_id = omp_get_thread_num();
    double complex *input = NULL, *output = NULL, *reference = NULL;
    fft_allocate_complex(total_size, &input);
    fft_allocate_complex(total_size, &output);
    fft_allocate_complex(total_size, &reference);
    for (int i = 0; i < total_size; i++)
      input[i] = cexp(I * (0.07 * (i + 1) + 0.27 * thread_id));
    memcpy(reference, input, total_size * sizeof(double complex));

    fft_register_3d_local(true, fft_size, number_of_ffts, false, false, input,
                          output);
    fft_register_3d_local(false, fft_size, number_of_ffts, false, false, output,
                          input);
    memcpy(input, reference, total_size * sizeof(double complex));
    fft_3d_local(true, fft_size, number_of_ffts, false, false, input, output);
    fft_3d_local(false, fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < total_size; i++)
      if (cabs(input[i] - (double)(fft_size[0] * fft_size[1] * fft_size[2]) *
                              reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_complex(input);
    fft_free_complex(output);
    fft_free_complex(reference);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Test concurrent 3D R2C/C2R FFTs from independent OpenMP threads.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_local_omp_r2c(void) {
  const int fft_size[3] = {5, 4, 6};
  const int number_of_ffts = 2;
  const int real_size =
      fft_size[0] * fft_size[1] * fft_size[2] * number_of_ffts;
  const int complex_size =
      fft_size[0] * fft_size[1] * (fft_size[2] / 2 + 1) * number_of_ffts;
  int errors = 0;

#pragma omp parallel default(none)                                             \
    shared(errors, fft_size, number_of_ffts, real_size, complex_size)
  {
    const int thread_id = omp_get_thread_num();
    double *input = NULL, *reference = NULL;
    double complex *output = NULL;
    fft_allocate_double(real_size, &input);
    fft_allocate_double(real_size, &reference);
    fft_allocate_complex(complex_size, &output);
    for (int i = 0; i < real_size; i++)
      input[i] = sin(0.06 * (i + 1) + 0.19 * thread_id);
    memcpy(reference, input, real_size * sizeof(double));

    fft_register_3d_r2c_local(fft_size, number_of_ffts, false, false, input,
                              output);
    fft_register_3d_c2r_local(fft_size, number_of_ffts, false, false, output,
                              input);
    memcpy(input, reference, real_size * sizeof(double));
    fft_3d_r2c_local(fft_size, number_of_ffts, false, false, input, output);
    fft_3d_c2r_local(fft_size, number_of_ffts, false, false, output, input);

    int thread_errors = 0;
    for (int i = 0; i < real_size; i++)
      if (fabs(input[i] - (double)(fft_size[0] * fft_size[1] * fft_size[2]) *
                              reference[i]) > 1.0E-8)
        thread_errors = 1;

    fft_free_double(input);
    fft_free_double(reference);
    fft_free_complex(output);
#pragma omp atomic
    errors += thread_errors;
  }
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend (1-3D).
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_local(void) {
  int errors = 0;

  clock_t begin = clock();
  errors += fft_test_1d_local_low(15, 13, true, true);
  errors += fft_test_1d_local_low(9, 11, true, false);
  errors += fft_test_1d_local_low(10, 14, false, true);
  errors += fft_test_1d_local_low(14, 13, false, false);

  errors += fft_test_1d_local_inplace_low(15, 13, true);
  errors += fft_test_1d_local_inplace_low(14, 13, false);

  errors += fft_test_1d_local_r2c_low(15, 13, true, false);
  errors += fft_test_1d_local_r2c_low(9, 11, false, false);
  errors += fft_test_1d_local_r2c_low(10, 14, false, true);
  errors += fft_test_1d_local_r2c_low(14, 13, true, true);

  errors += fft_test_1d_local_r2c_inplace_low(15, 11, false);
  errors += fft_test_1d_local_r2c_inplace_low(14, 13, true);

  errors += fft_test_2d_local_low((const int[2]){10, 10}, 10, true, true);
  errors += fft_test_2d_local_low((const int[2]){8, 9}, 10, true, false);
  errors += fft_test_2d_local_low((const int[2]){7, 10}, 11, false, true);
  errors += fft_test_2d_local_low((const int[2]){6, 7}, 10, false, false);

  errors += fft_test_2d_local_inplace_low((const int[2]){8, 9}, 10, true);
  errors += fft_test_2d_local_inplace_low((const int[2]){7, 10}, 11, false);

  errors += fft_test_2d_local_r2c_low((const int[2]){10, 10}, 10, true, true);
  errors += fft_test_2d_local_r2c_low((const int[2]){8, 9}, 10, true, false);
  errors += fft_test_2d_local_r2c_low((const int[2]){7, 10}, 10, false, true);
  errors += fft_test_2d_local_r2c_low((const int[2]){6, 7}, 11, false, false);

  errors += fft_test_2d_local_r2c_inplace_low((const int[2]){8, 9}, 10, true);
  errors += fft_test_2d_local_r2c_inplace_low((const int[2]){7, 10}, 10, false);

  // Reduce tests to ca 10 per set
  errors += fft_test_3d_local_low((const int[3]){8, 8, 8}, 10, false, false);
  errors += fft_test_3d_local_low((const int[3]){7, 5, 3}, 10, true, true);

  errors += fft_test_3d_local_inplace_low((const int[3]){8, 8, 8}, 10, false);
  errors += fft_test_3d_local_inplace_low((const int[3]){7, 5, 3}, 10, true);

  errors +=
      fft_test_3d_local_r2c_low((const int[3]){8, 8, 8}, 10, false, false);
  errors += fft_test_3d_local_r2c_low((const int[3]){7, 5, 3}, 10, true, true);

  errors +=
      fft_test_3d_local_r2c_inplace_low((const int[3]){8, 8, 8}, 10, false);
  errors +=
      fft_test_3d_local_r2c_inplace_low((const int[3]){7, 5, 3}, 10, true);

  errors += fft_test_1d_local_omp();
  errors += fft_test_1d_local_omp_r2c();
  errors += fft_test_2d_local_omp();
  errors += fft_test_2d_local_omp_r2c();
  errors += fft_test_3d_local_omp();
  errors += fft_test_3d_local_omp_r2c();

  clock_t end = clock();
  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0)
    printf("Time to test local FFTs: %f\n",
           (double)(end - begin) / CLOCKS_PER_SEC);

  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_distributed_low(const int fft_size[2],
                                const int number_of_ffts) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);

  int local_n0, local_n0_start;
  int local_n1, local_n1_start;
  const int buffer_size =
      fft_2d_distributed_sizes(fft_size, number_of_ffts, comm, &local_n0,
                               &local_n0_start, &local_n1, &local_n1_start);

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(buffer_size, &input_array);
  fft_allocate_complex(buffer_size, &output_array);

  fft_register_2d_distributed(true, fft_size, number_of_ffts, comm, input_array,
                              output_array);
  fft_register_2d_distributed(false, fft_size, number_of_ffts, comm,
                              input_array, output_array);

  memset(input_array, 0, buffer_size * sizeof(double complex));
  double max_error = 0.0;
  // Check the forward FFT
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, local_n0, local_n0_start)
  for (int number_of_fft = 0; number_of_fft < number_of_ffts; number_of_fft++) {
    const int index_0 = number_of_fft / fft_size[1] % fft_size[0];
    const int index_1 = number_of_fft % fft_size[1];
    if (index_0 >= local_n0_start && index_0 < local_n0_start + local_n0) {
      input_array[number_of_fft +
                  ((index_0 - local_n0_start) * fft_size[1] + index_1) *
                      number_of_ffts] = 1.0;
    }
  }

  fft_2d_distributed(true, fft_size, number_of_ffts, comm, input_array,
                     output_array);

#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, local_n1,               \
               local_n1_start) reduction(max : max_error) collapse(3)
  for (int number_of_fft = 0; number_of_fft < number_of_ffts; number_of_fft++) {
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int index_1 = 0; index_1 < local_n1; index_1++) {
        const double complex my_value =
            output_array[number_of_fft +
                         (index_1 * fft_size[0] + index_0) * number_of_ffts];
        const double complex ref_value = cexp(
            -2.0 * I * pi *
            ((double)(number_of_fft / fft_size[1]) * index_0 / fft_size[0] +
             (double)(number_of_fft % fft_size[1]) *
                 (index_1 + local_n1_start) / fft_size[1]));
        double current_error = cabs(my_value - ref_value);
        if (current_error > 1e-12)
          printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                 number_of_fft, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf("The distributed fw 2D-FFT does not work correctly (%i %i/%i): "
             "%f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
    errors++;
  }

  // Check the backward FFT
  memset(input_array, 0, buffer_size * sizeof(double complex));
  memset(output_array, 0, buffer_size * sizeof(double complex));
  // Check the forward FFT
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, local_n1, local_n1_start)
  for (int number_of_fft = 0; number_of_fft < number_of_ffts; number_of_fft++) {
    const int index_0 = number_of_fft / fft_size[1];
    const int index_1 = number_of_fft % fft_size[1];
    if (index_1 >= local_n1_start && index_1 < local_n1_start + local_n1) {
      input_array[number_of_fft +
                  ((index_1 - local_n1_start) * fft_size[0] + index_0) *
                      number_of_ffts] = 1.0;
    }
  }

  fft_2d_distributed(false, fft_size, number_of_ffts, comm, input_array,
                     output_array);

#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, local_n0,               \
               local_n0_start) reduction(max : max_error) collapse(3)
  for (int number_of_fft = 0; number_of_fft < number_of_ffts; number_of_fft++) {
    for (int index_0 = 0; index_0 < local_n0; index_0++) {
      for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
        const double complex my_value =
            output_array[number_of_fft +
                         (index_0 * fft_size[1] + index_1) * number_of_ffts];
        const double complex ref_value = cexp(
            2.0 * I * pi *
            ((double)(number_of_fft / fft_size[1]) *
                 (index_0 + local_n0_start) / fft_size[0] +
             (double)(number_of_fft % fft_size[1]) * index_1 / fft_size[1]));
        double current_error = cabs(my_value - ref_value);
        if (current_error > 1e-12)
          printf("Error %i %i %i: (%f %f) (%f %f)\n", index_0, index_1,
                 number_of_fft, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf(
          "The distributed bw 2D-FFT does not work correctly (%i %i/%i): %f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
    errors++;
  }

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (errors == 0 && my_process == 0)
    printf("The distributed 2D FFT does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_2d_distributed_r2c_low(const int fft_size[2],
                                    const int number_of_ffts) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);

  int local_n0, local_n0_start;
  int local_n1, local_n1_start;
  const int buffer_size =
      fft_2d_distributed_sizes_r2c(fft_size, number_of_ffts, comm, &local_n0,
                                   &local_n0_start, &local_n1, &local_n1_start);

  double *input_array = NULL;
  double complex *output_array = NULL;
  fft_allocate_double(2 * buffer_size, &input_array);
  fft_allocate_complex(buffer_size, &output_array);

  fft_register_2d_r2c_distributed(fft_size, number_of_ffts, comm, input_array,
                                  output_array);
  fft_register_2d_c2r_distributed(fft_size, number_of_ffts, comm, output_array,
                                  input_array);

  double max_error = 0.0;
  // Check the forward FFT
  memset(input_array, 0, 2 * buffer_size * sizeof(double));
  memset(output_array, 0, buffer_size * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, local_n0, local_n0_start,    \
               my_process)
  for (int number_of_fft = 0; number_of_fft < number_of_ffts; number_of_fft++) {
    const int index_0 = (number_of_fft / fft_size[1]) % fft_size[0];
    const int index_1 = number_of_fft % fft_size[1];
    if (index_0 >= local_n0_start && index_0 < local_n0_start + local_n0) {
      input_array[((index_0 - local_n0_start) * (fft_size[1] / 2 + 1) * 2 +
                   index_1) *
                      number_of_ffts +
                  number_of_fft] = 1.0;
    }
  }

  fft_2d_r2c_distributed(fft_size, number_of_ffts, comm, input_array,
                         output_array);

#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, local_n1,               \
               local_n1_start, my_process) reduction(max : max_error)          \
    collapse(3)
  for (int index_1 = 0; index_1 < local_n1; index_1++) {
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int number_of_fft = 0; number_of_fft < number_of_ffts;
           number_of_fft++) {
        const double complex my_value =
            output_array[(index_1 * fft_size[0] + index_0) * number_of_ffts +
                         number_of_fft];
        const double complex ref_value =
            cexp(-2.0 * I * pi *
                 ((double)((number_of_fft / fft_size[1]) % fft_size[0]) *
                      index_0 / fft_size[0] +
                  (double)(number_of_fft % fft_size[1]) *
                      (index_1 + local_n1_start) / fft_size[1]));
        double current_error = cabs(my_value - ref_value);
        if (current_error > 1e-12)
          printf("%i Error %i %i %i / %i %i %i: (%f %f) (%f %f)\n", my_process,
                 index_0, index_1 + local_n1_start, number_of_fft, fft_size[0],
                 fft_size[1], number_of_ffts, creal(my_value), cimag(my_value),
                 creal(ref_value), cimag(ref_value));
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf(
          "The distributed fw R2C 2D-FFT does not work correctly (%i %i/%i): "
          "%f!\n",
          fft_size[0], fft_size[1], number_of_ffts, max_error);
    fflush(stdout);
    cp_mpi_barrier(comm);
    errors++;
  }

  // Check the backward FFT
  memset(input_array, 0, 2 * buffer_size * sizeof(double));
  memset(output_array, 0, buffer_size * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, number_of_ffts, pi, local_n1,               \
               local_n1_start) reduction(max : max_error) collapse(3)
  for (int index_1 = 0; index_1 < local_n1; index_1++) {
    for (int index_0 = 0; index_0 < fft_size[0]; index_0++) {
      for (int number_of_fft = 0; number_of_fft < number_of_ffts;
           number_of_fft++) {
        output_array[number_of_fft +
                     (index_1 * fft_size[0] + index_0) * number_of_ffts] =
            cexp(-2.0 * I * pi *
                 ((double)((number_of_fft / fft_size[1]) % fft_size[0]) *
                      index_0 / fft_size[0] +
                  (double)(number_of_fft % fft_size[1]) *
                      (index_1 + local_n1_start) / fft_size[1]));
      }
    }
  }

  fft_2d_c2r_distributed(fft_size, number_of_ffts, comm, output_array,
                         input_array);

#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, number_of_ffts, pi, local_n0,                \
               local_n0_start) reduction(max : max_error) collapse(3)
  for (int index_0 = 0; index_0 < local_n0; index_0++) {
    for (int index_1 = 0; index_1 < fft_size[1]; index_1++) {
      for (int number_of_fft = 0; number_of_fft < number_of_ffts;
           number_of_fft++) {
        const double my_value =
            input_array[number_of_fft +
                        (index_0 * (fft_size[1] / 2 + 1) * 2 + index_1) *
                            number_of_ffts];
        const double ref_value =
            (index_0 + local_n0_start ==
                 (number_of_fft / fft_size[1]) % fft_size[0] &&
             index_1 == number_of_fft % fft_size[1])
                ? (double)(fft_size[0] * fft_size[1])
                : 0.0;
        double current_error = fabs(my_value - ref_value);
        if (current_error > 1e-12)
          printf("Error %i %i %i / %i %i %i: %f %f\n", index_0 + local_n0_start,
                 index_1, number_of_fft, fft_size[0], fft_size[1],
                 number_of_ffts, my_value, ref_value);
        max_error = fmax(max_error, current_error);
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The distributed bw C2R 2D-FFT does not work correctly (%i "
             "%i/%i): %f!\n",
             fft_size[0], fft_size[1], number_of_ffts, max_error);
    errors++;
  }

  fft_free_double(input_array);
  fft_free_complex(output_array);

  if (errors == 0 && my_process == 0)
    printf("The distributed 2D R2C/C2R FFT does work correctly (%i %i/%i)!\n",
           fft_size[0], fft_size[1], number_of_ffts);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_distributed_low(const int fft_size[3],
                                       const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);

  int local_n2, local_n2_start;
  int local_n1, local_n1_start;
  const int buffer_size = fft_3d_distributed_sizes(
      (const int[3]){fft_size[2], fft_size[1], fft_size[0]}, comm, &local_n2,
      &local_n2_start, &local_n1, &local_n1_start);

  double complex *input_array = NULL, *output_array = NULL;
  fft_allocate_complex(buffer_size, &input_array);
  fft_allocate_complex(buffer_size, &output_array);

  fft_register_3d_distributed(
      true, (const int[3]){fft_size[2], fft_size[1], fft_size[0]}, comm,
      input_array, output_array);
  fft_register_3d_distributed(
      false, (const int[3]){fft_size[2], fft_size[1], fft_size[0]}, comm,
      output_array, input_array);

  double max_error = 0.0;
  int number_of_tests = 0;
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(input_array, 0, buffer_size * sizeof(double complex));
        if (mz >= local_n2_start && mz < local_n2_start + local_n2)
          input_array[(mz - local_n2_start) * fft_size[0] * fft_size[1] +
                      my * fft_size[0] + mx] = 1.0;
        fft_3d_distributed(
            true, (const int[3]){fft_size[2], fft_size[1], fft_size[0]}, comm,
            input_array, output_array);

#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_size, pi, mx, my, mz, local_n1, local_n1_start)   \
    reduction(max : max_error) collapse(3)
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < local_n1; ny++) {
            for (int nz = 0; nz < fft_size[2]; nz++) {
              const double complex my_value =
                  output_array[ny * fft_size[0] * fft_size[2] +
                               nz * fft_size[0] + nx];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * (ny + local_n1_start) / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              double current_error = cabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("Error %i %i %i/ %i %i %i: (%f %f) (%f %f)\n", nx, ny,
                       nz, mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf("The distributed fw 3D-FFT does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
    errors++;
  }

  max_error = 0.0;
  number_of_tests = 0;
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(output_array, 0, buffer_size * sizeof(double complex));
        if (my >= local_n1_start && my < local_n1_start + local_n1)
          output_array[((my - local_n1_start) * fft_size[2] + mz) *
                           fft_size[0] +
                       mx] = 1.0;

        fft_3d_distributed(
            false, (const int[3]){fft_size[2], fft_size[1], fft_size[0]}, comm,
            output_array, input_array);

#pragma omp parallel for default(none)                                         \
    shared(input_array, fft_size, pi, mx, my, mz, local_n2, local_n2_start)    \
    reduction(max : max_error) collapse(3)
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nz = 0; nz < local_n2; nz++) {
              const double complex my_value =
                  input_array[(nz * fft_size[1] + ny) * fft_size[0] + nx];
              const double complex ref_value =
                  cexp(2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * ny / fft_size[1] +
                        ((double)mz) * (nz + local_n2_start) / fft_size[2]));
              double current_error = cabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("Error %i %i %i/ %i %i %i: (%f %f) (%f %f)\n", nx, ny,
                       nz, mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The distributed bw 3D-FFT does not work correctly (%i %i %i): "
             "%f!\n",
             fft_size[0], fft_size[1], fft_size[2], max_error);
    errors++;
  }

  fft_free_complex(input_array);
  fft_free_complex(output_array);

  if (errors == 0 && my_process == 0)
    printf("The distributed 3D FFT does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the local FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_distributed_r2c_low(const int fft_size[3],
                                    const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);

  int local_n0, local_n0_start;
  int local_n1, local_n1_start;
  const int buffer_size = fft_3d_distributed_sizes_r2c(
      fft_size, comm, &local_n0, &local_n0_start, &local_n1, &local_n1_start);

  double *real_buffer = NULL;
  double complex *complex_buffer = NULL;
  fft_allocate_double(2 * buffer_size, &real_buffer);
  fft_allocate_complex(buffer_size, &complex_buffer);

  fft_register_3d_r2c_distributed(fft_size, comm, real_buffer, complex_buffer);
  fft_register_3d_c2r_distributed(fft_size, comm, complex_buffer, real_buffer);

  double max_error = 0.0;
  int number_of_tests = 0;
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(real_buffer, 0, 2 * buffer_size * sizeof(double));
        if (mx >= local_n0_start && mx < local_n0_start + local_n0)
          real_buffer[(mx - local_n0_start) * fft_size[1] *
                          (fft_size[2] / 2 + 1) * 2 +
                      my * (fft_size[2] / 2 + 1) * 2 + mz] = 1.0;
        fft_3d_r2c_distributed(fft_size, comm, real_buffer, complex_buffer);

#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, pi, mx, my, mz, local_n1, local_n1_start) \
    reduction(max : max_error) collapse(3)
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < local_n1; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              const double complex my_value =
                  complex_buffer[ny * fft_size[0] * (fft_size[2] / 2 + 1) +
                                 nx * (fft_size[2] / 2 + 1) + nz];
              const double complex ref_value =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * (ny + local_n1_start) / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
              double current_error = cabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("Error %i %i %i/ %i %i %i: (%f %f) (%f %f)\n", nx, ny,
                       nz, mx, my, mz, creal(my_value), cimag(my_value),
                       creal(ref_value), cimag(ref_value));
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf(
          "The distributed fw R2C 3D-FFT does not work correctly (%i %i %i): "
          "%f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
    errors++;
  }

  max_error = 0.0;
  number_of_tests = 0;
  for (int mx = 0; mx < fft_size[0]; mx++) {
    for (int my = 0; my < fft_size[1]; my++) {
      for (int mz = 0; mz < fft_size[2]; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
#pragma omp parallel for default(none)                                         \
    shared(complex_buffer, fft_size, pi, mx, my, mz, local_n1, local_n1_start) \
    collapse(3)
        for (int nx = 0; nx < fft_size[0]; nx++) {
          for (int ny = 0; ny < local_n1; ny++) {
            for (int nz = 0; nz < fft_size[2] / 2 + 1; nz++) {
              complex_buffer[(ny * fft_size[0] + nx) * (fft_size[2] / 2 + 1) +
                             nz] =
                  cexp(-2.0 * I * pi *
                       (((double)mx) * nx / fft_size[0] +
                        ((double)my) * (ny + local_n1_start) / fft_size[1] +
                        ((double)mz) * nz / fft_size[2]));
            }
          }
        }

        fft_3d_c2r_distributed(fft_size, comm, complex_buffer, real_buffer);

#pragma omp parallel for default(none)                                         \
    shared(real_buffer, fft_size, pi, mx, my, mz, local_n0, local_n0_start)    \
    reduction(max : max_error) collapse(3)
        for (int nz = 0; nz < fft_size[2]; nz++) {
          for (int ny = 0; ny < fft_size[1]; ny++) {
            for (int nx = 0; nx < local_n0; nx++) {
              const double my_value =
                  real_buffer[nx * fft_size[1] * (fft_size[2] / 2 + 1) * 2 +
                              ny * (fft_size[2] / 2 + 1) * 2 + nz];
              const double ref_value =
                  (nx + local_n0_start == mx && ny == my && nz == mz)
                      ? (double)(fft_size[0] * fft_size[1] * fft_size[2])
                      : 0.0;
              double current_error = fabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("Error %i %i %i/ %i %i %i: %f %f\n", nx + local_n0_start,
                       ny, nz, mx, my, mz, my_value, ref_value);
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf(
          "The distributed bw C2R 3D-FFT does not work correctly (%i %i %i): "
          "%f!\n",
          fft_size[0], fft_size[1], fft_size[2], max_error);
    errors++;
  }

  fft_free_double(real_buffer);
  fft_free_complex(complex_buffer);

  if (errors == 0 && my_process == 0)
    printf("The distributed 3D R2C FFT does work correctly (%i %i %i)!\n",
           fft_size[0], fft_size[1], fft_size[2]);
  return errors;
}

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT) && defined(__ROCFFTMP)
/*******************************************************************************
 * \brief Split n elements over P ranks like the rocFFT backend does, i.e. the
 *        remainder goes to the leading ranks.
 ******************************************************************************/
static void fft_test_block_dist(const int n, const int P, const int proc,
                                int *start, int *length) {
  const int base = n / P;
  const int rem = n % P;
  *length = base + (proc < rem ? 1 : 0);
  *start = proc * base + (proc < rem ? proc : rem);
}
#endif

/*******************************************************************************
 * \brief Test the device-resident distributed R2C/C2R path, which is what the
 *        GPU driver uses (the host low-level tests exercise a different
 *        packing path).  Requires the GPU distributed backend to be active.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_r2c_distributed_device_low(
    const int fft_size[3], const int test_every) {
  int errors = 0;
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT) && defined(__ROCFFTMP)
  if (!fft_lib_use_mpi())
    return 0;

  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);
  const int nprocs = cp_mpi_comm_size(comm);
  const double pi = acos(-1);

  /* CP2K's real grid; the driver hands the backend the reversed sizes. */
  const int n0 = fft_size[0];
  const int n1 = fft_size[1];
  const int n2 = fft_size[2];
  const int nb[3] = {n2, n1, n0};

  /* Mirror rocfftmp_effective_ranks: the input is split along n2, the output
   * along n1, so at most min(nprocs, n2, n1) ranks own data. */
  int p_eff = nprocs;
  if (n2 < p_eff)
    p_eff = n2;
  if (n1 < p_eff)
    p_eff = n1;
  if (p_eff < 1)
    p_eff = 1;
  const bool active = (my_process < p_eff);

  int lz = 0, lz_start = 0, ly = 0, ly_start = 0;
  if (active) {
    fft_test_block_dist(n2, p_eff, my_process, &lz_start, &lz);
    fft_test_block_dist(n1, p_eff, my_process, &ly_start, &ly);
  }
  const int seg = n0 / 2 + 1;
  const int n_real =
      active ? (int)((size_t)n0 * (size_t)n1 * (size_t)lz) : 1;
  const int n_cplx =
      active ? (int)((size_t)ly * (size_t)n2 * (size_t)seg) : 1;

  double *h_real = NULL;
  double complex *h_cplx = NULL;
  fft_allocate_double(n_real, &h_real);
  fft_allocate_complex(n_cplx, &h_cplx);

  offload_activate_chosen_device();
  void *d_real = NULL;
  void *d_cplx = NULL;
  offloadMalloc(&d_real, (size_t)n_real * sizeof(double));
  offloadMalloc(&d_cplx, (size_t)n_cplx * sizeof(double complex));

  const double total = (double)n0 * (double)n1 * (double)n2;
  double max_error = 0.0;
  int number_of_tests = 0;

  /* Forward R2C: a real delta transforms into analytic Fourier coefficients.
   * The device output brick is [y_local][z][x_half] with x_half fastest. */
  for (int mx = 0; mx < n0; mx++) {
    for (int my = 0; my < n1; my++) {
      for (int mz = 0; mz < n2; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;

        memset(h_real, 0, (size_t)n_real * sizeof(double));
        if (active && mz >= lz_start && mz < lz_start + lz)
          h_real[(mx * n1 + my) * lz + (mz - lz_start)] = 1.0;

        offloadMemcpyAsyncHtoD(d_real, h_real,
                               (size_t)n_real * sizeof(double), NULL);
        offloadDeviceSynchronize();
        fft_cufftmp_mpi_3d_r2c_distributed_device(nb, comm, d_real, d_cplx,
                                                 NULL);
        offloadMemcpyAsyncDtoH(h_cplx, d_cplx,
                               (size_t)n_cplx * sizeof(double complex), NULL);
        offloadDeviceSynchronize();

        if (active) {
          for (int yl = 0; yl < ly; yl++) {
            const int yg = ly_start + yl;
            for (int z = 0; z < n2; z++) {
              for (int xh = 0; xh < seg; xh++) {
                const double complex val =
                    h_cplx[((size_t)yl * n2 + z) * seg + xh];
                const double complex ref =
                    cexp(-2.0 * I * pi *
                         ((double)xh * mx / n0 + (double)yg * my / n1 +
                          (double)z * mz / n2));
                max_error = fmax(max_error, cabs(val - ref));
              }
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf("The distributed device fw R2C 3D-FFT does not work correctly "
             "(%i %i %i): %f!\n",
             n0, n1, n2, max_error);
    errors++;
  }

  /* Backward C2R: analytic coefficients transform into a real delta scaled by
   * the total number of grid points (both transforms are unnormalized). */
  max_error = 0.0;
  number_of_tests = 0;
  for (int mx = 0; mx < n0; mx++) {
    for (int my = 0; my < n1; my++) {
      for (int mz = 0; mz < n2; mz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;

        if (active) {
          for (int yl = 0; yl < ly; yl++) {
            const int yg = ly_start + yl;
            for (int z = 0; z < n2; z++) {
              for (int xh = 0; xh < seg; xh++) {
                h_cplx[((size_t)yl * n2 + z) * seg + xh] =
                    cexp(-2.0 * I * pi *
                         ((double)xh * mx / n0 + (double)yg * my / n1 +
                          (double)z * mz / n2));
              }
            }
          }
        } else {
          memset(h_cplx, 0, (size_t)n_cplx * sizeof(double complex));
        }

        offloadMemcpyAsyncHtoD(d_cplx, h_cplx,
                               (size_t)n_cplx * sizeof(double complex), NULL);
        offloadDeviceSynchronize();
        fft_cufftmp_mpi_3d_c2r_distributed_device(nb, comm, d_cplx, d_real,
                                                 NULL);
        offloadMemcpyAsyncDtoH(h_real, d_real,
                               (size_t)n_real * sizeof(double), NULL);
        offloadDeviceSynchronize();

        if (active) {
          for (int x = 0; x < n0; x++) {
            for (int y = 0; y < n1; y++) {
              for (int zl = 0; zl < lz; zl++) {
                const int z = lz_start + zl;
                const double val = h_real[((size_t)x * n1 + y) * lz + zl];
                const double ref =
                    (x == mx && y == my && z == mz) ? total : 0.0;
                max_error = fmax(max_error, fabs(val - ref));
              }
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1.0e-12) {
    if (my_process == 0)
      printf("The distributed device bw C2R 3D-FFT does not work correctly "
             "(%i %i %i): %f!\n",
             n0, n1, n2, max_error);
    errors++;
  }

  offloadFree(d_real);
  offloadFree(d_cplx);
  fft_free_double(h_real);
  fft_free_complex(h_cplx);

  if (errors == 0 && my_process == 0)
    printf("The distributed device 3D R2C/C2R FFT does work correctly "
           "(%i %i %i)!\n",
           n0, n1, n2);
#else
  (void)fft_size;
  (void)test_every;
#endif
  return errors;
}

/*******************************************************************************
 * \brief Function to test the distributed FFT backend (2-3D, 1D not used).
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_distributed(void) {
  int errors = 0;

  const bool do_print = cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0;

  if (!fft_lib_use_mpi()) {
    if (do_print)
      printf("Skipped testing the distributed FFT backend!\n");
    return 0;
  }

  /* The device path does not depend on the FFTW planning mode, so exercise it
   * only once per process.  The grids cover both the all-ranks-active and the
   * idle-rank (fewer points than ranks) decompositions.  By default the test
   * runs only on the supported one-rank-per-GPU configurations; rocFFT's MPI
   * engine does not support several ranks sharing one device, which is the
   * only configuration available on a single-GPU machine.  Set
   * CP2K_FFT_DEVICE_TEST_ALL=1 to force it anyway (it then also exercises the
   * idle-rank sub-communicator). */
#if defined(__ROCFFTMP)
  static bool device_tests_done = false;
  const char *skip_device_env = getenv("CP2K_FFT_SKIP_DEVICE_TEST");
  const bool skip_device =
      (skip_device_env != NULL && skip_device_env[0] == '1');
  const char *all_device_env = getenv("CP2K_FFT_DEVICE_TEST_ALL");
  const bool force_all =
      (all_device_env != NULL && all_device_env[0] == '1');
  const int nprocs = cp_mpi_comm_size(cp_mpi_get_comm_world());
  const int device_count = offload_get_device_count();
  if (!device_tests_done && fft_lib_use_mpi() && !skip_device &&
      (force_all || nprocs <= device_count)) {
    device_tests_done = true;
    errors +=
        fft_test_3d_r2c_distributed_device_low((const int[3]){8, 8, 8}, 19);
    errors +=
        fft_test_3d_r2c_distributed_device_low((const int[3]){7, 5, 3}, 11);
    errors +=
        fft_test_3d_r2c_distributed_device_low((const int[3]){2, 4, 8}, 7);
    errors +=
        fft_test_3d_r2c_distributed_device_low((const int[3]){8, 4, 2}, 7);
  }
#endif

  clock_t begin = clock();
  errors += fft_test_2d_distributed_low((const int[2]){15, 9}, 51);
  errors += fft_test_2d_distributed_low((const int[2]){12, 14}, 23);

  errors += fft_test_2d_distributed_r2c_low((const int[2]){15, 9}, 51);
  errors += fft_test_2d_distributed_r2c_low((const int[2]){12, 14}, 23);

  errors += fft_test_3d_distributed_low((const int[3]){8, 8, 8}, 19);
  errors += fft_test_3d_distributed_low((const int[3]){7, 5, 3}, 11);

  errors += fft_test_3d_distributed_r2c_low((const int[3]){8, 8, 8}, 19);
  errors += fft_test_3d_distributed_r2c_low((const int[3]){7, 5, 3}, 11);
  clock_t end = clock();
  if (do_print)
    printf("Time to test distributed FFTs with planning: %f\n",
           (double)(end - begin) / CLOCKS_PER_SEC);

  begin = clock();
  errors += fft_test_2d_distributed_low((const int[2]){15, 9}, 51);
  errors += fft_test_2d_distributed_low((const int[2]){12, 14}, 23);

  errors += fft_test_2d_distributed_r2c_low((const int[2]){15, 9}, 51);
  errors += fft_test_2d_distributed_r2c_low((const int[2]){12, 14}, 23);

  errors += fft_test_3d_distributed_low((const int[3]){8, 8, 8}, 19);
  errors += fft_test_3d_distributed_low((const int[3]){7, 5, 3}, 11);

  errors += fft_test_3d_distributed_r2c_low((const int[3]){8, 8, 8}, 19);
  errors += fft_test_3d_distributed_r2c_low((const int[3]){7, 5, 3}, 11);
  end = clock();
  if (do_print)
    printf("Time to test distributed FFTs without planning: %f\n",
           (double)(end - begin) / CLOCKS_PER_SEC);

  return errors;
}

/*******************************************************************************
 * \brief Function to test the local transposition operation.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_transpose(void) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());
  // Check a few fft sizes
  const int fft_sizes[2] = {16, 18};

  int max_size = fft_sizes[0] * fft_sizes[1];

  double complex *input_array = calloc(max_size, sizeof(double complex));
  double complex *output_array = calloc(max_size, sizeof(double complex));

#pragma omp parallel for default(none) shared(input_array, fft_sizes)          \
    collapse(2)
  for (int index_1 = 0; index_1 < fft_sizes[0]; index_1++) {
    for (int index_2 = 0; index_2 < fft_sizes[1]; index_2++) {
      input_array[index_1 * fft_sizes[1] + index_2] =
          1.0 * index_1 - index_2 * I;
    }
  }

  transpose_local_complex(input_array, output_array, fft_sizes[1], fft_sizes[0],
                          fft_sizes[1], fft_sizes[0]);

  double error = 0.0;

#pragma omp parallel for default(none)                                         \
    shared(output_array, fft_sizes, my_process) reduction(max : error)         \
    collapse(2)
  for (int index_1 = 0; index_1 < fft_sizes[0]; index_1++) {
    for (int index_2 = 0; index_2 < fft_sizes[1]; index_2++) {
      const double complex my_value =
          output_array[index_2 * fft_sizes[0] + index_1];
      const double complex ref_value = 1.0 * index_1 - index_2 * I;
      const double current_error = cabs(my_value - ref_value);
      if (current_error > 1e-12 && my_process == 0) {
        printf("Error %i %i/ %i %i: (%f %f) (%f %f)\n", index_1, index_2,
               fft_sizes[0], fft_sizes[1], creal(my_value), cimag(my_value),
               creal(ref_value), cimag(ref_value));
      }
      error = fmax(error, current_error);
    }
  }

  free(input_array);
  free(output_array);

  if (error > 1e-12) {
    if (my_process == 0)
      printf("The low-level transpose does not work correctly: %f!\n", error);
    return 1;
  } else {
    if (my_process == 0)
      printf("The local transpose does work correctly!\n");
    return 0;
  }
}

// EOF
