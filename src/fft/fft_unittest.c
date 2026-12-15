/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "fft_grid_test.h"
#include "fft_lib.h"
#include "fft_lib_test.h"
#include "fft_redistribution_test.h"
#include "fft_timer.h"

/*******************************************************************************
 * \brief Run all FFT unit tests for the selected backend.
 * \param backend FFT backend selector.
 * \param planning_mode FFTW planning mode.
 * \param use_guru Whether to use the FFTW Guru interface.
 * \param threshold Minimum relative timing value to report.
 * \return Number of failed checks.
 ******************************************************************************/
static int run_unittests(const int backend, const int planning_mode,
                         const bool use_mpi, const bool use_guru,
                         const double threshold) {
  int errors = 0;
  fft_finalize_timer();
  fft_finalize_lib(NULL);

  fflush(stdout);
  cp_mpi_barrier(cp_mpi_get_comm_world());

  fft_init_lib(backend, planning_mode, use_mpi, use_guru, NULL, 0.0);

  errors += fft_test_local();
  errors += fft_test_distributed();
  errors += fft_test_transpose();
  errors += fft_test_transpose_parallel();
  errors += fft_test_3d();
  errors += fft_test_gspace_consistency();
  errors += fft_test_cell_info_consistency();
  errors += fft_test_info_consistency();
  fft_print_timing_report(threshold, cp_mpi_get_comm_world());

  fft_finalize_lib(NULL);
  fft_finalize_timer();

  return errors;
}

/*******************************************************************************
 * \brief Entry point of the FFT unit-test program.
 * \param argc Number of command-line arguments.
 * \param argv Command-line arguments.
 * \return Exit status (0 on success).
 ******************************************************************************/
int main(int argc, char *argv[]) {
  const char *g2g_env = getenv("CP2K_FFT_DEVICE_MPI");
  const bool use_g2g = (g2g_env != NULL && g2g_env[0] == '1');
  cp_mpi_init(&argc, &argv, use_g2g);

  const int my_rank = cp_mpi_comm_rank(cp_mpi_get_comm_world());
  const int device_count = offload_get_device_count();
  if (device_count > 0) {
    offload_set_chosen_device(my_rank % device_count);
  }

  const double threshold = 1e-4;
  int backend = fft_lib_default_library();
  const char *backend_env = getenv("CP2K_FFT_BACKEND");
  if (backend_env != NULL) {
    if (strcmp(backend_env, "fftw") == 0) {
      backend = FFT_LIB_FFTW;
    } else if (strcmp(backend_env, "gpu") == 0) {
      backend = FFT_LIB_GPU;
    }
  }

  const char *mpi_env = getenv("CP2K_FFT_TEST_USE_MPI");
  const bool test_use_mpi = (mpi_env == NULL || mpi_env[0] != '0');

  if (my_rank == 0) {
    printf("Number of MPI ranks: %i\n",
           cp_mpi_comm_size(cp_mpi_get_comm_world()));
    int number_of_threads = 1;
#pragma omp parallel default(none) shared(number_of_threads)
    {
#pragma omp single
      {
        number_of_threads = omp_get_num_threads();
      }
    }
    printf("Number of OpenMP threads: %i\n", number_of_threads);
    fflush(stdout);
  }
  cp_mpi_barrier(cp_mpi_get_comm_world());

  // First run tests with ESTIMATE mode, which is faster and should be
  // sufficient to catch most errors
  int errors =
      run_unittests(backend, FFT_ESTIMATE, test_use_mpi, true, threshold);

  // Test also the reference backend and without distributed FFTs from the
  // library
  if (fft_lib_use_mpi()) {
    errors += run_unittests(backend, FFT_ESTIMATE, false, true, threshold);
  }

  if (fft_lib_has_guru_interface()) {

    errors +=
        run_unittests(backend, FFT_ESTIMATE, test_use_mpi, false, threshold);

    // Test also the reference backend and without distributed FFTs from the
    // library
    if (fft_lib_use_mpi()) {
      errors += run_unittests(backend, FFT_ESTIMATE, false, false, threshold);
    }
  }

  // Rerun the tests with MEASURE mode, which is slower but more accurate and
  // should catch any remaining errors
  errors += run_unittests(backend, FFT_MEASURE, test_use_mpi, true, threshold);

  // Test also the reference backend and without distributed FFTs from the
  // library
  if (fft_lib_use_mpi()) {
    errors += run_unittests(backend, FFT_MEASURE, false, true, threshold);
  }

  if (fft_lib_has_guru_interface()) {

    errors +=
        run_unittests(backend, FFT_MEASURE, test_use_mpi, false, threshold);

    // Test also the reference backend and without distributed FFTs from the
    // library
    if (fft_lib_use_mpi()) {
      errors += run_unittests(backend, FFT_MEASURE, false, false, threshold);
    }
  }

  fft_finalize_lib(NULL);
  fft_finalize_timer();

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    if (errors == 0) {
      printf("\nAll tests have passed :-)\n");
    } else {
      printf("\nFound %i errors :-(\n", errors);
    }
    fflush(stdout);
  }
  cp_mpi_barrier(cp_mpi_get_comm_world());

  cp_mpi_finalize();

  return errors;
}

// EOF
