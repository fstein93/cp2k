/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "fft_grid_layout.h"
#include "fft_lib.h"
#include "fft_timer.h"
#include "fft_utils.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*******************************************************************************
 * \brief Performance test for the FFT code.
 * \author Frederick Stein
 ******************************************************************************/
static void run_test_c2c(const int fft_size[3], const int number_of_runs) {
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double begin = omp_get_wtime();
  fft_grid_layout *grid_layout = NULL;
  grid_create_fft_grid_layout(&grid_layout, cp_mpi_get_comm_world(), fft_size,
                              dh_inv, false, -1.0, NULL, NULL, false);

  int (*my_bound_rs)[2] =
      grid_layout->proc2local_rs[cp_mpi_comm_rank(grid_layout->comm)];
  int (*my_bound_gs)[2] =
      grid_layout->proc2local_gs[cp_mpi_comm_rank(grid_layout->comm)];
  double complex *grid_rs = NULL;
  fft_allocate_complex(
      my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1], &grid_rs);
  double complex *grid_gs = NULL;
  fft_allocate_complex(
      my_bound_gs[0][1] * my_bound_gs[1][1] * my_bound_gs[2][1], &grid_gs);

  memset(grid_rs, 0,
         my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1] *
             sizeof(double complex));
  cp_mpi_barrier(cp_mpi_get_comm_world());

  fft_3d_fw_with_layout_to_cart(grid_rs, grid_gs, grid_layout);
  fft_3d_bw_with_layout_from_cart(grid_gs, grid_rs, grid_layout);
  cp_mpi_barrier(cp_mpi_get_comm_world());
  double end = omp_get_wtime();

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Preparation time for FW and BW C2C (cart) FFTs of size %i %i %i : "
           "%f\n",
           fft_size[0], fft_size[1], fft_size[2], end - begin);
    fflush(stdout);
  }

  double min_time = -1.0;
  double max_time = -1.0;
  double sum_time = 0.0;
  double sum_time_squared = 0.0;
  for (int run = 0; run < number_of_runs; run++) {
    cp_mpi_barrier(cp_mpi_get_comm_world());
    begin = omp_get_wtime();
    fft_3d_fw_with_layout_to_cart(grid_rs, grid_gs, grid_layout);
    fft_3d_bw_with_layout_from_cart(grid_gs, grid_rs, grid_layout);
    cp_mpi_barrier(cp_mpi_get_comm_world());
    end = omp_get_wtime();
    const double current_time = end - begin;
    min_time = min_time < 0.0 ? current_time : fmin(min_time, current_time);
    max_time = fmax(max_time, current_time);
    sum_time += current_time;
    sum_time_squared += current_time * current_time;
  }

  fft_free_complex(grid_rs);
  fft_free_complex(grid_gs);
  grid_free_fft_grid_layout(grid_layout);

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Time for %i FW and BW C2C (cart) FFTs of size %i %i %i : min %f, "
           "max %f, avg %f (stdev %f)\n",
           number_of_runs, fft_size[0], fft_size[1], fft_size[2], min_time,
           max_time, sum_time / number_of_runs,
           sqrt((sum_time_squared - sum_time * sum_time / number_of_runs) /
                (number_of_runs - 1)));
    fflush(stdout);
  }
}

/*******************************************************************************
 * \brief Performance test for the FFT code.
 * \author Frederick Stein
 ******************************************************************************/
static void run_test_r2c(const int fft_size[3], const int number_of_runs,
                         const bool use_halfspace) {
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double begin = omp_get_wtime();
  fft_grid_layout *grid_layout = NULL;
  grid_create_fft_grid_layout(&grid_layout, cp_mpi_get_comm_world(), fft_size,
                              dh_inv, use_halfspace, -1.0, NULL, NULL, false);

  int (*my_bound_rs)[2] =
      grid_layout->proc2local_rs[cp_mpi_comm_rank(grid_layout->comm)];
  int (*my_bound_gs)[2] =
      grid_layout->proc2local_gs[cp_mpi_comm_rank(grid_layout->comm)];

  double *grid_rs = NULL;
  fft_allocate_double(my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1],
                      &grid_rs);
  const int my_bound_gs_size =
      my_bound_gs[0][1] * my_bound_gs[1][1] * my_bound_gs[2][1];
  double complex *grid_gs = NULL;
  fft_allocate_complex(imax(grid_layout->npts_gs_local, my_bound_gs_size),
                       &grid_gs);

  memset(grid_rs, 0,
         my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1] *
             sizeof(double));
  cp_mpi_barrier(cp_mpi_get_comm_world());

  fft_3d_fw_r2c_with_layout_to_cart(grid_rs, grid_gs, grid_layout);
  fft_3d_bw_c2r_with_layout_from_cart(grid_gs, grid_rs, grid_layout);
  cp_mpi_barrier(cp_mpi_get_comm_world());
  double end = omp_get_wtime();

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Preparation time for FW and BW %s FFTs of size %i %i %i : %f\n",
           use_halfspace ? "R2C/C2R" : "C2C", fft_size[0], fft_size[1],
           fft_size[2], end - begin);
    fflush(stdout);
  }

  double min_time = -1.0;
  double max_time = -1.0;
  double sum_time = 0.0;
  double sum_time_squared = 0.0;
  for (int run = 0; run < number_of_runs; run++) {
    cp_mpi_barrier(cp_mpi_get_comm_world());
    begin = omp_get_wtime();
    fft_3d_fw_r2c_with_layout_to_cart(grid_rs, grid_gs, grid_layout);
    fft_3d_bw_c2r_with_layout_from_cart(grid_gs, grid_rs, grid_layout);
    cp_mpi_barrier(cp_mpi_get_comm_world());
    end = omp_get_wtime();
    const double current_time = end - begin;
    min_time = min_time < 0.0 ? current_time : fmin(min_time, current_time);
    max_time = fmax(max_time, current_time);
    sum_time += current_time;
    sum_time_squared += current_time * current_time;
  }
  fft_free_double(grid_rs);
  fft_free_complex(grid_gs);
  grid_free_fft_grid_layout(grid_layout);

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Time for %i FW and BW %s FFTs of size %i %i %i : min %f, max %f, "
           "avg %f (stdev %f)\n",
           number_of_runs, use_halfspace ? "R2C/C2R" : "C2C", fft_size[0],
           fft_size[1], fft_size[2], min_time, max_time,
           sum_time / number_of_runs,
           sqrt((sum_time_squared - sum_time * sum_time / number_of_runs) /
                (number_of_runs - 1)));
    fflush(stdout);
  }
}

/*******************************************************************************
 * \brief Performance test for the FFT code.
 * \author Frederick Stein
 ******************************************************************************/
static void run_test_ray_c2c(const int fft_size[3], const int number_of_runs) {
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double begin = omp_get_wtime();
  fft_grid_layout *grid_layout = NULL;
  grid_create_fft_grid_layout(&grid_layout, cp_mpi_get_comm_world(), fft_size,
                              dh_inv, false, -1.0, NULL, NULL, false);
  fft_grid_layout *grid_layout_ray = NULL;
  grid_create_fft_grid_layout_from_reference(&grid_layout_ray, fft_size, -1.0,
                                             NULL, grid_layout, true);

  int (*my_bound_rs)[2] =
      grid_layout_ray->proc2local_rs[cp_mpi_comm_rank(grid_layout_ray->comm)];
  double complex *grid_rs = NULL;
  fft_allocate_complex(
      my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1], &grid_rs);
  double complex *grid_gs = NULL;
  fft_allocate_complex(grid_layout_ray->npts_gs_local, &grid_gs);

  memset(grid_rs, 0,
         my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1] *
             sizeof(double complex));
  cp_mpi_barrier(cp_mpi_get_comm_world());

  fft_3d_fw_with_layout(grid_rs, grid_gs, grid_layout_ray);
  fft_3d_bw_with_layout_from_cart(grid_gs, grid_rs, grid_layout_ray);
  cp_mpi_barrier(cp_mpi_get_comm_world());
  double end = omp_get_wtime();

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf(
        "Preparation time for FW and BW C2C (ray) FFTs (ray) of size %i %i %i "
        ": %f\n",
        fft_size[0], fft_size[1], fft_size[2], end - begin);
    fflush(stdout);
  }

  double min_time = -1.0;
  double max_time = -1.0;
  double sum_time = 0.0;
  double sum_time_squared = 0.0;
  for (int run = 0; run < number_of_runs; run++) {
    cp_mpi_barrier(cp_mpi_get_comm_world());
    begin = omp_get_wtime();
    fft_3d_fw_with_layout(grid_rs, grid_gs, grid_layout_ray);
    fft_3d_bw_with_layout_from_cart(grid_gs, grid_rs, grid_layout_ray);
    cp_mpi_barrier(cp_mpi_get_comm_world());
    end = omp_get_wtime();
    const double current_time = end - begin;
    min_time = min_time < 0.0 ? current_time : fmin(min_time, current_time);
    max_time = fmax(max_time, current_time);
    sum_time += current_time;
    sum_time_squared += current_time * current_time;
  }

  fft_free_complex(grid_rs);
  fft_free_complex(grid_gs);
  grid_free_fft_grid_layout(grid_layout_ray);
  grid_free_fft_grid_layout(grid_layout);

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Time for %i FW and BW C2C (ray) FFTs (ray) of size %i %i %i : min "
           "%f, "
           "max %f, avg %f (stdev %f)\n",
           number_of_runs, fft_size[0], fft_size[1], fft_size[2], min_time,
           max_time, sum_time / number_of_runs,
           sqrt((sum_time_squared - sum_time * sum_time / number_of_runs) /
                (number_of_runs - 1)));
    fflush(stdout);
  }
}

/*******************************************************************************
 * \brief Performance test for the FFT code.
 * \author Frederick Stein
 ******************************************************************************/
static void run_test_ray_r2c(const int fft_size[3], const int number_of_runs,
                             const bool use_halfspace) {
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  double begin = omp_get_wtime();
  fft_grid_layout *grid_layout = NULL;
  grid_create_fft_grid_layout(&grid_layout, cp_mpi_get_comm_world(), fft_size,
                              dh_inv, use_halfspace, -1.0, NULL, NULL, false);
  fft_grid_layout *grid_layout_ray = NULL;
  grid_create_fft_grid_layout_from_reference(&grid_layout_ray, fft_size, -1.0,
                                             NULL, grid_layout, true);

  int (*my_bound_rs)[2] =
      grid_layout_ray->proc2local_rs[cp_mpi_comm_rank(grid_layout_ray->comm)];
  double *grid_rs = NULL;
  fft_allocate_double(my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1],
                      &grid_rs);
  double complex *grid_gs = NULL;
  fft_allocate_complex(grid_layout_ray->npts_gs_local, &grid_gs);

  memset(grid_rs, 0,
         my_bound_rs[0][1] * my_bound_rs[1][1] * my_bound_rs[2][1] *
             sizeof(double));
  cp_mpi_barrier(cp_mpi_get_comm_world());

  fft_3d_fw_r2c_with_layout(grid_rs, grid_gs, grid_layout_ray);
  fft_3d_bw_c2r_with_layout(grid_gs, grid_rs, grid_layout_ray);
  cp_mpi_barrier(cp_mpi_get_comm_world());
  double end = omp_get_wtime();

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf(
        "Preparation time for FW and BW %s FFTs (ray) of size %i %i %i : %f\n",
        use_halfspace ? "R2C/C2R" : "C2C", fft_size[0], fft_size[1],
        fft_size[2], end - begin);
    fflush(stdout);
  }

  double min_time = -1.0;
  double max_time = -1.0;
  double sum_time = 0.0;
  double sum_time_squared = 0.0;
  for (int run = 0; run < number_of_runs; run++) {
    cp_mpi_barrier(cp_mpi_get_comm_world());
    begin = omp_get_wtime();
    fft_3d_fw_r2c_with_layout(grid_rs, grid_gs, grid_layout_ray);
    fft_3d_bw_c2r_with_layout(grid_gs, grid_rs, grid_layout_ray);
    cp_mpi_barrier(cp_mpi_get_comm_world());
    end = omp_get_wtime();
    const double current_time = end - begin;
    min_time = min_time < 0.0 ? current_time : fmin(min_time, current_time);
    max_time = fmax(max_time, current_time);
    sum_time += current_time;
    sum_time_squared += current_time * current_time;
  }

  fft_free_double(grid_rs);
  fft_free_complex(grid_gs);
  grid_free_fft_grid_layout(grid_layout_ray);
  grid_free_fft_grid_layout(grid_layout);

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Time for %i FW and BW %s FFTs (ray) of size %i %i %i : min %f, max "
           "%f, "
           "avg %f (stdev %f)\n",
           number_of_runs, use_halfspace ? "R2C/C2R" : "C2C", fft_size[0],
           fft_size[1], fft_size[2], min_time, max_time,
           sum_time / number_of_runs,
           sqrt((sum_time_squared - sum_time * sum_time / number_of_runs) /
                (number_of_runs - 1)));
    fflush(stdout);
  }
}

static void run_test_grid_creation(const int fft_size[3],
                                   const int number_of_runs,
                                   const bool use_halfspace,
                                   const bool full_pipeline,
                                   const int blocked_policy) {
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  const int rs_dims[2] = {0, 0};

  double min_time = -1.0, sum_time = 0.0, sum_time_squared = 0.0;
  for (int run = 0; run < number_of_runs; run++) {
    fft_grid_layout *grid_layout = NULL;
    cp_mpi_barrier(cp_mpi_get_comm_world());
    const double begin = omp_get_wtime();
    if (full_pipeline) {
      grid_create_fft_grid_layout_ex(&grid_layout, cp_mpi_get_comm_world(),
                                     fft_size, dh_inv, dh_inv, 1.0,
                                     use_halfspace, false, -1.0, rs_dims, NULL,
                                     blocked_policy, NULL, true);
    } else {
      grid_create_fft_grid_layout(&grid_layout, cp_mpi_get_comm_world(),
                                  fft_size, dh_inv, use_halfspace, -1.0, NULL,
                                  NULL, false);
    }
    cp_mpi_barrier(cp_mpi_get_comm_world());
    const double current_time = omp_get_wtime() - begin;
    min_time = min_time < 0.0 ? current_time : fmin(min_time, current_time);
    sum_time += current_time;
    sum_time_squared += current_time * current_time;
    grid_free_fft_grid_layout(grid_layout);
  }

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Grid creation (%s, %s%s) size %i %i %i : min %f, avg %f (stdev "
           "%f)\n",
           full_pipeline ? "full" : "layout",
           use_halfspace ? "halfspace" : "fullspace",
           full_pipeline ? (blocked_policy ? ", blocked" : ", ray") : "",
           fft_size[0], fft_size[1], fft_size[2], min_time,
           sum_time / number_of_runs,
           sqrt((sum_time_squared - sum_time * sum_time / number_of_runs) /
                (number_of_runs - 1)));
    fflush(stdout);
  }
}

static void run_perftests(const int backend, const int planning_mode,
                          const bool use_mpi, const bool use_guru,
                          const double threshold) {
  static bool grid_creation_benchmarked = false;
  fft_init_lib(backend, planning_mode, use_mpi, use_guru, NULL, 0.0);

  if (getenv("CP2K_FFT_PERFTEST_PROFILE") != NULL) {
    int profile_size = 128;
    int profile_runs = 3;
    const char *size_env = getenv("CP2K_FFT_PERFTEST_SIZE");
    const char *runs_env = getenv("CP2K_FFT_PERFTEST_RUNS");
    if (size_env != NULL)
      profile_size = atoi(size_env);
    if (runs_env != NULL)
      profile_runs = atoi(runs_env);
    const int fft_size[3] = {profile_size, profile_size, profile_size};
    run_test_c2c(fft_size, profile_runs);
    run_test_r2c(fft_size, profile_runs, false);
    run_test_r2c(fft_size, profile_runs, true);
    run_test_ray_c2c(fft_size, profile_runs);
    run_test_ray_r2c(fft_size, profile_runs, false);
    run_test_ray_r2c(fft_size, profile_runs, true);
    fft_print_timing_report(threshold, cp_mpi_get_comm_world());
    fft_finalize_timer();
    fft_finalize_lib(NULL);
    return;
  }

  if (!grid_creation_benchmarked) {
    grid_creation_benchmarked = true;
    run_test_grid_creation((const int[3]){128, 128, 128}, 5, false, false, 0);
    run_test_grid_creation((const int[3]){128, 128, 128}, 5, false, true, 1);
    run_test_grid_creation((const int[3]){128, 128, 128}, 5, true, true, 0);
    run_test_grid_creation((const int[3]){256, 256, 256}, 3, false, true, 1);
    run_test_grid_creation((const int[3]){256, 256, 256}, 3, true, true, 0);
  }

  if (getenv("CP2K_FFT_PERFTEST_GRID_ONLY") != NULL) {
    fft_finalize_timer();
    fft_finalize_lib(NULL);
    return;
  }

  // Reduced set for profiling.
  run_test_c2c((const int[3]){500, 500, 500}, 10);
  run_test_r2c((const int[3]){500, 500, 500}, 10, false);
  run_test_r2c((const int[3]){500, 500, 500}, 10, true);
  run_test_ray_c2c((const int[3]){500, 500, 500}, 10);
  run_test_ray_r2c((const int[3]){500, 500, 500}, 10, false);
  run_test_ray_r2c((const int[3]){500, 500, 500}, 10, true);

  fft_print_timing_report(threshold, cp_mpi_get_comm_world());
  fft_finalize_timer();
  fft_finalize_lib(NULL);
}

int main(int argc, char *argv[]) {
  const char *g2g_env = getenv("CP2K_FFT_DEVICE_MPI");
  const bool use_g2g = (g2g_env != NULL && g2g_env[0] == '1');
  cp_mpi_init(&argc, &argv, use_g2g);

  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0) {
    printf("Number of processes: %i\n",
           cp_mpi_comm_size(cp_mpi_get_comm_world()));
    printf("Number of threads per process: %i\n", omp_get_max_threads());
    fflush(stdout);
  }
  cp_mpi_barrier(cp_mpi_get_comm_world());

  const int my_rank = cp_mpi_comm_rank(cp_mpi_get_comm_world());
  const int device_count = offload_get_device_count();
  if (device_count > 0) {
    offload_set_chosen_device(my_rank % device_count);
  }

  int backend = fft_lib_default_library();
  const char *backend_env = getenv("CP2K_FFT_BACKEND");
  if (backend_env != NULL) {
    if (strcmp(backend_env, "fftw") == 0) {
      backend = FFT_LIB_FFTW;
    } else if (strcmp(backend_env, "gpu") == 0) {
      backend = FFT_LIB_GPU;
    }
  }
  const int planning_mode = FFT_ESTIMATE;
  const double threshold = 0.01;
  const char *mpi_env = getenv("CP2K_FFT_TEST_USE_MPI");
  const bool test_use_mpi = (mpi_env == NULL || mpi_env[0] != '0');

  // Test with Guru and MPI backend turned on
  run_perftests(backend, planning_mode, test_use_mpi, true, threshold);

  // Test without distributed FFTW but with Guru interface
  if (fft_lib_use_mpi()) {
    run_perftests(backend, planning_mode, false, true, threshold);
  }

  if (fft_lib_has_guru_interface()) {
    // Now, test with MPI but without Guru interface
    run_perftests(backend, planning_mode, true, false, threshold);

    // Test without MPI and without Guru interface
    if (fft_lib_use_mpi()) {
      run_perftests(backend, planning_mode, false, false, threshold);
    }
  }

  cp_mpi_finalize();

  return 0;
}

// EOF
