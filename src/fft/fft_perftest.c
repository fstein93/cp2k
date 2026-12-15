/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "../offload/offload_runtime.h"
#include "fft_gpu_mpi.h"
#include "fft_grid_layout.h"
#include "fft_lib.h"
#include "fft_timer.h"
#include "fft_utils.h"

#include <errno.h>
#include <limits.h>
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

/*******************************************************************************
 * \brief Command-line configuration of a perftest run.
 ******************************************************************************/
typedef struct {
  int fft_size[3];
  int number_of_runs;
  fft_lib backend;
  bool use_mpi;
  bool use_g2g;
  int planning_mode;
  double max_plan_time;
  char error_message[160];
} perftest_options;

static bool backend_available(const fft_lib backend) {
  switch (backend) {
  case FFT_LIB_FFTW:
#if defined(__FFTW3)
    return true;
#else
    return false;
#endif
  case FFT_LIB_GPU:
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
    return true;
#else
    return false;
#endif
  default:
    return false;
  }
}

static bool mpi_backend_available(const fft_lib backend) {
#if !defined(__parallel)
  (void)backend;
  return false;
#else
  switch (backend) {
  case FFT_LIB_FFTW:
#if defined(__FFTW3_MPI)
    return true;
#else
    return false;
#endif
  case FFT_LIB_GPU:
#if __FFT_GPU_MPI_BACKEND && defined(__FFTW3)
    return true;
#else
    return false;
#endif
  default:
    return false;
  }
#endif
}

static bool g2g_available(void) {
#if defined(__USE_GPU_AWARE_MPI)
  return true;
#else
  return false;
#endif
}

static const char *backend_name(const fft_lib backend) {
  return backend == FFT_LIB_GPU ? "gpu" : "fftw";
}

static void print_usage(FILE *output, const char *program_name) {
  fprintf(
      output,
      "Usage: %s [options]\n"
      "\n"
      "Performance test for the FFT library. Without parameters (or with\n"
      "-h), this help is printed. Each option may be given at most once.\n"
      "\n"
      "  -n <n0> <n1> <n2>  FFT size (default: 128 128 128)\n"
      "  -m <repetitions>   Number of repetitions per test (default: 5)\n"
      "  -b [fftw|gpu]      FFT backend (default: gpu if available,\n"
      "                     else fftw)\n"
      "  -mpi [0|1]         Use the MPI backend (default: 1 if available)\n"
      "  -g2g [0|1]         Use GPU-to-GPU communication (default: 1 if\n"
      "                     available)\n"
      "  -p [1|2|3|4]       Planning mode: 1=ESTIMATE, 2=MEASURE,\n"
      "                     3=PATIENT, 4=EXHAUSTIVE (default: 1; FFTW only)\n"
      "  -t <seconds>       FFTW planner time limit per plan (default: 0)\n"
      "  -h                 Print this help\n"
      "\n"
      "Example: mpiexec -n 2 %s -n 256 256 256 -b gpu -mpi 1 -p 2 -t 10\n",
      program_name, program_name);
}

static bool parse_positive_int(const char *arg, int *value) {
  char *end = NULL;
  errno = 0;
  const long parsed = strtol(arg, &end, 10);
  if (errno != 0 || end == arg || *end != '\0' || parsed <= 0 ||
      parsed > INT_MAX) {
    return false;
  }
  *value = (int)parsed;
  return true;
}

static bool parse_nonnegative_time(const char *arg, double *value) {
  char *end = NULL;
  errno = 0;
  const double parsed = strtod(arg, &end);
  if (errno != 0 || end == arg || *end != '\0' || !isfinite(parsed) ||
      parsed < 0.0) {
    return false;
  }
  *value = parsed;
  return true;
}

static bool parse_flag(const char *arg, bool *value) {
  if (strcmp(arg, "0") == 0) {
    *value = false;
    return true;
  }
  if (strcmp(arg, "1") == 0) {
    *value = true;
    return true;
  }
  return false;
}

enum parse_result { PARSE_OK, PARSE_HELP, PARSE_ERROR };

static enum parse_result parse_error(perftest_options *options,
                                     const char *message) {
  snprintf(options->error_message, sizeof(options->error_message), "%s",
           message);
  return PARSE_ERROR;
}

static enum parse_result parse_options(const int argc, char *argv[],
                                       perftest_options *options) {
  options->fft_size[0] = 128;
  options->fft_size[1] = 128;
  options->fft_size[2] = 128;
  options->number_of_runs = 5;
  options->backend = FFT_LIB_DEFAULT;
  options->use_mpi = false;
  options->use_g2g = false;
  options->planning_mode = FFT_ESTIMATE;
  options->max_plan_time = 0.0;
  options->error_message[0] = '\0';

  if (argc < 2) {
    return PARSE_HELP;
  }

  bool seen_n = false, seen_m = false, seen_b = false, seen_mpi = false;
  bool seen_g2g = false, seen_p = false, seen_t = false, seen_h = false;
  bool help = false;

  for (int i = 1; i < argc; i++) {
    const char *arg = argv[i];
    if (strcmp(arg, "-h") == 0) {
      if (seen_h) {
        return parse_error(options, "Option '-h' given more than once.");
      }
      seen_h = true;
      help = true;
    } else if (strcmp(arg, "-n") == 0) {
      if (seen_n) {
        return parse_error(options, "Option '-n' given more than once.");
      }
      seen_n = true;
      if (i + 3 >= argc) {
        return parse_error(options,
                           "Option '-n' requires three positive integers.");
      }
      for (int k = 0; k < 3; k++) {
        if (!parse_positive_int(argv[i + 1 + k], &options->fft_size[k])) {
          snprintf(options->error_message, sizeof(options->error_message),
                   "Invalid FFT size '%s' (expected a positive integer).",
                   argv[i + 1 + k]);
          return PARSE_ERROR;
        }
      }
      i += 3;
    } else if (strcmp(arg, "-m") == 0) {
      if (seen_m) {
        return parse_error(options, "Option '-m' given more than once.");
      }
      seen_m = true;
      if (i + 1 >= argc ||
          !parse_positive_int(argv[i + 1], &options->number_of_runs)) {
        return parse_error(options, "Option '-m' requires a positive integer.");
      }
      i += 1;
    } else if (strcmp(arg, "-b") == 0) {
      if (seen_b) {
        return parse_error(options, "Option '-b' given more than once.");
      }
      seen_b = true;
      if (i + 1 >= argc) {
        return parse_error(
            options, "Option '-b' requires an argument ('fftw' or 'gpu').");
      }
      i += 1;
      if (strcmp(argv[i], "fftw") == 0) {
        options->backend = FFT_LIB_FFTW;
      } else if (strcmp(argv[i], "gpu") == 0) {
        options->backend = FFT_LIB_GPU;
      } else {
        snprintf(options->error_message, sizeof(options->error_message),
                 "Invalid backend '%s' (expected 'fftw' or 'gpu').", argv[i]);
        return PARSE_ERROR;
      }
    } else if (strcmp(arg, "-mpi") == 0 || strcmp(arg, "-g2g") == 0) {
      const bool is_mpi = strcmp(arg, "-mpi") == 0;
      bool *seen = is_mpi ? &seen_mpi : &seen_g2g;
      bool *value = is_mpi ? &options->use_mpi : &options->use_g2g;
      if (*seen) {
        snprintf(options->error_message, sizeof(options->error_message),
                 "Option '%s' given more than once.", arg);
        return PARSE_ERROR;
      }
      *seen = true;
      if (i + 1 >= argc || !parse_flag(argv[i + 1], value)) {
        snprintf(options->error_message, sizeof(options->error_message),
                 "Option '%s' requires a '0' or '1' argument.", arg);
        return PARSE_ERROR;
      }
      i += 1;
    } else if (strcmp(arg, "-p") == 0) {
      if (seen_p) {
        return parse_error(options, "Option '-p' given more than once.");
      }
      seen_p = true;
      int planning = 0;
      if (i + 1 >= argc || !parse_positive_int(argv[i + 1], &planning)) {
        return parse_error(options,
                           "Option '-p' requires an integer in [1, 4].");
      }
      i += 1;
      switch (planning) {
      case 1:
        options->planning_mode = FFT_ESTIMATE;
        break;
      case 2:
        options->planning_mode = FFT_MEASURE;
        break;
      case 3:
        options->planning_mode = FFT_PATIENT;
        break;
      case 4:
        options->planning_mode = FFT_EXHAUSTIVE;
        break;
      default:
        return parse_error(options,
                           "Option '-p' requires an integer in [1, 4].");
      }
    } else if (strcmp(arg, "-t") == 0) {
      if (seen_t) {
        return parse_error(options, "Option '-t' given more than once.");
      }
      seen_t = true;
      if (i + 1 >= argc ||
          !parse_nonnegative_time(argv[i + 1], &options->max_plan_time)) {
        return parse_error(options,
                           "Option '-t' requires a non-negative number.");
      }
      i += 1;
    } else {
      snprintf(options->error_message, sizeof(options->error_message),
               "Unknown option '%s'.", arg);
      return PARSE_ERROR;
    }
  }

  if (help) {
    return PARSE_HELP;
  }

  if (!seen_b) {
    options->backend = (fft_lib)fft_lib_default_library();
  }
  if (!backend_available(options->backend)) {
    snprintf(options->error_message, sizeof(options->error_message),
             "Backend '%s' is not available in this build.",
             backend_name(options->backend));
    return PARSE_ERROR;
  }
  if (!seen_mpi) {
    options->use_mpi = mpi_backend_available(options->backend);
  } else if (options->use_mpi && !mpi_backend_available(options->backend)) {
    return parse_error(
        options, "The MPI backend is not available for this backend/build.");
  }
  if (!seen_g2g) {
    options->use_g2g = g2g_available();
  } else if (options->use_g2g && !g2g_available()) {
    return parse_error(options,
                       "GPU-to-GPU communication is not available in this "
                       "build.");
  }
  return PARSE_OK;
}

static int run_perftests(const perftest_options *options) {
  const int status =
      fft_init_lib(options->backend, options->planning_mode, options->use_mpi,
                   true, NULL, options->max_plan_time);
  const bool is_root = cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0;
  if (status != 0) {
    if (is_root) {
      fprintf(stderr,
              "Error: Failed to initialize the FFT library "
              "(backend '%s').\n",
              backend_name(options->backend));
    }
    return 1;
  }
  if (options->use_mpi && !fft_lib_use_mpi()) {
    if (is_root) {
      fprintf(stderr, "Error: The MPI backend was requested but is not "
                      "available.\n");
    }
    fft_finalize_lib(NULL);
    return 1;
  }

  const int *fft_size = options->fft_size;
  const int number_of_runs = options->number_of_runs;
  run_test_c2c(fft_size, number_of_runs);
  run_test_r2c(fft_size, number_of_runs, false);
  run_test_r2c(fft_size, number_of_runs, true);
  run_test_ray_c2c(fft_size, number_of_runs);
  run_test_ray_r2c(fft_size, number_of_runs, false);
  run_test_ray_r2c(fft_size, number_of_runs, true);

  fft_print_timing_report(0.01, cp_mpi_get_comm_world());
  fft_finalize_timer();
  fft_finalize_lib(NULL);
  return 0;
}

int main(int argc, char *argv[]) {
  perftest_options options;
  const enum parse_result parse_status = parse_options(argc, argv, &options);

  /* The application options have been consumed by the parser; MPI only needs
   * to see the program name. */
  int mpi_argc = 1;
  char *mpi_argv[2] = {argv[0], NULL};
  char **mpi_argv_ptr = mpi_argv;
  cp_mpi_init(&mpi_argc, &mpi_argv_ptr, options.use_g2g);

  const int my_rank = cp_mpi_comm_rank(cp_mpi_get_comm_world());
  int result = 0;
  if (parse_status == PARSE_HELP) {
    if (my_rank == 0) {
      print_usage(stdout, argv[0]);
    }
  } else if (parse_status == PARSE_ERROR) {
    if (my_rank == 0) {
      fprintf(stderr, "Error: %s\n", options.error_message);
      print_usage(stderr, argv[0]);
    }
    result = 1;
  } else {
    if (my_rank == 0) {
      printf("Number of processes: %i\n",
             cp_mpi_comm_size(cp_mpi_get_comm_world()));
      printf("Number of threads per process: %i\n", omp_get_max_threads());
      printf("FFT size: %i %i %i, repetitions: %i\n", options.fft_size[0],
             options.fft_size[1], options.fft_size[2], options.number_of_runs);
      printf("Backend: %s, MPI backend: %s, G2G communication: %s, "
             "planning mode: %i, planner time limit: %g s\n",
             backend_name(options.backend), options.use_mpi ? "on" : "off",
             options.use_g2g ? "on" : "off", options.planning_mode + 1,
             options.max_plan_time);
      fflush(stdout);
    }
    cp_mpi_barrier(cp_mpi_get_comm_world());

    const int device_count = offload_get_device_count();
    if (device_count > 0) {
      offload_set_chosen_device(my_rank % device_count);
    }

    result = run_perftests(&options);
  }

  cp_mpi_finalize();
  return result;
}

// EOF
