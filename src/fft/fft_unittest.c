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
#include "../offload/offload_runtime.h"
#include "fft_gpu_mpi.h"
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
 * \brief Command-line configuration of a unit-test run.
 ******************************************************************************/
typedef struct {
  fft_lib backend;
  bool use_mpi;
  bool use_g2g;
  char error_message[160];
} unittest_options;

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
  fprintf(output,
          "Usage: %s [options]\n"
          "\n"
          "Unit tests for the FFT library. Without parameters, the tests are\n"
          "run with default options. Each option may be given at most once.\n"
          "\n"
          "  -b [fftw|gpu]      FFT backend (default: gpu if available,\n"
          "                     else fftw)\n"
          "  -mpi [0|1]         Use the MPI backend (default: 1 if available)\n"
          "  -g2g [0|1]         Use GPU-to-GPU communication (default: 1 if\n"
          "                     available)\n"
          "  -h                 Print this help\n"
          "\n"
          "Example: mpiexec -n 2 %s -b gpu -mpi 1 -g2g 1\n",
          program_name, program_name);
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

static enum parse_result parse_error(unittest_options *options,
                                     const char *message) {
  snprintf(options->error_message, sizeof(options->error_message), "%s",
           message);
  return PARSE_ERROR;
}

static enum parse_result parse_options(const int argc, char *argv[],
                                       unittest_options *options) {
  options->backend = FFT_LIB_DEFAULT;
  options->use_mpi = false;
  options->use_g2g = false;
  options->error_message[0] = '\0';

  bool seen_b = false, seen_mpi = false, seen_g2g = false, seen_h = false;
  bool help = false;

  for (int i = 1; i < argc; i++) {
    const char *arg = argv[i];
    if (strcmp(arg, "-h") == 0) {
      if (seen_h) {
        return parse_error(options, "Option '-h' given more than once.");
      }
      seen_h = true;
      help = true;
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
    } else if (arg[0] != '-') {
      /* Ignore positional arguments: the regression test harness launches
       * unit tests with the CP2K root directory as first argument. */
      continue;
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

/*******************************************************************************
 * \brief Entry point of the FFT unit-test program.
 * \param argc Number of command-line arguments.
 * \param argv Command-line arguments.
 * \return Exit status (0 on success).
 ******************************************************************************/
int main(int argc, char *argv[]) {
  unittest_options options;
  const enum parse_result parse_status = parse_options(argc, argv, &options);

  /* The application options have been consumed by the parser; MPI only needs
   * to see the program name. */
  int mpi_argc = 1;
  char *mpi_argv[2] = {argv[0], NULL};
  char **mpi_argv_ptr = mpi_argv;
  cp_mpi_init(&mpi_argc, &mpi_argv_ptr, options.use_g2g);

  const int my_rank = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  if (parse_status == PARSE_HELP) {
    if (my_rank == 0) {
      print_usage(stdout, argv[0]);
    }
    cp_mpi_finalize();
    return 0;
  }
  if (parse_status == PARSE_ERROR) {
    if (my_rank == 0) {
      fprintf(stderr, "Error: %s\n", options.error_message);
      print_usage(stderr, argv[0]);
    }
    cp_mpi_finalize();
    return 1;
  }

  const int device_count = offload_get_device_count();
  if (device_count > 0) {
    offload_set_chosen_device(my_rank % device_count);
  }

  const double threshold = 1e-4;
  const int backend = options.backend;
  const bool test_use_mpi = options.use_mpi;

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
