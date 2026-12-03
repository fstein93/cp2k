/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_driver.h"
#include "fft_lib.h"
#include "fft_redistribution.h"
#include "fft_timer.h"
#include "fft_utils.h"

#include "../base/cp_assert.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*******************************************************************************
 * \brief Fill the missing half of the z=0 plane with conjugate mirrors.
 *
 * The half-space layout stores only half of the z=0 plane.  The real-to-complex
 * inverse transform, however, operates on the complete plane, so the missing
 * entries are reconstructed as the conjugate of their stored mirror partners.
 ******************************************************************************/
/*******************************************************************************
 * \brief Scatter the stored g-space coefficients into the r2c buffer.
 *
 * The first `number_of_conj` entries correspond to stored n<0 vectors and must
 * be conjugated when written to the (+kz) r2c buffer; the remaining entries are
 * the self-conjugate z=0 plane and are written directly.
 ******************************************************************************/
static void scatter_pos_to_buffer(double complex *restrict buffer,
                                  int (*index_to_pos)[2],
                                  const int number_of_pos,
                                  const int number_of_conj,
                                  const double complex *restrict grid_gs) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "scatter_pos_to_buffer");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

#pragma omp parallel for default(none) shared(                                 \
        number_of_conj, index_to_pos, buffer, grid_gs)
  for (int i = 0; i < number_of_conj; i++)
    buffer[index_to_pos[i][1]] = conj(grid_gs[index_to_pos[i][0]]);
#pragma omp parallel for default(none) shared(                                 \
        number_of_pos, number_of_conj, index_to_pos, buffer, grid_gs)
  for (int i = number_of_conj; i < number_of_pos; i++)
    buffer[index_to_pos[i][1]] = grid_gs[index_to_pos[i][0]];
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Extract the stored g-space coefficients from the r2c buffer.
 *
 * The first `number_of_conj` entries correspond to stored n<0 vectors and are
 * conjugated from the (+kz) buffer; the remaining entries are the z=0 plane.
 ******************************************************************************/
static void scatter_buffer_to_pos(const double complex *restrict buffer,
                                  int (*index_to_pos)[2],
                                  const int number_of_pos,
                                  const int number_of_conj,
                                  double complex *restrict grid_gs,
                                  const double scaling_factor) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "scatter_buffer_to_pos");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

#pragma omp parallel for default(none) shared(                                 \
        number_of_conj, index_to_pos, buffer, grid_gs, scaling_factor)
  for (int i = 0; i < number_of_conj; i++)
    grid_gs[index_to_pos[i][0]] =
        scaling_factor * conj(buffer[index_to_pos[i][1]]);
#pragma omp parallel for default(none) shared(                                 \
        number_of_pos, number_of_conj, index_to_pos, buffer, grid_gs,          \
        scaling_factor)
  for (int i = number_of_conj; i < number_of_pos; i++)
    grid_gs[index_to_pos[i][0]] =
        scaling_factor * buffer[index_to_pos[i][1]];
  fft_stop_timer(fft_timer_handle);
}

static void apply_z0_mirror(double complex *restrict buffer,
                            const double complex *restrict grid_gs,
                            int (*index_to_z0)[2],
                            const int number_of_z0_points) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "apply_z0_mirror");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  if (index_to_z0 == NULL || number_of_z0_points <= 0)
    { fft_stop_timer(fft_timer_handle); return; }
#pragma omp parallel for default(none) shared(                                 \
        number_of_z0_points, index_to_z0, grid_gs, buffer)
  for (int i = 0; i < number_of_z0_points; i++)
    buffer[index_to_z0[i][1]] = conj(grid_gs[index_to_z0[i][0]]);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Registers all FFTs using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_blocked(const int npts_global[3],
                             int (*proc2local_rs)[3][2],
                             int (*proc2local_ms)[3][2],
                             int (*proc2local_gs)[3][2], cp_mpi_comm_t comm,
                             const cp_mpi_comm_t sub_comm[2]) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_blocked");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);


  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  int (*my_bounds_rs)[2] = proc2local_rs[my_process];
  int (*my_bounds_ms)[2] = proc2local_ms[my_process];
  int (*my_bounds_gs)[2] = proc2local_gs[my_process];

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {my_bounds_rs[0][1], my_bounds_rs[1][1],
                         my_bounds_rs[2][1]};
  int fft_sizes_ms[3] = {my_bounds_ms[0][1], my_bounds_ms[1][1],
                         my_bounds_ms[2][1]};
  int fft_sizes_gs[3] = {my_bounds_gs[0][1], my_bounds_gs[1][1],
                         my_bounds_gs[2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // 2D FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_2d_distributed(
            true, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_2, grid_buffer_1);
        fft_register_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_2, grid_buffer_1);

      } else {
        fft_register_1d_local(true, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_1, grid_buffer_2);
        fft_register_1d_local(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_1, grid_buffer_2);

        // Perform the second FFT
        fft_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_2, grid_buffer_1);
        fft_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_2, grid_buffer_1);
      }
    }

    fft_register_1d_local(true, npts_global[2],
                          fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                          fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                          grid_buffer_1, grid_buffer_2);
    fft_register_1d_local(false, npts_global[2],
                          fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                          npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                          grid_buffer_1, grid_buffer_2);
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_use_mpi()) {
      // 3D FFT (z_D,y,x) -> (y_D,z,x)
      fft_3d_distributed(
          true, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
      fft_3d_distributed(
          false, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
    } else {
      fft_register_2d_local(
          true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
          true, false, grid_buffer_2, grid_buffer_1);
      fft_register_2d_local(
          false, (const int[2]){npts_global[0], npts_global[1]},
          fft_sizes_ms[2], false, true, grid_buffer_2, grid_buffer_1);

      fft_register_1d_local(true, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                            fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_1, grid_buffer_2);
    }
  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // 2D FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_3d_distributed(
            true,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_2, grid_buffer_1);
        fft_register_3d_distributed(
            false,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_1, grid_buffer_2);
      } else {
        fft_register_1d_local(true, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_1, grid_buffer_2);
        fft_register_1d_local(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_2, grid_buffer_1);

        // Perform the second FFT
        fft_register_2d_local(
            true, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_ms[0], true, false, grid_buffer_2, grid_buffer_1);
        fft_register_2d_local(
            false, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_gs[0], false, true, grid_buffer_1, grid_buffer_2);
      }
    }
  } else {
    fft_register_3d_local(true, npts_global, 1, false, false, grid_buffer_1,
                          grid_buffer_2);
    fft_register_3d_local(false, npts_global, 1, false, false, grid_buffer_1,
                          grid_buffer_2);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Registers all FFTs using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_blocked(const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int (*proc2local_gs)[3][2], cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_r2c_blocked");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);


  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  int (*my_bounds_rs)[2] = proc2local_rs[my_process];
  int (*my_bounds_ms)[2] = proc2local_ms[my_process];
  int (*my_bounds_gs)[2] = proc2local_gs[my_process];

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {my_bounds_rs[0][1], my_bounds_rs[1][1],
                         my_bounds_rs[2][1]};
  int fft_sizes_ms[3] = {my_bounds_ms[0][1], my_bounds_ms[1][1],
                         my_bounds_ms[2][1]};
  int fft_sizes_gs[3] = {my_bounds_gs[0][1], my_bounds_gs[1][1],
                         my_bounds_gs[2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        fft_register_2d_r2c_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], (double *)grid_buffer_2, grid_buffer_1);
        fft_register_2d_c2r_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], grid_buffer_2, (double *)grid_buffer_1);
      } else {
        fft_register_1d_r2c_local(
            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
            (double *)grid_buffer_1, grid_buffer_2);
        fft_register_1d_c2r_local(
            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
            npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_1, (double *)grid_buffer_2);

        // Perform the second FFT
        fft_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_2, grid_buffer_1);
        fft_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_2, grid_buffer_1);
      }
    }
    fft_register_1d_local(true, npts_global[2],
                          fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                          fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                          grid_buffer_1, grid_buffer_2);
    fft_register_1d_local(false, npts_global[2],
                          fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                          npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                          grid_buffer_1, grid_buffer_2);
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_use_mpi()) {
      // Perform the distributed 3D FFT in one shot (z_d,y,x)->(y_D,z,x)
      // Returns transposed layout (z_d,y,x) -> (y_d,z,x)
      fft_register_3d_r2c_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], (double *)grid_buffer_2, grid_buffer_1);
      fft_register_3d_c2r_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, (double *)grid_buffer_1);
    } else {
      if (fft_lib_has_guru_interface()) {
        // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
        fft_iodim dims[2] = {
            {.n = npts_global[1], .is = fft_sizes_ms[2], .os = 1},
            {.n = npts_global[0],
             .is = npts_global[1] * fft_sizes_ms[2],
             .os = npts_global[1]}};
        fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                                 .is = 1,
                                 .os =
                                     (npts_global[0] / 2 + 1) * npts_global[1]};
        fft_register_guru_r2c(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                              (double *)grid_buffer_2, grid_buffer_1);
        fft_iodim dims2[2] = {
            {.n = npts_global[1], .is = 1, .os = fft_sizes_ms[2]},
            {.n = npts_global[0],
             .is = npts_global[1],
             .os = npts_global[1] * fft_sizes_ms[2]}};
        fft_iodim howmany_dim2 = {.n = fft_sizes_ms[2],
                                  .is = npts_global_gspace[0] *
                                        npts_global_gspace[1],
                                  .os = 1};
        fft_register_guru_c2r(2, dims2, 1, &howmany_dim2, omp_get_max_threads(),
                              grid_buffer_2, (double *)grid_buffer_1);
      } else {
        // Perform the first FFT
        fft_register_1d_r2c_local(
            npts_global[0], npts_global[1] * fft_sizes_rs[2], true, false,
            npts_global[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
            (double *)grid_buffer_1, grid_buffer_2);
        fft_register_1d_c2r_local(
            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
            npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_2, (double *)grid_buffer_1);
        // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
        fft_register_1d_local(true, npts_global[1],
                              npts_global_gspace[0] * fft_sizes_rs[2], true,
                              false, npts_global_gspace[0] * fft_sizes_rs[2],
                              npts_global[1], grid_buffer_2, grid_buffer_1);
        fft_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_2, grid_buffer_1);
      }
      fft_register_1d_local(true, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                            fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_1, grid_buffer_2);
    }
  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_use_mpi()) {
        // Perform the first FFT in z-direction (x_d,y,z)->(x_d,y,z)
        fft_register_1d_local(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, false,
                              npts_global[2], npts_global[2], grid_buffer_1,
                              grid_buffer_2);
        fft_register_1d_local(false, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, false,
                              npts_global[2], npts_global[2], grid_buffer_1,
                              grid_buffer_2);

        // Perform the first two FFTs in x- and y-direction
        // transpose the first two indices (is cheaper)
        // (x_d,y,z) -> (y_d,x,z)
        fft_register_2d_r2c_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], (double *)grid_buffer_2, grid_buffer_1);
        fft_register_2d_c2r_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], grid_buffer_2, (double *)grid_buffer_1);
      } else {
        // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
        fft_register_2d_local(
            true, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_gs[0], true, false, grid_buffer_2, grid_buffer_1);
        fft_register_2d_local(
            false, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_gs[0], false, true, grid_buffer_1, grid_buffer_2);

        // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
        fft_register_1d_r2c_local(
            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
            (double *)grid_buffer_1, grid_buffer_2);
        fft_register_1d_c2r_local(
            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
            npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_2, (double *)grid_buffer_1);
      }
    }
  } else {
    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      const fft_iodim dims[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_register_guru_r2c(3, dims, 0, NULL, omp_get_max_threads(),
                            (double *)grid_buffer_1, grid_buffer_2);
      fft_iodim dims2[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_register_guru_c2r(3, dims2, 0, NULL, omp_get_max_threads(),
                            grid_buffer_1, (double *)grid_buffer_2);
    } else {
      // first FFT (x,y,z) -> (x,y,z)
      fft_register_1d_r2c_local(npts_global[0], npts_global[1] * npts_global[2],
                                true, true, npts_global[1] * npts_global[2],
                                npts_global[0] / 2 + 1, (double *)grid_buffer_2,
                                grid_buffer_1);
      fft_register_1d_c2r_local(npts_global[0], npts_global[1] * npts_global[2],
                                true, true, npts_global[1] * npts_global[2],
                                npts_global[1] * npts_global[2], grid_buffer_2,
                                (double *)grid_buffer_1);
      // second FFT (x,y,z) -> (x,y,z)
      fft_register_2d_local(
          true, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, grid_buffer_1, grid_buffer_2);
      fft_register_2d_local(
          false, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, grid_buffer_1, grid_buffer_2);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_ray(const int npts_global[3], int (*proc2local_rs)[3][2],
                         int (*proc2local_ms)[3][2], int *rays_per_process,
                         cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_ray");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);


  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_2d_distributed(
            true, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);
        fft_register_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);
      }
    } else {
      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_register_1d_local(true, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            grid_buffer_2, grid_buffer_1);
      fft_register_1d_local(false, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                            grid_buffer_2, grid_buffer_1);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_register_1d_local(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_1, grid_buffer_2);
    }

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
    fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
  } else if (proc_grid[0] > 1) {
    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_register_2d_local(true, (const int[2]){npts_global[0], npts_global[1]},
                          fft_sizes_ms[2], true, false, grid_buffer_1,
                          grid_buffer_2);
    fft_register_2d_local(false, (const int[2]){npts_global[0], npts_global[1]},
                          fft_sizes_rs[2], false, true, grid_buffer_2,
                          grid_buffer_1);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
    fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
  } else if (proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_2d_distributed(
            true, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);
        fft_register_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);
      }
    } else {
      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_register_1d_local(true, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            grid_buffer_2, grid_buffer_1);
      fft_register_1d_local(false, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                            grid_buffer_2, grid_buffer_1);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_register_1d_local(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_1, grid_buffer_2);
    }

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
    fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
  } else {
    fft_register_3d_local(true, npts_global, 1, false, false, grid_buffer_2,
                          grid_buffer_1);
    fft_register_3d_local(false, npts_global, 1, false, false, grid_buffer_2,
                          grid_buffer_1);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_r2c_ray(const int npts_global[3],
                             const int npts_global_gspace[3],
                             int (*proc2local_rs)[3][2],
                             int (*proc2local_ms)[3][2], int *rays_per_process,
                             cp_mpi_comm_t comm,
                             const cp_mpi_comm_t sub_comm[2]) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_r2c_ray");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);


  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_2d_r2c_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], (double *)grid_buffer_1, grid_buffer_2);
        fft_register_2d_c2r_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], grid_buffer_1, (double *)grid_buffer_2);
      }

      fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);

    } else {
      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_register_1d_r2c_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_2, grid_buffer_1);
      fft_register_1d_c2r_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_2, (double *)grid_buffer_1);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_register_1d_local(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_1, grid_buffer_2);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
    }
  } else if (proc_grid[0] > 1) {
    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      fft_iodim dims[2] = {
          {.n = npts_global[1], .is = fft_sizes_ms[2], .os = 1},
          {.n = npts_global[0],
           .is = npts_global[1] * fft_sizes_ms[2],
           .os = npts_global[1]}};
      fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                               .is = 1,
                               .os = npts_global_gspace[0] *
                                     npts_global_gspace[1]};
      fft_register_guru_r2c(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                            (double *)grid_buffer_1, grid_buffer_2);
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      fft_iodim dims2[2] = {
          {.n = npts_global[1], .is = 1, .os = fft_sizes_ms[2]},
          {.n = npts_global[0],
           .is = npts_global[1],
           .os = npts_global[1] * fft_sizes_ms[2]}};
      fft_iodim howmany_dim2 = {.n = fft_sizes_ms[2],
                                .is = npts_global_gspace[0] *
                                      npts_global_gspace[1],
                                .os = 1};
      // two subsequent FFTs (z_d,x,y) -> (x,y,z_d)
      fft_register_guru_c2r(2, dims2, 1, &howmany_dim2, omp_get_max_threads(),
                            grid_buffer_1, (double *)grid_buffer_2);
    } else {
      // The first two FFTs can be performed locally
      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_register_1d_r2c_local(
          npts_global[0], npts_global[1] * fft_sizes_ms[2], true, false,
          npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_2, grid_buffer_1);
      fft_register_1d_c2r_local(
          npts_global[0], npts_global[1] * fft_sizes_ms[2], false, true,
          npts_global[0] / 2 + 1, npts_global[1] * fft_sizes_ms[2],
          grid_buffer_2, (double *)grid_buffer_1);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_register_1d_local(true, npts_global[1],
                            npts_global_gspace[0] * fft_sizes_ms[2], true,
                            false, npts_global_gspace[0] * fft_sizes_ms[2],
                            npts_global[1], grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(
          false, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], false,
          true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2],
          grid_buffer_1, grid_buffer_2);
    }

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
    fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays, false,
                          false, npts_global[2], npts_global[2], grid_buffer_1,
                          grid_buffer_2);
  } else if (proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_register_2d_r2c_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], (double *)grid_buffer_1, grid_buffer_2);
        fft_register_2d_c2r_distributed(
            (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
            sub_comm[1], grid_buffer_1, (double *)grid_buffer_2);
      }

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);

    } else {
      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_register_1d_r2c_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_2, grid_buffer_1);
      fft_register_1d_c2r_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_2, (double *)grid_buffer_1);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_register_1d_local(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_1, grid_buffer_2);

      // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
      fft_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_1, grid_buffer_2);
    }
  } else {
    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      const fft_iodim dims[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_register_guru_r2c(3, dims, 0, NULL, omp_get_max_threads(),
                            (double *)grid_buffer_2, grid_buffer_1);
      fft_iodim dims2[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_register_guru_c2r(3, dims2, 0, NULL, omp_get_max_threads(),
                            grid_buffer_2, (double *)grid_buffer_1);
    } else {
      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_register_1d_r2c_local(npts_global[0], npts_global[1] * npts_global[2],
                                true, true, npts_global[1] * npts_global[2],
                                npts_global[1] * npts_global[2],
                                (double *)grid_buffer_1, grid_buffer_2);
      fft_register_1d_c2r_local(npts_global[0], npts_global[1] * npts_global[2],
                                true, true, npts_global[1] * npts_global[2],
                                npts_global[1] * npts_global[2], grid_buffer_1,
                                (double *)grid_buffer_2);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_register_2d_local(
          true, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, grid_buffer_2, grid_buffer_1);
      fft_register_2d_local(
          false, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, grid_buffer_2, grid_buffer_1);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_blocked(const double complex *restrict grid_rs, bool is_complex,
                       double complex *restrict grid_gs, int *index_to_cart,
                       const int npts_gs_local, const int npts_global[3],
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
                       int (*proc2local_y_gs)[2],
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_b");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_b_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  int (*my_bounds_rs)[2] = proc2local_rs[my_process];
  int (*my_bounds_ms)[2] = proc2local_ms[my_process];
  int (*my_bounds_gs)[2] = proc2local_gs[my_process];

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {my_bounds_rs[0][1], my_bounds_rs[1][1],
                         my_bounds_rs[2][1]};
  int fft_sizes_ms[3] = {my_bounds_ms[0][1], my_bounds_ms[1][1],
                         my_bounds_ms[2][1]};
  int fft_sizes_gs[3] = {my_bounds_gs[0][1], my_bounds_gs[1][1],
                         my_bounds_gs[2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);
  const int number_of_points_to_scale =
      index_to_cart != NULL ? npts_gs_local : product3(fft_sizes_gs);
  const int stride_size = 1;

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        if (is_complex) {
          transpose_local_complex_block(grid_rs, grid_buffer_2, fft_sizes_rs[1],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2]);
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
          transpose_local_complex_block(
              grid_buffer_1, grid_buffer_2, fft_sizes_rs[1], fft_sizes_rs[0],
              fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
              fft_sizes_rs[0], fft_sizes_rs[2]);
        }

        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // 2D FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_2d_distributed(true, (const int[2]){npts_global[1], npts_global[0]},
                           fft_sizes_rs[2], sub_comm[1], grid_buffer_2,
                           grid_buffer_1);

        // Perform second redistribution and transpose
        // (x_d,y,z_d) -> (z,x_d,y_d)
        collect_z_and_distribute_y_blocked_transpose_pack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);
      } else {
        if (is_complex) {
          memcpy(grid_buffer_1, grid_rs,
                 product3(fft_sizes_rs) * sizeof(double complex));
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_1, grid_rs_double)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
        }

        fft_1d_local(true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                     npts_global[0], grid_buffer_1, grid_buffer_2);

        // Pack buffers
        collect_y_and_distribute_x_blocked_pack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Communicate buffers
        collect_y_and_distribute_x_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Perform the second FFT
        fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                     true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                     npts_global[1], grid_buffer_2, grid_buffer_1);

        // Pack the buffer
        collect_z_and_distribute_y_blocked_pack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);
      }
    }

    // Exchange data
    collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                            redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart != NULL) {
      fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                   npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, index_to_cart, grid_gs, grid_buffer_2, scaling_factor)
      for (int index = 0; index < npts_gs_local; index++) {
        grid_gs[index] = scaling_factor * grid_buffer_2[index_to_cart[index]];
      }
    } else {
      fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                   npts_global[2], grid_buffer_1, grid_gs);
      zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
              &stride_size);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_use_mpi()) {
      // Perform the distributed 3D FFT in one shot
      // First, we need to change to the correct layout (x,y,z_d) -> (z_d,y,x)
      if (is_complex) {
        transpose_xyz2zyx(grid_rs, grid_buffer_2, fft_sizes_rs[0],
                          fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[1],
                          fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[0]);
      } else {
        const double *grid_rs_double = (const double *)grid_rs;
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
        transpose_xyz2zyx(grid_buffer_1, grid_buffer_2, fft_sizes_rs[0],
                          fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[1],
                          fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[0]);
      }
      // 3D FFT (z_D,y,x) -> (y_D,z,x)
      fft_3d_distributed(
          true, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
      // Transpose the data (y_D,z,x) -> (x,y_D,z)
      if (index_to_cart != NULL) {
#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, index_to_cart, grid_buffer_1, grid_gs, scaling_factor)
        for (int index = 0; index < npts_gs_local; index++) {
          grid_gs[index] = scaling_factor * grid_buffer_1[index_to_cart[index]];
        }
      } else {
        transpose_local_complex(grid_buffer_1, grid_gs, fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2],
                                fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2]);
        zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
                &stride_size);
      }
    } else {
      if (is_complex) {
        memcpy(grid_buffer_2, grid_rs,
               product3(fft_sizes_rs) * sizeof(double complex));
      } else {
        const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_2, grid_rs_double)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
      }

      fft_2d_local(true, (const int[2]){npts_global[0], npts_global[1]},
                   fft_sizes_rs[2], true, false, grid_buffer_2, grid_buffer_1);

      // Perform second transpose
      collect_z_and_distribute_y_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_y_gs);
      collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);

      // Perform the third FFT
      if (index_to_cart != NULL) {
        fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, index_to_cart, grid_gs, grid_buffer_2, scaling_factor)
        for (int index = 0; index < npts_gs_local; index++) {
          grid_gs[index] = scaling_factor * grid_buffer_2[index_to_cart[index]];
        }
      } else {
        fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_gs);
        zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
                &stride_size);
      }
    }
  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        if (is_complex) {
          transpose_local_complex_block(grid_rs, grid_buffer_2, fft_sizes_rs[1],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2]);
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
          transpose_local_complex_block(
              grid_buffer_1, grid_buffer_2, fft_sizes_rs[1], fft_sizes_rs[0],
              fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
              fft_sizes_rs[0], fft_sizes_rs[2]);
        }

        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // 2D FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_3d_distributed(
            true,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_2, grid_buffer_1);
      } else {
        if (is_complex) {
          memcpy(grid_buffer_1, grid_rs,
                 product3(fft_sizes_rs) * sizeof(double complex));
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_1, grid_rs_double)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
        }

        fft_1d_local(true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                     npts_global[0], grid_buffer_1, grid_buffer_2);

        // Pack buffers
        collect_y_and_distribute_x_blocked_pack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Communicate buffers
        collect_y_and_distribute_x_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Perform the second FFT
        fft_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_ms[0], true, false, grid_buffer_2,
                     grid_buffer_1);
      }
    }

    // Perform the third FFT
    if (index_to_cart != NULL) {
#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, index_to_cart, grid_gs, grid_buffer_1, scaling_factor)
      for (int index = 0; index < npts_gs_local; index++) {
        grid_gs[index] = scaling_factor * grid_buffer_1[index_to_cart[index]];
      }
    } else {
#pragma omp parallel for simd default(none)                                    \
    shared(number_of_points_to_scale, grid_gs, grid_buffer_1, scaling_factor)
      for (int index = 0; index < number_of_points_to_scale; index++) {
        grid_gs[index] = scaling_factor * grid_buffer_1[index];
      }
    }
  } else {
    if (is_complex) {
      memcpy(grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double complex));
    } else {
      const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_1, grid_rs_double)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
    }

    if (index_to_cart != NULL) {
      fft_3d_local(true, npts_global, 1, false, false, grid_buffer_1,
                   grid_buffer_2);

#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, index_to_cart, grid_gs, grid_buffer_2, scaling_factor)
      for (int index = 0; index < npts_gs_local; index++) {
        grid_gs[index] = scaling_factor * grid_buffer_2[index_to_cart[index]];
      }
    } else {
      fft_3d_local(true, npts_global, 1, false, false, grid_buffer_1, grid_gs);
      zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
              &stride_size);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_blocked(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r2c_b");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r2c_b_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  int (*my_bounds_rs)[2] = proc2local_rs[my_process];
  int (*my_bounds_ms)[2] = proc2local_ms[my_process];
  int (*my_bounds_gs)[2] = proc2local_gs[my_process];

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {my_bounds_rs[0][1], my_bounds_rs[1][1],
                         my_bounds_rs[2][1]};
  int fft_sizes_ms[3] = {my_bounds_ms[0][1], my_bounds_ms[1][1],
                         my_bounds_ms[2][1]};
  int fft_sizes_gs[3] = {my_bounds_gs[0][1], my_bounds_gs[1][1],
                         my_bounds_gs[2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);
  const int number_of_points_to_scale =
      index_to_cart_pos != NULL
          ? number_of_negative_points + number_of_positive_points
          : product3(fft_sizes_gs);
  const int stride_size = 1;

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // Padd the z-direction as required by FFTW
        transpose_local_double_block(
            grid_rs, (double *)grid_buffer_2, fft_sizes_rs[1], npts_global[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
            2 * npts_global_gspace[0], fft_sizes_rs[2]);
        fft_2d_r2c_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1],
                               (double *)grid_buffer_2, grid_buffer_1);

        // Perform second redistribution and transpose
        // (x_d,y,z_d) -> (z,x_d,y_d)
        collect_z_and_distribute_y_blocked_transpose_pack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);
      } else {
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        fft_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                         npts_global[0] / 2 + 1, (double *)grid_buffer_1,
                         grid_buffer_2);

        // Pack buffer
        collect_y_and_distribute_x_blocked_pack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Communicate buffer
        collect_y_and_distribute_x_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Perform the second FFT
        fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                     true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                     npts_global[1], grid_buffer_2, grid_buffer_1);

        // Pack the buffer
        collect_z_and_distribute_y_blocked_pack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);
      }
    }

    // Exchange data
    collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                            redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                   npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none)                                         \
    shared(number_of_positive_points, index_to_cart_pos, grid_gs,              \
               grid_buffer_2, scaling_factor)
      for (int index = 0; index < number_of_positive_points; index++) {
        grid_gs[index_to_cart_pos[index][0]] =
            scaling_factor * grid_buffer_2[index_to_cart_pos[index][1]];
      }
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_cart_neg, grid_gs,              \
               grid_buffer_2, scaling_factor)
      for (int index = 0; index < number_of_negative_points; index++) {
        grid_gs[index_to_cart_neg[index][0]] =
            scaling_factor * conj(grid_buffer_2[index_to_cart_neg[index][1]]);
      }
    } else {
      fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                   npts_global[2], grid_buffer_1, grid_gs);
      zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
              &stride_size);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_use_mpi()) {

      // We need to reorder the data because the data is padded for the
      // distributed case (x,y,z_d) -> (z_d,y,x)
      transpose_xyz2zyx_double(grid_rs, (double *)grid_buffer_2, npts_global[0],
                               npts_global[1], fft_sizes_rs[2], fft_sizes_rs[1],
                               fft_sizes_rs[2], fft_sizes_rs[1],
                               2 * npts_global_gspace[0]);
      // Perform the distributed 3D FFT in one shot (z_d,y,x)->(y_D,z,x)
      // Returns transposed layout (z_d,y,x) -> (y_d,z,x)
      fft_3d_r2c_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], (double *)grid_buffer_2, grid_buffer_1);

      // Exchange the first two dimensions to arrive at the correct layout
      // Transpose the data (y_D,z,x) -> (x,y_D,z)
      if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
#pragma omp parallel for default(none)                                         \
    shared(number_of_positive_points, index_to_cart_pos, grid_gs,              \
               grid_buffer_1, scaling_factor)
        for (int index = 0; index < number_of_positive_points; index++) {
          grid_gs[index_to_cart_pos[index][0]] =
              scaling_factor * grid_buffer_1[index_to_cart_pos[index][1]];
        }
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_cart_neg, grid_gs,              \
               grid_buffer_1, scaling_factor)
        for (int index = 0; index < number_of_negative_points; index++) {
          grid_gs[index_to_cart_neg[index][0]] =
              scaling_factor * conj(grid_buffer_1[index_to_cart_neg[index][1]]);
        }
      } else {
        transpose_local_complex(grid_buffer_1, grid_gs, fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2],
                                fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2]);
      }
    } else {
      if (fft_lib_has_guru_interface()) {
        memcpy((double *)grid_buffer_2, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
        const fft_iodim dims[2] = {
            {.n = npts_global[1], .is = fft_sizes_ms[2], .os = 1},
            {.n = npts_global[0],
             .is = npts_global[1] * fft_sizes_ms[2],
             .os = npts_global[1]}};
        const fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                                       .is = 1,
                                       .os = (npts_global[0] / 2 + 1) *
                                             npts_global[1]};
        fft_guru_r2c(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                     (double *)grid_buffer_2, grid_buffer_1);
      } else {
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        // Perform the first FFT
        fft_1d_r2c_local(npts_global[0], npts_global[1] * fft_sizes_rs[2], true,
                         false, npts_global[1] * fft_sizes_rs[2],
                         npts_global[0] / 2 + 1, (double *)grid_buffer_1,
                         grid_buffer_2);
        fft_1d_local(true, npts_global[1],
                     npts_global_gspace[0] * fft_sizes_rs[2], true, false,
                     npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
                     grid_buffer_2, grid_buffer_1);
      }

      // Perform second transpose
      collect_z_and_distribute_y_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_y_gs);
      collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);

      // Perform the third FFT
      if (index_to_cart_neg != NULL) {
        fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none)                                         \
    shared(number_of_positive_points, index_to_cart_pos, grid_gs,              \
               grid_buffer_2, scaling_factor)
        for (int index = 0; index < number_of_positive_points; index++) {
          grid_gs[index_to_cart_pos[index][0]] =
              scaling_factor * grid_buffer_2[index_to_cart_pos[index][1]];
        }
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_cart_neg, grid_gs,              \
               grid_buffer_2, scaling_factor)
        for (int index = 0; index < number_of_negative_points; index++) {
          grid_gs[index_to_cart_neg[index][0]] =
              scaling_factor * conj(grid_buffer_2[index_to_cart_neg[index][1]]);
        }
      } else {
        fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_gs);
        zdscal_(&number_of_points_to_scale, &scaling_factor, grid_gs,
                &stride_size);
      }
    }
  } else if (proc_grid[1] > 1) {
    double complex *grid_result = NULL;
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_use_mpi()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // Padd the z-direction as required by FFTW
        transpose_local_double_block(
            grid_rs, (double *)grid_buffer_2, fft_sizes_rs[1], npts_global[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
            2 * npts_global_gspace[0], fft_sizes_rs[2]);
        fft_2d_r2c_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1],
                               (double *)grid_buffer_2, grid_buffer_1);
        fft_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     false, false, npts_global[2], npts_global[2],
                     grid_buffer_1, grid_buffer_2);
        grid_result = grid_buffer_2;
      } else {
        cp_assert(grid_rs != NULL);
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        fft_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                         npts_global[0] / 2 + 1, (double *)grid_buffer_1,
                         grid_buffer_2);

        // Pack buffer
        collect_y_and_distribute_x_blocked_pack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Communicate buffer
        collect_y_and_distribute_x_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Perform the second FFT
        fft_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], true, false, grid_buffer_2,
                     grid_buffer_1);
        grid_result = grid_buffer_1;
      }
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
#pragma omp parallel for default(none)                                         \
    shared(number_of_positive_points, index_to_cart_pos, grid_gs, grid_result, \
               scaling_factor)
      for (int index = 0; index < number_of_positive_points; index++) {
        grid_gs[index_to_cart_pos[index][0]] =
            scaling_factor * grid_result[index_to_cart_pos[index][1]];
      }
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_cart_neg, grid_gs, grid_result, \
               scaling_factor)
      for (int index = 0; index < number_of_negative_points; index++) {
        grid_gs[index_to_cart_neg[index][0]] =
            scaling_factor * conj(grid_result[index_to_cart_neg[index][1]]);
      }
    } else {
#pragma omp parallel for default(none)                                         \
    shared(number_of_points_to_scale, grid_gs, grid_result, scaling_factor)
      for (int index = 0; index < number_of_points_to_scale; index++) {
        grid_gs[index] = scaling_factor * grid_result[index];
      }
    }
  } else {
    double complex *grid_result = NULL;
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_has_guru_interface()) {
        const fft_iodim dims[3] = {
            {.n = npts_global[2], .is = 1, .os = 1},
            {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
            {.n = npts_global[0],
             .is = npts_global[1] * npts_global[2],
             .os = npts_global[1] * npts_global[2]}};
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));
        fft_guru_r2c(3, dims, 0, NULL, omp_get_max_threads(),
                     (double *)grid_buffer_1, grid_buffer_2);
        grid_result = grid_buffer_2;
      } else {
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        fft_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         true, true, fft_sizes_rs[1] * fft_sizes_rs[2],
                         fft_sizes_rs[1] * fft_sizes_rs[2],
                         (double *)grid_buffer_1, grid_buffer_2);

        // Perform the second FFT
        fft_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], false, false, grid_buffer_2,
                     grid_buffer_1);
        grid_result = grid_buffer_1;
      }
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
#pragma omp parallel for default(none)                                         \
    shared(number_of_positive_points, index_to_cart_pos, grid_gs, grid_result, \
               scaling_factor)
      for (int index = 0; index < number_of_positive_points; index++) {
        grid_gs[index_to_cart_pos[index][0]] =
            scaling_factor * grid_result[index_to_cart_pos[index][1]];
      }
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_cart_neg, grid_gs, grid_result, \
               scaling_factor)
      for (int index = 0; index < number_of_negative_points; index++) {
        grid_gs[index_to_cart_neg[index][0]] =
            scaling_factor * conj(grid_result[index_to_cart_neg[index][1]]);
      }
    } else {
#pragma omp parallel for default(none)                                         \
    shared(number_of_points_to_scale, grid_gs, grid_result, scaling_factor)
      for (int index = 0; index < number_of_points_to_scale; index++) {
        grid_gs[index] = scaling_factor * grid_result[index];
      }
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_blocked(const double complex *restrict grid_gs,
                       int *index_to_cart, int number_of_local_gpts,
                       double complex *restrict grid_rs, bool is_complex,
                       const int npts_global[3], int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_gs)[3][2],
                       int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_b");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_b_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int fft_sizes_gs[3] = {proc2local_gs[my_process][0][1],
                         proc2local_gs[my_process][1][1],
                         proc2local_gs[my_process][2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (index_to_cart != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_cart, grid_buffer_1, grid_gs)
      for (int i = 0; i < number_of_local_gpts; i++) {
        grid_buffer_1[index_to_cart[i]] = grid_gs[i];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    // Perform the first FFT in z-direction
    fft_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                 false, true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                 grid_buffer_1, grid_buffer_2);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    collect_y_and_distribute_z_blocked_comm(grid_buffer_2, grid_buffer_1,
                                            redistribution, sub_comm[0]);

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_use_mpi()) {
        collect_y_and_distribute_z_blocked_transpose_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_2, grid_buffer_1);
        if (is_complex) {
          transpose_local_complex_block(grid_buffer_1, grid_rs, fft_sizes_rs[0],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2]);
        } else {
          transpose_local_complex_block(
              grid_buffer_1, grid_buffer_2, fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[2]);

          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_2)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_2[i]);
        }
      } else {
        collect_y_and_distribute_z_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

        // Perform the second FFT and one transposition (z_D,x_D,y)->(y,z_D,x_D)
        fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                     false, true, npts_global[1],
                     fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_2,
                     grid_buffer_1);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)
        fft_1d_local(false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     false, true, npts_global[0],
                     fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_1,
                     is_complex ? grid_rs : grid_buffer_2);

        if (!is_complex) {
          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_2)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_2[i]);
        }
      }
    }
  } else if (proc_grid[0] > 1) {
    if (fft_lib_use_mpi()) {
      if (index_to_cart != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_cart, grid_buffer_2, grid_gs)
        for (int i = 0; i < number_of_local_gpts; i++) {
          grid_buffer_2[index_to_cart[i]] = grid_gs[i];
        }
      } else {
        transpose_local_complex(
            grid_gs, grid_buffer_2, fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0], fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0]);
      }

      // 3D FFT (y_d,z,x) -> (z_d,y,x)
      fft_3d_distributed(
          false, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
      // Transpose back (z_d,y,x) -> (x,y,z_d)

      if (is_complex) {
        transpose_xyz2zyx(grid_buffer_1, grid_rs, fft_sizes_rs[2],
                          fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
                          fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2]);
      } else {
        transpose_xyz2zyx(grid_buffer_1, grid_buffer_2, fft_sizes_rs[2],
                          fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
                          fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2]);
        double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_2)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_rs_double[i] = creal(grid_buffer_2[i]);
      }
    } else {
      if (index_to_cart != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_cart, grid_buffer_1, grid_gs)
        for (int i = 0; i < number_of_local_gpts; i++) {
          grid_buffer_1[index_to_cart[i]] = grid_gs[i];
        }
      } else {
        memcpy(grid_buffer_1, grid_gs,
               product3(fft_sizes_gs) * sizeof(double complex));
      }

      // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
      fft_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   false, true, npts_global[2],
                   fft_sizes_gs[0] * fft_sizes_gs[1], grid_buffer_1,
                   grid_buffer_2);

      // Collect data in y-direction and distribute x-direction
      // (z,x,y_d)->(z_d,x,y)
      collect_y_and_distribute_z_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);
      collect_y_and_distribute_z_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

      // Perform the second FFT and one transposition (z_d,x,y)->(x,y,z_d)

      fft_2d_local(false, (const int[2]){npts_global[0], npts_global[1]},
                   fft_sizes_ms[2], false, true, grid_buffer_2,
                   is_complex ? grid_rs : grid_buffer_1);

      if (!is_complex) {
        double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_rs_double[i] = creal(grid_buffer_1[i]);
      }
    }
  } else if (proc_grid[1] > 1) {
    if (index_to_cart != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_cart, grid_buffer_1, grid_gs)
      for (int i = 0; i < number_of_local_gpts; i++) {
        grid_buffer_1[index_to_cart[i]] = grid_gs[i];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_use_mpi()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_3d_distributed(
            false,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_1, grid_buffer_2);
        if (is_complex) {
          transpose_local_complex_block(grid_buffer_2, grid_rs, fft_sizes_rs[0],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2]);
        } else {
          transpose_local_complex_block(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[2]);

          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_1[i]);
        }
      } else {
        // Perform the first FFT in z-direction
        fft_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], false, true, grid_buffer_1,
                     grid_buffer_2);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                                redistribution, sub_comm[1]);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)

        fft_1d_local(false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     false, true, npts_global[0],
                     fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                     is_complex ? grid_rs : grid_buffer_1);

        if (!is_complex) {
          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_1[i]);
        }
      }
    }
  } else {
    if (index_to_cart != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_cart, grid_buffer_1, grid_gs)
      for (int i = 0; i < number_of_local_gpts; i++) {
        grid_buffer_1[index_to_cart[i]] = grid_gs[i];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    fft_3d_local(false, npts_global, 1, false, false, grid_buffer_1,
                 is_complex ? grid_rs : grid_buffer_2);

    if (!is_complex) {
      double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_2)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_rs_double[i] = creal(grid_buffer_2[i]);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_blocked(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_positive_points, int (*index_to_cart_z0)[2],
    int number_of_z0_points, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_c2r_b");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_c2r_b_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int fft_sizes_gs[3] = {proc2local_gs[my_process][0][1],
                         proc2local_gs[my_process][1][1],
                         proc2local_gs[my_process][2][1]};

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  if (index_to_cart_pos != NULL) {
    memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_1)
    for (int i = 0; i < number_of_positive_points; i++) {
      grid_buffer_1[index_to_cart_pos[i][1]] = grid_gs[index_to_cart_pos[i][0]];
    }
  } else {
    memcpy(grid_buffer_1, grid_gs,
           product3(fft_sizes_gs) * sizeof(double complex));
  }
  apply_z0_mirror(grid_buffer_1, grid_gs, index_to_cart_z0,
                  number_of_z0_points);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_1)
      for (int i = 0; i < number_of_positive_points; i++) {
        grid_buffer_1[index_to_cart_pos[i][1]] =
            grid_gs[index_to_cart_pos[i][0]];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_cart_z0,
                    number_of_z0_points);

    // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
    fft_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                 false, true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                 grid_buffer_1, grid_buffer_2);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    collect_y_and_distribute_z_blocked_comm(grid_buffer_2, grid_buffer_1,
                                            redistribution, sub_comm[0]);

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_use_mpi()) {
        collect_y_and_distribute_z_blocked_transpose_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_c2r_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1], grid_buffer_2,
                               (double *)grid_buffer_1);
        transpose_local_double_block(
            (const double *)grid_buffer_1, grid_rs, npts_global[0],
            fft_sizes_rs[1], fft_sizes_rs[2], 2 * npts_global_gspace[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
      } else {
        collect_y_and_distribute_z_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

        // Perform the second FFT and one transposition (x,z,y)->(y,x,z)
        fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                     false, true, npts_global[1],
                     fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_2,
                     grid_buffer_1);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
        fft_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         false, true, npts_global[0] / 2 + 1,
                         fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_1,
                         grid_rs);
      }
    }
  } else if (proc_grid[0] > 1) {
    if (fft_lib_use_mpi()) {
      // Exchange the first two dimensions (x,y_d,z) -> (y_d,z,x)
      if (index_to_cart_pos != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_2)
        for (int i = 0; i < number_of_positive_points; i++) {
          grid_buffer_2[index_to_cart_pos[i][1]] =
              grid_gs[index_to_cart_pos[i][0]];
        }
      } else {
        transpose_local_complex(
            grid_gs, grid_buffer_2, fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0], fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0]);
      }
      apply_z0_mirror(grid_buffer_2, grid_gs, index_to_cart_z0,
                      number_of_z0_points);

      // Distributed FFT (y_d,z,x) -> (z_d,y,x)
      fft_3d_c2r_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, (double *)grid_buffer_1);
      // Swap indices back (z_d,y,x) -> (x,y,z_d)
      transpose_xyz2zyx_double((const double *)grid_buffer_1, grid_rs,
                               fft_sizes_rs[2], fft_sizes_rs[1], npts_global[0],
                               fft_sizes_rs[1], 2 * npts_global_gspace[0],
                               fft_sizes_rs[1], fft_sizes_rs[2]);
    } else {
      if (index_to_cart_pos != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_1)
        for (int i = 0; i < number_of_positive_points; i++) {
          grid_buffer_1[index_to_cart_pos[i][1]] =
              grid_gs[index_to_cart_pos[i][0]];
        }
      } else {
        memcpy(grid_buffer_1, grid_gs,
               product3(fft_sizes_gs) * sizeof(double complex));
      }
      apply_z0_mirror(grid_buffer_1, grid_gs, index_to_cart_z0,
                      number_of_z0_points);

      // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
      fft_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   false, true, npts_global[2],
                   fft_sizes_gs[0] * fft_sizes_gs[1], grid_buffer_1,
                   grid_buffer_2);

      // Collect data in y-direction and distribute x-direction (z,x,y_d) ->
      // (z_d,x,y)
      collect_y_and_distribute_z_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);
      collect_y_and_distribute_z_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

      if (fft_lib_has_guru_interface()) {
        // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
        const fft_iodim dims[2] = {
            {.n = npts_global[1], .is = 1, .os = fft_sizes_ms[2]},
            {.n = npts_global[0],
             .is = npts_global[1],
             .os = npts_global[1] * fft_sizes_ms[2]}};
        const fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                                       .is = npts_global_gspace[0] *
                                             npts_global_gspace[1],
                                       .os = 1};
        fft_guru_c2r(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                     grid_buffer_2, (double *)grid_buffer_1);
        // Copy back afterwards to prevent OOB accesses
        memcpy(grid_rs, grid_buffer_1, product3(fft_sizes_rs) * sizeof(double));
      } else {
        // Perform the second FFT and one transposition (z_d,x,y)->(y,z_d,x)
        fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                     false, true, npts_global[1],
                     fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_2,
                     grid_buffer_1);
        // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
        fft_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         false, true, npts_global[0] / 2 + 1,
                         fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_1,
                         grid_rs);
      }
    }
  } else if (proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_1)
      for (int i = 0; i < number_of_positive_points; i++) {
        grid_buffer_1[index_to_cart_pos[i][1]] =
            grid_gs[index_to_cart_pos[i][0]];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_cart_z0,
                    number_of_z0_points);

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_use_mpi()) {
        // Perform the first FFT in z-direction (x_d,y,z)->(x_d,y,z)
        fft_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     false, false, npts_global[2], npts_global[2],
                     grid_buffer_1, grid_buffer_2);

        // Perform the first two FFTs in x- and y-direction
        // transpose the first two indices (is cheaper)
        // (x_d,y,z) -> (y_d,x,z)
        fft_2d_c2r_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1], grid_buffer_2,
                               (double *)grid_buffer_1);
        transpose_local_double_block(
            (const double *)grid_buffer_1, grid_rs, npts_global[0],
            fft_sizes_rs[1], fft_sizes_rs[2], 2 * npts_global_gspace[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
      } else {
        // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
        fft_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], false, true, grid_buffer_1,
                     grid_buffer_2);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                                redistribution, sub_comm[1]);
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
        fft_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         false, true, npts_global[0] / 2 + 1,
                         fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                         grid_rs);
      }
    }
  } else {
    if (index_to_cart_pos != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
#pragma omp parallel for default(none) shared(                                 \
        number_of_positive_points, index_to_cart_pos, grid_gs, grid_buffer_1)
      for (int i = 0; i < number_of_positive_points; i++) {
        grid_buffer_1[index_to_cart_pos[i][1]] =
            grid_gs[index_to_cart_pos[i][0]];
      }
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_cart_z0,
                    number_of_z0_points);

    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      const fft_iodim dims[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_guru_c2r(3, dims, 0, NULL, omp_get_max_threads(), grid_buffer_1,
                   (double *)grid_buffer_2);
      // We need to copy afterwards to prevent OOB access within the Guru
      // interface
      memcpy(grid_rs, (double *)grid_buffer_2,
             product3(fft_sizes_rs) * sizeof(double));
    } else {
      // Perform the first two FFTs
      fft_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                   npts_global_gspace[0], false, false, grid_buffer_1,
                   grid_buffer_2);
      // And the R2C FFT separately to get rid of additional transposition steps
      fft_1d_c2r_local(npts_global[0], npts_global[1] * npts_global[2], true,
                       true, npts_global[1] * npts_global[2],
                       npts_global[1] * npts_global[2], grid_buffer_2, grid_rs);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_ray(const double complex *restrict grid_rs, bool is_complex,
                   double complex *restrict grid_gs, int npts_gs_local,
                   const int npts_global[3], int *index_to_ray,
                   int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                   int (*proc2local_x_gs)[2], int *rays_per_process,
                   fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                   const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        if (is_complex) {
          transpose_local_complex_block(grid_rs, grid_buffer_1, fft_sizes_rs[1],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2]);
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
          transpose_local_complex_block(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[1], fft_sizes_rs[0],
              fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
              fft_sizes_rs[0], fft_sizes_rs[2]);
        }
        // (y_d,x,z_d) -> (x_d,y,z_d)
        fft_2d_distributed(true, (const int[2]){npts_global[1], npts_global[0]},
                           fft_sizes_rs[2], sub_comm[1], grid_buffer_1,
                           grid_buffer_2);
      }

      // Perform second redistribution and transpose
      // (x_d,y,z_d) -> (z,xy_d)

      // but we need to redistribute to rays (x_d,y,z_d) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);
    } else {
      if (is_complex) {
        memcpy(grid_buffer_2, grid_rs,
               product3(fft_sizes_rs) * sizeof(double complex));
      } else {
        const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_2, grid_rs_double)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
      }

      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_1d_local(true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                   true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                   npts_global[0], grid_buffer_2, grid_buffer_1);

      // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_x_gs);

      // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                   npts_global[1], grid_buffer_1, grid_buffer_2);

      // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);
    }

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, grid_gs, grid_buffer_2, scaling_factor, index_to_ray)
    for (int index = 0; index < npts_gs_local; index++) {
      grid_gs[index] = scaling_factor * grid_buffer_2[index_to_ray[index]];
    }
  } else if (proc_grid[0] > 1) {
    if (is_complex) {
      memcpy(grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double complex));
    } else {
      const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_1, grid_rs_double)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_buffer_1[i] = CMPLX(grid_rs_double[i], 0.0);
    }

    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_2d_local(true, (const int[2]){npts_global[0], npts_global[1]},
                 fft_sizes_ms[2], true, false, grid_buffer_1, grid_buffer_2);

    // Perform second transpose (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                         redistribution);
    collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                         redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                           redistribution);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none)                                         \
    shared(npts_gs_local, grid_gs, grid_buffer_2, scaling_factor,              \
               index_to_ray, my_process)
    for (int index = 0; index < npts_gs_local; index++) {
      grid_gs[index] = scaling_factor * grid_buffer_2[index_to_ray[index]];
    }
  } else if (proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        if (is_complex) {
          transpose_local_complex_block(grid_rs, grid_buffer_1, fft_sizes_rs[1],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2]);
        } else {
          const double *grid_rs_double = (const double *)grid_rs;
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
          transpose_local_complex_block(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[1], fft_sizes_rs[0],
              fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
              fft_sizes_rs[0], fft_sizes_rs[2]);
        }
        // (y_d,x,z_d) -> (x_d,y,z_d)
        fft_2d_distributed(true, (const int[2]){npts_global[1], npts_global[0]},
                           fft_sizes_rs[2], sub_comm[1], grid_buffer_1,
                           grid_buffer_2);
      }

      // Perform second redistribution and transpose
      // (x_d,y,z_d) -> (z,xy_d)

      // but we need to redistribute to rays (x_d,y,z_d) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);
    } else {
      if (is_complex) {
        memcpy(grid_buffer_2, grid_rs,
               product3(fft_sizes_rs) * sizeof(double complex));
      } else {
        const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_2, grid_rs_double)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
      }

      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_1d_local(true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                   true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                   npts_global[0], grid_buffer_2, grid_buffer_1);

      // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_x_gs);

      // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                   npts_global[1], grid_buffer_1, grid_buffer_2);

      // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);
    }

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, grid_gs, grid_buffer_2, scaling_factor, index_to_ray)
    for (int index = 0; index < npts_gs_local; index++) {
      grid_gs[index] = scaling_factor * grid_buffer_2[index_to_ray[index]];
    }
  } else {
    if (is_complex) {
      memcpy(grid_buffer_2, grid_rs,
             product3(fft_sizes_rs) * sizeof(double complex));
    } else {
      const double *grid_rs_double = (const double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_buffer_2, grid_rs_double)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_buffer_2[i] = CMPLX(grid_rs_double[i], 0.0);
    }

    fft_3d_local(true, npts_global, 1, false, false, grid_buffer_2,
                 grid_buffer_1);
#pragma omp parallel for default(none) shared(                                 \
        npts_gs_local, grid_gs, grid_buffer_1, scaling_factor, index_to_ray)
    for (int index = 0; index < npts_gs_local; index++) {
      grid_gs[index] = scaling_factor * grid_buffer_1[index_to_ray[index]];
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_ray(const double *restrict grid_rs,
                       double complex *restrict grid_gs,
                       int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
                       int number_of_positive_points,
                       int number_of_positive_conj,
                       int number_of_negative_points, const int npts_global[3],
                       const int npts_global_gspace[3],
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r2c_r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_fw_r2c_r_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // Transpose to prepare distributed FFT (x,y_d,z_d) -> (y_d,x,z_d)
        transpose_local_double_block(
            grid_rs, (double *)grid_buffer_1, fft_sizes_rs[1], npts_global[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
            2 * npts_global_gspace[0], fft_sizes_rs[2]);
        // FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_2d_r2c_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1],
                               (double *)grid_buffer_1, grid_buffer_2);
      }

      // Perform second redistribution and transpose
      // (x_d,y,z_d) -> (z,xy_d)

      // but we need to redistribute to rays (x_d,y,z_d) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);
    } else {
      memcpy((double *)grid_buffer_2, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true,
                       false, fft_sizes_rs[1] * fft_sizes_rs[2],
                       npts_global[0] / 2 + 1, (double *)grid_buffer_2,
                       grid_buffer_1);

      // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_x_gs);

      // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                   npts_global[1], grid_buffer_1, grid_buffer_2);

      // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);
    }

    scatter_buffer_to_pos(grid_buffer_2, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs, scaling_factor);
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_ray_neg, grid_gs,               \
               grid_buffer_2, scaling_factor)
    for (int index = 0; index < number_of_negative_points; index++) {
      grid_gs[index_to_ray_neg[index][0]] =
          scaling_factor * conj(grid_buffer_2[index_to_ray_neg[index][1]]);
    }
  } else if (proc_grid[0] > 1) {
    if (fft_lib_has_guru_interface()) {
      memcpy((double *)grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      fft_iodim dims[2] = {
          {.n = npts_global[1], .is = fft_sizes_ms[2], .os = 1},
          {.n = npts_global[0],
           .is = npts_global[1] * fft_sizes_ms[2],
           .os = npts_global[1]}};
      fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                               .is = 1,
                               .os = npts_global_gspace[0] *
                                     npts_global_gspace[1]};
      fft_guru_r2c(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                   (double *)grid_buffer_1, grid_buffer_2);
    } else {
      memcpy((double *)grid_buffer_2, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // The first two FFTs can be performed locally
      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_1d_r2c_local(npts_global[0], npts_global[1] * fft_sizes_ms[2], true,
                       false, npts_global[1] * fft_sizes_ms[2],
                       npts_global[0] / 2 + 1, (double *)grid_buffer_2,
                       grid_buffer_1);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_1d_local(true, npts_global[1],
                   npts_global_gspace[0] * fft_sizes_ms[2], true, false,
                   npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
                   grid_buffer_1, grid_buffer_2);
    }

    // but we need to redistribute to rays (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                         redistribution);
    collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                         redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                           redistribution);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

    scatter_buffer_to_pos(grid_buffer_2, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs, scaling_factor);
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_ray_neg, grid_gs,               \
               grid_buffer_2, scaling_factor)
    for (int index = 0; index < number_of_negative_points; index++) {
      grid_gs[index_to_ray_neg[index][0]] =
          scaling_factor * conj(grid_buffer_2[index_to_ray_neg[index][1]]);
    }
  } else if (proc_grid[1] > 1) {
    if (fft_lib_use_mpi()) {
      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // Transpose to prepare distributed FFT (x,y_d,z_d) -> (y_d,x,z_d)
        transpose_local_double_block(
            grid_rs, (double *)grid_buffer_1, fft_sizes_rs[1], npts_global[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
            2 * npts_global_gspace[0], fft_sizes_rs[2]);
        // FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_2d_r2c_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1],
                               (double *)grid_buffer_1, grid_buffer_2);
      }

      // Perform second redistribution and transpose
      // (x_d,y,z_d) -> (z,xy_d)

      // but we need to redistribute to rays (x_d,y,z_d) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);
    } else {
      memcpy((double *)grid_buffer_2, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
      fft_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true,
                       false, fft_sizes_rs[1] * fft_sizes_rs[2],
                       npts_global[0] / 2 + 1, (double *)grid_buffer_2,
                       grid_buffer_1);

      // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_x_gs);

      // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
      collect_y_and_distribute_x_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
      fft_1d_local(true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   true, false, fft_sizes_ms[0] * fft_sizes_ms[2],
                   npts_global[1], grid_buffer_1, grid_buffer_2);

      // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_z_and_distribute_xy_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_z_and_distribute_xy_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_1d_local(true, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);
    }

    scatter_buffer_to_pos(grid_buffer_2, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs, scaling_factor);
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_ray_neg, grid_gs,               \
               grid_buffer_2, scaling_factor)
    for (int index = 0; index < number_of_negative_points; index++) {
      grid_gs[index_to_ray_neg[index][0]] =
          scaling_factor * conj(grid_buffer_2[index_to_ray_neg[index][1]]);
    }
  } else {
    if (fft_lib_has_guru_interface()) {
      memcpy((double *)grid_buffer_2, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      const fft_iodim dims[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_guru_r2c(3, dims, 0, NULL, omp_get_max_threads(),
                   (double *)grid_buffer_2, grid_buffer_1);
    } else {
      memcpy((double *)grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_1d_r2c_local(npts_global[0], npts_global[1] * npts_global[2], true,
                       true, npts_global[1] * npts_global[2],
                       npts_global[1] * npts_global[2], (double *)grid_buffer_1,
                       grid_buffer_2);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                   npts_global_gspace[0], false, false, grid_buffer_2,
                   grid_buffer_1);
    }

// Copy to the ray format
    scatter_buffer_to_pos(grid_buffer_1, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs, scaling_factor);
#pragma omp parallel for default(none)                                         \
    shared(number_of_negative_points, index_to_ray_neg, grid_gs,               \
               grid_buffer_1, scaling_factor)
    for (int index = 0; index < number_of_negative_points; index++) {
      grid_gs[index_to_ray_neg[index][0]] =
          scaling_factor * conj(grid_buffer_1[index_to_ray_neg[index][1]]);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_ray(const double complex *restrict grid_gs, int *index_to_ray,
                   int number_of_local_gpts, double complex *restrict grid_rs,
                   bool is_complex, const int npts_global[3],
                   int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                   int (*proc2local_x_gs)[2], int *rays_per_process,
                   fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                   const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_r_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_ray, grid_buffer_1, grid_gs)
    for (int i = 0; i < number_of_local_gpts; i++) {
      grid_buffer_1[index_to_ray[i]] = grid_gs[i];
    }
    if (fft_lib_use_mpi()) {
      // Perform the first FFT in z-direction
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second redistribution and transpose
      // (z,xy_d) -> (x_d,y,z_d)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);

      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);

        if (is_complex) {
          transpose_local_complex_block(grid_buffer_2, grid_rs, fft_sizes_rs[0],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2]);
        } else {
          transpose_local_complex_block(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[2]);

          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_1[i]);
        }
      }
    } else {
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform transpose (z,xy_d) -> (z_d,x_d,y)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
      fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   false, true, npts_global[1],
                   fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

      // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
      fft_1d_local(false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                   false, true, npts_global[0],
                   fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                   is_complex ? grid_rs : grid_buffer_1);

      if (!is_complex) {
        double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_rs_double[i] = creal(grid_buffer_1[i]);
      }
    }
  } else if (proc_grid[0] > 1) {
    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_ray, grid_buffer_1, grid_gs)
    for (int i = 0; i < number_of_local_gpts; i++) {
      grid_buffer_1[index_to_ray[i]] = grid_gs[i];
    }
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                         redistribution);
    collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                         redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                           redistribution);

    // Perform the second FFT
    fft_2d_local(false, (const int[2]){npts_global[0], npts_global[1]},
                 fft_sizes_rs[2], false, true, grid_buffer_1,
                 is_complex ? grid_rs : grid_buffer_2);
    if (!is_complex) {
      double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_2)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_rs_double[i] = creal(grid_buffer_2[i]);
    }
  } else if (proc_grid[1] > 1) {
    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_ray, grid_buffer_1, grid_gs)
    for (int i = 0; i < number_of_local_gpts; i++) {
      grid_buffer_1[index_to_ray[i]] = grid_gs[i];
    }
    if (fft_lib_use_mpi()) {
      // Perform the first FFT in z-direction
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second redistribution and transpose
      // (z,xy_d) -> (x_d,y,z_d)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);

      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_distributed(
            false, (const int[2]){npts_global[1], npts_global[0]},
            fft_sizes_rs[2], sub_comm[1], grid_buffer_1, grid_buffer_2);

        if (is_complex) {
          transpose_local_complex_block(grid_buffer_2, grid_rs, fft_sizes_rs[0],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2]);
        } else {
          transpose_local_complex_block(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[2]);

          double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
          for (int i = 0; i < product3(fft_sizes_rs); i++)
            grid_rs_double[i] = creal(grid_buffer_1[i]);
        }
      }
    } else {
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform transpose (z,xy_d) -> (z_d,x_d,y)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
      fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   false, true, npts_global[1],
                   fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

      // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
      fft_1d_local(false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                   false, true, npts_global[0],
                   fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                   is_complex ? grid_rs : grid_buffer_1);
      if (!is_complex) {
        double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
        for (int i = 0; i < product3(fft_sizes_rs); i++)
          grid_rs_double[i] = creal(grid_buffer_1[i]);
      }
    }
  } else {
    // Ray distribution
    memset(grid_buffer_2, 0, product3(npts_global) * sizeof(double complex));
#pragma omp parallel for default(none)                                         \
    shared(number_of_local_gpts, index_to_ray, grid_buffer_2, grid_gs)
    for (int i = 0; i < number_of_local_gpts; i++) {
      grid_buffer_2[index_to_ray[i]] = grid_gs[i];
    }

    if (is_complex) {
      fft_3d_local(false, npts_global, 1, false, false, grid_buffer_2, grid_rs);
    } else {
      fft_3d_local(false, npts_global, 1, false, false, grid_buffer_2,
                   grid_buffer_1);

      double *grid_rs_double = (double *)grid_rs;
#pragma omp parallel for default(none)                                         \
    shared(fft_sizes_rs, grid_rs_double, grid_buffer_1)
      for (int i = 0; i < product3(fft_sizes_rs); i++)
        grid_rs_double[i] = creal(grid_buffer_1[i]);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_ray(const double complex *restrict grid_gs,
                       int (*index_to_ray_pos)[2],
                       int number_of_positive_points,
                       int number_of_positive_conj,
                       int (*index_to_ray_z0)[2], int number_of_ray_z0_points,
                       double *restrict grid_rs,
                       const int npts_global[3],
                       const int npts_global_gspace[3],
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  char routine_name[FFT_MAX_STRING_LENGTH + 1];
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_c2r_r");
  const int handle = fft_start_timer(routine_name);
  memset(routine_name, '\0', FFT_MAX_STRING_LENGTH + 1);
  snprintf(routine_name, FFT_MAX_STRING_LENGTH, "3d_bw_c2r_r_%i_%i_%i_%i",
           npts_global[0], npts_global[1], npts_global[2],
           cp_mpi_comm_size(comm));
  const int handle2 = fft_start_timer(routine_name);

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_1 = get_buffer_1();
  double complex *grid_buffer_2 = get_buffer_2();

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
    scatter_pos_to_buffer(grid_buffer_1, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs);
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_ray_z0,
                    number_of_ray_z0_points);
    if (fft_lib_use_mpi()) {
      // Perform the first FFT in x-direction
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second redistribution and transpose
      // (z,xy_d) -> (x_d,y,z_d)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);

      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_c2r_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1], grid_buffer_1,
                               (double *)grid_buffer_2);
        transpose_local_double_block(
            (const double *)grid_buffer_2, grid_rs, npts_global[0],
            fft_sizes_rs[1], fft_sizes_rs[2], 2 * npts_global_gspace[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
      }
    } else {
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform transpose (z,xy_d) -> (z_d,x_d,y)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
      fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   false, true, npts_global[1],
                   fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);
      // Unpack the buffer
      collect_x_and_distribute_y_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

      // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
      fft_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false,
                       true, npts_global[0] / 2 + 1,
                       fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                       grid_rs);
    }
  } else if (proc_grid[0] > 1) {

    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
    scatter_pos_to_buffer(grid_buffer_1, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs);
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_ray_z0,
                    number_of_ray_z0_points);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                 npts_global[2], npts_global[2], grid_buffer_1, grid_buffer_2);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                         redistribution);
    collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                         redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                           redistribution);

    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      fft_iodim dims[2] = {
          {.n = npts_global[1], .is = 1, .os = fft_sizes_ms[2]},
          {.n = npts_global[0],
           .is = npts_global[1],
           .os = npts_global[1] * fft_sizes_ms[2]}};
      fft_iodim howmany_dim = {.n = fft_sizes_ms[2],
                               .is = npts_global_gspace[0] *
                                     npts_global_gspace[1],
                               .os = 1};
      // two subsequent FFTs (z_d,x,y) -> (x,y,z_d)
      fft_guru_c2r(2, dims, 1, &howmany_dim, omp_get_max_threads(),
                   grid_buffer_1, (double *)grid_buffer_2);
      // We need to copy here to prevent OOB accesses in the Guru interface
      memcpy(grid_rs, (double *)grid_buffer_2,
             product3(fft_sizes_rs) * sizeof(double));
    } else {
      // second FFT (z_d,x,y) -> (y,z_d,x)
      fft_1d_local(false, npts_global[1],
                   npts_global_gspace[0] * fft_sizes_ms[2], false, true,
                   npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2],
                   grid_buffer_1, grid_buffer_2);
      // third FFT (y,z_d,x) -> (x,y,z_d)
      fft_1d_c2r_local(npts_global[0], npts_global[1] * fft_sizes_ms[2], false,
                       true, npts_global[0] / 2 + 1,
                       npts_global[1] * fft_sizes_ms[2], grid_buffer_2,
                       grid_rs);
    }
  } else if (proc_grid[1] > 1) {
    memset(grid_buffer_1, 0,
           number_of_local_xy_rays * npts_global[2] * sizeof(double complex));
    scatter_pos_to_buffer(grid_buffer_1, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs);
    apply_z0_mirror(grid_buffer_1, grid_gs, index_to_ray_z0,
                    number_of_ray_z0_points);
    if (fft_lib_use_mpi()) {
      // Perform the first FFT in x-direction
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second redistribution and transpose
      // (z,xy_d) -> (x_d,y,z_d)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack_transposed(
          grid_buffer_2, grid_buffer_1, redistribution);

      if (fft_sizes_rs[2] > 0) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_2d_c2r_distributed((const int[2]){npts_global[1], npts_global[0]},
                               fft_sizes_rs[2], sub_comm[1], grid_buffer_1,
                               (double *)grid_buffer_2);
        transpose_local_double_block(
            (const double *)grid_buffer_2, grid_rs, npts_global[0],
            fft_sizes_rs[1], fft_sizes_rs[2], 2 * npts_global_gspace[0],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
      }
    } else {
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_1d_local(false, npts_global[2], number_of_local_xy_rays, false, false,
                   npts_global[2], npts_global[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform transpose (z,xy_d) -> (z_d,x_d,y)
      collect_xy_and_distribute_z_ray_pack(grid_buffer_2, grid_buffer_1,
                                           redistribution);
      collect_xy_and_distribute_z_ray_comm(grid_buffer_1, grid_buffer_2,
                                           redistribution, comm);
      collect_xy_and_distribute_z_ray_unpack(grid_buffer_2, grid_buffer_1,
                                             redistribution);

      // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
      fft_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   false, true, npts_global[1],
                   fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_1,
                   grid_buffer_2);

      // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
      collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[1]);
      // Unpack the buffer
      collect_x_and_distribute_y_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

      // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
      fft_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false,
                       true, npts_global[0] / 2 + 1,
                       fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                       grid_rs);
    }
  } else {
    memset(grid_buffer_2, 0,
           product3(npts_global_gspace) * sizeof(double complex));
    scatter_pos_to_buffer(grid_buffer_2, index_to_ray_pos,
                          number_of_positive_points, number_of_positive_conj,
                          grid_gs);
    apply_z0_mirror(grid_buffer_2, grid_gs, index_to_ray_z0,
                    number_of_ray_z0_points);
    if (fft_lib_has_guru_interface()) {
      // Use the guru interface to merge both 1D FFTs into a single 2D FFT)
      fft_iodim dims[3] = {
          {.n = npts_global[2], .is = 1, .os = 1},
          {.n = npts_global[1], .is = npts_global[2], .os = npts_global[2]},
          {.n = npts_global[0],
           .is = npts_global[1] * npts_global[2],
           .os = npts_global[1] * npts_global[2]}};
      fft_guru_c2r(3, dims, 0, NULL, omp_get_max_threads(), grid_buffer_2,
                   grid_rs);
    } else {
      // second FFT (z_d,x,y) -> (y,z_d,x)
      fft_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                   npts_global_gspace[0], false, false, grid_buffer_2,
                   grid_buffer_1);
      // third FFT (y,z_d,x) -> (x,y,z_d)
      fft_1d_c2r_local(npts_global[0], npts_global[1] * npts_global[2], true,
                       true, npts_global[1] * npts_global[2],
                       npts_global[1] * npts_global[2], grid_buffer_1, grid_rs);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

// EOF
