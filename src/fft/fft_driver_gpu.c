/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_driver_gpu.h"
#include "../offload/offload_runtime.h"
#include "fft_driver.h"
#include "fft_gpu_mpi.h"
#include "fft_lib.h"
#include "fft_redistribution.h"
#include "fft_timer.h"
#include "fft_utils.h"
#include "gpu/fft_gpu.h"
#include "gpu/fft_gpu_kernels.h"

#include "../base/cp_assert.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
#define FFT_STREAM ((offloadStream_t)fft_stream)

/*******************************************************************************
 * \brief Reorder gather index.
 ******************************************************************************/
static inline void reorder_gather_index(const double complex *src,
                                        double complex *dst, const int *idx,
                                        const size_t n, const double scale,
                                        const bool conj, void *fft_stream) {
  int *map = fft_gpu_get_device_map(idx, n, FFT_STREAM);
  fft_gpu_launch_gather_index((const double *)src, (double *)dst, map, n, scale,
                              conj, FFT_STREAM);
}

/*******************************************************************************
 * \brief Reorder scatter pairs.
 ******************************************************************************/
static inline void reorder_scatter_pairs(const double complex *src,
                                         double complex *dst,
                                         const int (*idx)[2], const size_t n,
                                         const double scale, const bool conj,
                                         void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, FFT_STREAM);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n,
                               scale, conj, false, FFT_STREAM);
}

/*******************************************************************************
 * \brief Reorder scatter index.
 ******************************************************************************/
static inline void reorder_scatter_index(const double complex *src,
                                         double complex *dst, const int *idx,
                                         const size_t n, const double scale,
                                         const bool conj, void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map(idx, n, FFT_STREAM);
  fft_gpu_launch_scatter_index((const double *)src, (double *)dst, map, n,
                               scale, conj, FFT_STREAM);
}

/*******************************************************************************
 * \brief Reorder scatter pairs reverse.
 ******************************************************************************/
static inline void reorder_scatter_pairs_reverse(
    const double complex *src, double complex *dst, const int (*idx)[2],
    const size_t n, const double scale, const bool conj, void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, FFT_STREAM);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n,
                               scale, conj, true, FFT_STREAM);
}

/*******************************************************************************
 * \brief Return the other of two ping-pong device buffers.
 ******************************************************************************/
static inline double complex *
pingpong_other_buffer(const double complex *buffer, double complex *d1,
                      double complex *d2) {
  return (buffer == d1) ? d2 : d1;
}

/*******************************************************************************
 * \brief Transpose a 2D block, using the blocked kernel unless the block
 *        extent along the third axis is 1.
 ******************************************************************************/
static inline void
transpose_2d_or_block(const double *src, double *dst,
                      const int number_of_columns, const int number_of_rows,
                      const int block_size, const long long total_columns_src,
                      const long long total_columns_dst,
                      const int element_doubles, void *fft_stream) {
  if (block_size == 1) {
    fft_gpu_launch_transpose_2d(src, dst, number_of_columns, number_of_rows,
                                total_columns_src, total_columns_dst,
                                element_doubles, FFT_STREAM);
  } else {
    const long long total_block = (long long)block_size * element_doubles;
    fft_gpu_launch_transpose_2d_block(
        src, dst, number_of_columns, number_of_rows, block_size,
        total_columns_src, total_block, total_columns_dst, total_block,
        element_doubles, FFT_STREAM);
  }
}

/*******************************************************************************
 * \brief Ensure the driver buffers and return their device pointers.
 ******************************************************************************/
static inline void ensure_driver_buffers(const size_t size, double complex **d1,
                                         double complex **d2) {
  fft_gpu_ensure_buffer_size(size);
  *d1 = fft_gpu_get_buffer_1();
  *d2 = fft_gpu_get_buffer_2();
}

// Fused scatter of up to three index-pair sections in one kernel launch.
/*******************************************************************************
 * \brief Reorder scatter pairs multi.
 ******************************************************************************/
static inline void reorder_scatter_pairs_multi(
    const double complex *src, double complex *dst, const int (*idx0)[2],
    const size_t n0, const bool conj0, const int (*idx1)[2], const size_t n1,
    const bool conj1, const int (*idx2)[2], const size_t n2, const bool conj2,
    const double scale, const bool reverse, void *fft_stream) {
  (void)fft_stream;
  int *map0 = fft_gpu_get_device_map((const int *)idx0, 2 * n0, FFT_STREAM);
  int *map1 = fft_gpu_get_device_map((const int *)idx1, 2 * n1, FFT_STREAM);
  int *map2 = fft_gpu_get_device_map((const int *)idx2, 2 * n2, FFT_STREAM);
  fft_gpu_launch_scatter_pairs_multi((const double *)src, (double *)dst, map0,
                                     n0, conj0, map1, n1, conj1, map2, n2,
                                     conj2, scale, reverse, FFT_STREAM);
}

// Largest source index (plus one) referenced by a scatter-pairs map.  The
// host g-space buffer may be smaller than the padded FFT buffer (in
// particular for half-space grids), so H2D transfers must be bounded by this
// extent to avoid reading past the end of grid_gs.
/*******************************************************************************
 * \brief Gpu index pairs source extent.
 * \return Return value.
 ******************************************************************************/
static inline size_t gpu_index_pairs_source_extent(const int (*idx)[2],
                                                   const size_t n) {
  size_t extent = 0;
  for (size_t i = 0; i < n; i++) {
    if (idx[i][0] < 0)
      continue;
    const size_t end = (size_t)idx[i][0] + 1;
    if (end > extent)
      extent = end;
  }
  return extent;
}

/* Device scatter helper. Grid operands are GPU pointers and all work is
 * enqueued on the caller-supplied stream. Index maps stay host-side and are
 * resolved through the internal device-map cache. */

/*******************************************************************************
 * \brief Gpu scatter index device.
 ******************************************************************************/
static inline void gpu_scatter_index_device(const double complex *src,
                                            const int *idx, double complex *dst,
                                            const size_t n, void *stream) {
  if (n == 0)
    return;
  int *map = fft_gpu_get_device_map(idx, n, stream);
  fft_gpu_launch_scatter_index((const double *)src, (double *)dst, map, n, 1.0,
                               false, (offloadStream_t)stream);
}

/*******************************************************************************
 * \brief Registers all FFTs using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_blocked(const int npts_global[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int (*proc2local_gs)[3][2], cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int fft_timer_handle = fft_timer_start("reg_3d_gpu_b");

  (void)sub_comm;

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();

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

      fft_gpu_register_1d_local(
          true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0], grid_buffer_dev_1,
          grid_buffer_dev_2);
      fft_gpu_register_1d_local(
          false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_1,
          grid_buffer_dev_2);

      // Perform the second FFT
      fft_gpu_register_1d_local(
          true, npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
          (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1], grid_buffer_dev_2,
          grid_buffer_dev_1);
      fft_gpu_register_1d_local(
          false, npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
          npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_dev_2,
          grid_buffer_dev_1);
    }

    fft_gpu_register_1d_local(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    fft_gpu_register_2d_local(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        true, false, grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_2d_local(
        false, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        false, true, grid_buffer_dev_2, grid_buffer_dev_1);

    fft_gpu_register_1d_local(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      fft_gpu_register_1d_local(
          true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0], grid_buffer_dev_1,
          grid_buffer_dev_2);
      fft_gpu_register_1d_local(
          false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_2,
          grid_buffer_dev_1);

      // Perform the second FFT
      fft_gpu_register_2d_local(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_ms[0],
          true, false, grid_buffer_dev_2, grid_buffer_dev_1);
      fft_gpu_register_2d_local(
          false, (const int[2]){npts_global[1], npts_global[2]},
          fft_sizes_gs[0], false, true, grid_buffer_dev_1, grid_buffer_dev_2);
    }
  } else {
    fft_gpu_register_3d_local(true, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_3d_local(false, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2);
  }
  fft_stop_timer(fft_timer_handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Registers the blocked R2C FFT plan.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_r2c_blocked(const int npts_global[3],
                                     const int npts_global_gspace[3],
                                     int (*proc2local_rs)[3][2],
                                     int (*proc2local_ms)[3][2],
                                     int (*proc2local_gs)[3][2],
                                     cp_mpi_comm_t comm,
                                     const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int fft_timer_handle = fft_timer_start("reg_3d_gpu_r2c_b");

  (void)sub_comm;

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();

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

      fft_gpu_register_1d_r2c_local(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2);
      fft_gpu_register_1d_c2r_local(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_1, (double *)grid_buffer_dev_2);

      // Perform the second FFT
      fft_gpu_register_1d_local(
          true, npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
          (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1], grid_buffer_dev_2,
          grid_buffer_dev_1);
      fft_gpu_register_1d_local(
          false, npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
          npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_dev_2,
          grid_buffer_dev_1);
    }
    fft_gpu_register_1d_local(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    // Perform the first FFT
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_rs[2], true, false,
        (size_t)npts_global[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
    fft_gpu_register_1d_local(
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_rs[2], true,
        false, (size_t)npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
        grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    fft_gpu_register_1d_local(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {

      // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
      fft_gpu_register_2d_local(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_gs[0],
          true, false, grid_buffer_dev_2, grid_buffer_dev_1);
      fft_gpu_register_2d_local(
          false, (const int[2]){npts_global[1], npts_global[2]},
          fft_sizes_gs[0], false, true, grid_buffer_dev_1, grid_buffer_dev_2);

      // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
      fft_gpu_register_1d_r2c_local(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2);
      fft_gpu_register_1d_c2r_local(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    }
  } else {

    // first FFT (x,y,z) -> (x,y,z)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
        (size_t)npts_global[1] * npts_global[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
        (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    // second FFT (x,y,z) -> (x,y,z)
    fft_gpu_register_2d_local(true,
                              (const int[2]){npts_global[1], npts_global[2]},
                              npts_global_gspace[0], false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_2d_local(false,
                              (const int[2]){npts_global[1], npts_global[2]},
                              npts_global_gspace[0], false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2);
  }
  fft_stop_timer(fft_timer_handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_ray(const int npts_global[3],
                             int (*proc2local_rs)[3][2],
                             int (*proc2local_ms)[3][2], int *rays_per_process,
                             cp_mpi_comm_t comm,
                             const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int fft_timer_handle = fft_timer_start("reg_3d_gpu_r");

  (void)sub_comm;

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();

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

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_register_1d_local(true, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[0] > 1) {
    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_gpu_register_2d_local(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        true, false, grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_2d_local(
        false, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        false, true, grid_buffer_dev_2, grid_buffer_dev_1);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[1] > 1) {

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_register_1d_local(true, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else {
    fft_gpu_register_3d_local(true, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_3d_local(false, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1);
  }
  fft_stop_timer(fft_timer_handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_r2c_ray(const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int *rays_per_process, cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int fft_timer_handle = fft_timer_start("reg_3d_gpu_r2c_r");

  (void)sub_comm;

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();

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

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

  } else if (proc_grid[0] > 1) {

    // The first two FFTs can be performed locally
    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], true, false,
        (size_t)npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], false, true,
        npts_global[0] / 2 + 1, (size_t)npts_global[1] * fft_sizes_ms[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_register_1d_local(
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], true,
        false, (size_t)npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
        grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(
        false, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], false,
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2],
        grid_buffer_dev_1, grid_buffer_dev_2);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[1] > 1) {

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_register_1d_local(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);

  } else {

    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
        (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
        (double *)grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
        (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
        grid_buffer_dev_1, (double *)grid_buffer_dev_2);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_register_2d_local(true,
                              (const int[2]){npts_global[1], npts_global[2]},
                              npts_global_gspace[0], false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_2d_local(false,
                              (const int[2]){npts_global[1], npts_global[2]},
                              npts_global_gspace[0], false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1);
  }
  fft_stop_timer(fft_timer_handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
/* Device-resident distributed GPU FFT variants used by the blocked R2C/C2R
 * branches. */
static void ray_fw_r2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream);
static void ray_bw_c2r_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream);

/* Device-to-device versions used by the blocked pencil branches. */
static double complex *
ray_fw_c2c_2d_device_d2d(const double complex *grid_rs, bool is_complex,
                         const int fft_sizes_rs[3], const int npts_global[3],
                         int number_of_ffts, const cp_mpi_comm_t sub_comm,
                         void *fft_stream) {
  const size_t rs_vol = product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  double complex *d1, *d2;
  ensure_driver_buffers(max_size_t(rs_vol, req), &d1, &d2);
  double complex *din, *dout;
  if (is_complex) {
    transpose_2d_or_block((const double *)grid_rs, (double *)d2,
                          fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[2],
                          fft_sizes_rs[1], fft_sizes_rs[0], 2, fft_stream);
    din = d2;
    dout = d1;
  } else {
    fft_gpu_launch_real_to_complex((const double *)grid_rs, (double *)d2,
                                   rs_vol, FFT_STREAM);
    transpose_2d_or_block((const double *)d2, (double *)d1, fft_sizes_rs[1],
                          fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
                          fft_sizes_rs[0], 2, fft_stream);
    din = d1;
    dout = d2;
  }
  fft_gpu_mpi_2d_distributed_device(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, din, dout, fft_stream);
  return dout;
}

static void
ray_bw_c2c_2d_device_d2d(const double complex *dev_in, bool is_complex,
                         const int fft_sizes_rs[3], const int npts_global[3],
                         int number_of_ffts, const cp_mpi_comm_t sub_comm,
                         double complex *grid_rs, void *fft_stream) {
  const int fft_timer_handle = fft_timer_start("r_bw_c2c_2d_dev_d2d");

  const size_t rs_vol = product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  double complex *d1, *d2;
  ensure_driver_buffers(max_size_t(rs_vol, req), &d1, &d2);
  double complex *dout = pingpong_other_buffer(dev_in, d1, d2);
  fft_gpu_mpi_2d_distributed_device(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_in, dout, fft_stream);
  double complex *dtmp = pingpong_other_buffer(dout, d1, d2);
  if (is_complex) {
    transpose_2d_or_block((const double *)dout, (double *)grid_rs,
                          fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2],
                          fft_sizes_rs[0], fft_sizes_rs[1], 2, fft_stream);
  } else {
    transpose_2d_or_block((const double *)dout, (double *)dtmp, fft_sizes_rs[0],
                          fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0],
                          fft_sizes_rs[1], 2, fft_stream);
    fft_gpu_launch_complex_to_real((const double *)dtmp, (double *)grid_rs,
                                   rs_vol, FFT_STREAM);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Forward blocked 3D GPU FFT on device buffers.
 ******************************************************************************/
void fft_3d_gpu_fw_blocked_device(
    const double complex *grid_rs, bool is_complex, double complex *grid_gs,
    int *index_to_cart, const int npts_gs_local, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  {
    int periods[2];
    int my_coord[2];
    cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  }
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, false) &&
      (proc_grid[0] > 1 || proc_grid[1] > 1)) {
    const int handle = fft_timer_start("3d_fw_b");
    const int handle2 =
        fft_timer_start("3d_fw_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                        npts_global[2], cp_mpi_comm_size(comm));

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

    // The total number of points may be larger than the largest representable
    // number of type int (large semiempirical systems) So, we need to convert
    // the lengths to long int first
    const long int number_of_points = ((long int)npts_global[0]) *
                                      ((long int)npts_global[1]) *
                                      ((long int)npts_global[2]);
    const double scaling_factor = 1.0 / ((double)number_of_points);
    const size_t number_of_points_to_scale =
        index_to_cart != NULL ? (size_t)npts_gs_local
                               : product3(fft_sizes_gs);

    // We use different data distribution schemes depending on the availability
    // of a distributed FFT library because FFTW requires the data to the
    // different FFTs to be consecutively stored in memory. This is not possible
    // without a distributed FFT library because this would require the
    // implementation of the Guru interface which is not available with all
    // implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      size_t gs_vol = product3(fft_sizes_gs);
      if (npts_gs_local > gs_vol)
        gs_vol = npts_gs_local;
      double complex *d1, *d2;
      ensure_driver_buffers(max_size_t(rs_vol, gs_vol), &d1, &d2);

      double complex *dout = d1;
      if (fft_sizes_rs[2] > 0) {
        dout = ray_fw_c2c_2d_device_d2d(grid_rs, is_complex, fft_sizes_rs,
                                        npts_global, fft_sizes_rs[2],
                                        sub_comm[1], fft_stream);
      }
      double complex *dpk = pingpong_other_buffer(dout, d1, d2);
      collect_z_and_distribute_y_blocked_transpose_pack_device(
          dout, dpk, redistribution, proc2local_y_gs, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);

      double complex *dc = pingpong_other_buffer(dpk, d1, d2);
      collect_z_and_distribute_y_blocked_comm_device(dpk, dc, redistribution,
                                                     sub_comm[0], stream);

      double complex *dfft = pingpong_other_buffer(dc, d1, d2);

      if (index_to_cart != NULL) {
        fft_gpu_1d_local_device(true, npts_global[2],
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                                npts_global[2], dc, dfft, stream);
        double complex *dg = pingpong_other_buffer(dfft, d1, d2);
        reorder_gather_index(dfft, grid_gs, index_to_cart, npts_gs_local,
                             scaling_factor, false, fft_stream);
      } else {
        fft_gpu_1d_local_device(true, npts_global[2],
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                                npts_global[2], dc, grid_gs, stream);
        fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                             number_of_points_to_scale, FFT_STREAM);
      }
    } else if (proc_grid[0] > 1) {
      cp_assert(fft_sizes_rs[1] == npts_global[1]);
#if __FFT_GPU_MPI_BACKEND
      {
        void *fft_stream = stream;
        const size_t rs_vol = product3(fft_sizes_rs);
        size_t gs_vol = product3(fft_sizes_gs);
        if (npts_gs_local > gs_vol)
          gs_vol = npts_gs_local;
        double complex *d1, *d2;
        ensure_driver_buffers(max_size_t(rs_vol, gs_vol), &d1, &d2);
        double complex *din, *dt, *dout, *dfin;
        if (is_complex) {
          din = (double complex *)grid_rs;
          dt = d2;
        } else {
          fft_gpu_launch_real_to_complex((const double *)grid_rs, (double *)d2,
                                         rs_vol, FFT_STREAM);
          din = d2;
          dt = d1;
        }
        fft_gpu_launch_transpose_xyz2zyx(
            (double *)din, (double *)dt, fft_sizes_rs[0], fft_sizes_rs[1],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[1],
            fft_sizes_rs[0], 2, FFT_STREAM);
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        dout = pingpong_other_buffer(dt, d1, d2);
        fft_gpu_mpi_3d_distributed_device(
            true,
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], dt, dout, stream);
        dfin = pingpong_other_buffer(dout, d1, d2);
        if (index_to_cart != NULL) {
          reorder_gather_index(dout, grid_gs, index_to_cart, npts_gs_local,
                               scaling_factor, false, fft_stream);
        } else {
          fft_gpu_launch_transpose_2d_scale(
              (const double *)dout, (double *)grid_gs, fft_sizes_gs[0],
              (size_t)fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              (size_t)fft_sizes_gs[1] * fft_sizes_gs[2], 2, scaling_factor, FFT_STREAM);
        }
        fft_stop_timer(handle2);
        fft_stop_timer(handle);
        fft_gpu_driver_unlock();
        return;
      }
#endif
    } else if (proc_grid[1] > 1) {
      if (fft_sizes_rs[2] > 0) {
        // Perform the first FFT
#if __FFT_GPU_MPI_BACKEND
        {
          void *fft_stream = stream;
          const size_t rs_vol = product3(fft_sizes_rs);
          size_t gs_vol = product3(fft_sizes_gs);
          if (npts_gs_local > gs_vol)
            gs_vol = npts_gs_local;
          int l0, l0s, l1, l1s;
          const size_t req = (size_t)fft_gpu_mpi_3d_distributed_sizes(
              (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
              sub_comm[1], &l0, &l0s, &l1, &l1s);
          double complex *d1, *d2;
          ensure_driver_buffers(max_size_t(max_size_t(rs_vol, gs_vol), req), &d1,
                            &d2);
          double complex *din, *dout, *dfin;
          if (is_complex) {
            transpose_2d_or_block((const double *)grid_rs, (double *)d2,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[2], fft_sizes_rs[1],
                                  fft_sizes_rs[0], 2, fft_stream);
            din = d2;
          } else {
            fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                           (double *)d2, rs_vol, FFT_STREAM);
            transpose_2d_or_block((const double *)d2, (double *)d1,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[2], fft_sizes_rs[1],
                                  fft_sizes_rs[0], 2, fft_stream);
            din = d1;
          }
          offloadStreamSynchronize((offloadStream_t)fft_stream);
          dout = pingpong_other_buffer(din, d1, d2);
          dfin = pingpong_other_buffer(dout, d1, d2);
          if (index_to_cart != NULL) {
            fft_gpu_mpi_3d_distributed_device(
                true,
                (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
                sub_comm[1], din, dout, stream);
            reorder_gather_index(dout, grid_gs, index_to_cart, npts_gs_local,
                                 scaling_factor, false, fft_stream);
          } else {
            fft_gpu_mpi_3d_distributed_device(
                true,
                (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
                sub_comm[1], din, grid_gs, stream);
            fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                                 number_of_points_to_scale, FFT_STREAM);
          }
          fft_stop_timer(handle2);
          fft_stop_timer(handle);
          fft_gpu_driver_unlock();
          return;
        }
#endif
      }
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_fw_b");
  const int handle2 =
      fft_timer_start("3d_fw_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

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

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);
  const size_t number_of_points_to_scale =
      index_to_cart != NULL ? (size_t)npts_gs_local
                             : product3(fft_sizes_gs);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      const double complex *din = grid_buffer_dev_1;
      if (is_complex) {
        din = grid_rs;
      } else {
        const size_t npts_real = product3(fft_sizes_rs);
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)grid_buffer_dev_1, npts_real,
                                       FFT_STREAM);
      }

      fft_gpu_1d_local_device(true, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              din, grid_buffer_dev_2, stream);

      // Pack buffers
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffers
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);

      // Perform the second FFT
      fft_gpu_1d_local_device(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Pack buffers
      collect_z_and_distribute_y_blocked_pack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
    }

    // Communicate buffers
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    // Perform the third FFT
    if (index_to_cart != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_gs, stream);
      fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    const double complex *din = grid_buffer_dev_2;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    fft_gpu_2d_local_device(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        true, false, din, grid_buffer_dev_1, stream);

    // Perform second transpose
    collect_z_and_distribute_y_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    // Perform the third FFT
    if (index_to_cart != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_gs, stream);
      fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
    }

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      const double complex *din = grid_buffer_dev_1;
      if (is_complex) {
        din = grid_rs;
      } else {
        const size_t npts_real = product3(fft_sizes_rs);
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)grid_buffer_dev_1, npts_real,
                                       FFT_STREAM);
      }

      fft_gpu_1d_local_device(true, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              din, grid_buffer_dev_2, stream);

      // Pack buffers
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffers
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);
    }

    // Perform the third FFT
    if (index_to_cart != NULL) {
      if (fft_sizes_rs[2] > 0) {
        fft_gpu_2d_local_device(true,
                                (const int[2]){npts_global[1], npts_global[2]},
                                fft_sizes_ms[0], true, false, grid_buffer_dev_2,
                                grid_buffer_dev_1, stream);
      }
      reorder_gather_index(grid_buffer_dev_1, grid_gs, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else {
      if (fft_sizes_rs[2] > 0) {
        fft_gpu_2d_local_device(
            true, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_ms[0], true, false, grid_buffer_dev_2, grid_gs, stream);
        fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                             number_of_points_to_scale, FFT_STREAM);
      }
    }
  } else {
    const double complex *din = grid_buffer_dev_1;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    if (index_to_cart != NULL) {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false, din,
                              grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false, din, grid_gs,
                              stream);
      fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing forward 3D-FFT wrapper (blocked). Stages the real-space
 *        grid onto the device, runs the device entry point, and stages the
 *        g-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_blocked(
    const double complex *grid_rs, bool is_complex, double complex *grid_gs,
    int *index_to_cart, const int npts_gs_local, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_count = max_size_t(
      npts_gs_local > 0 ? (size_t)npts_gs_local : 0,
      (size_t)proc2local_gs[my_process][0][1] *
          proc2local_gs[my_process][1][1] *
          proc2local_gs[my_process][2][1]);
  fft_gpu_ensure_io_buffer_size(
      max_size_t(1, max_size_t(rs_count, gs_count)));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t rs_bytes = is_complex ? (size_t)rs_count * sizeof(double complex)
                                     : (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs, rs_bytes, (offloadStream_t)stream);
  fft_3d_gpu_fw_blocked_device(
      dev_rs, is_complex, dev_gs, index_to_cart, npts_gs_local, npts_global,
      proc2local_rs, proc2local_ms, proc2local_gs, proc2local_x_gs,
      proc2local_y_gs, redistribution, comm, sub_comm, stream);
  if (gs_count > 0)
    offloadMemcpyAsyncDtoH(grid_gs, dev_gs,
                           (size_t)gs_count * sizeof(double complex),
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_blocked_device(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  {
    int periods[2];
    int my_coord[2];
    cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  }
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, true) && proc_grid[0] > 1) {
    const int handle = fft_timer_start("3d_fw_r2c_b");
    const int handle2 =
        fft_timer_start("3d_fw_r2c_b_%i_%i_%i_%i", npts_global[0],
                        npts_global[1], npts_global[2], cp_mpi_comm_size(comm));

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

    // The total number of points may be larger than the largest representable
    // number of type int (large semiempirical systems) So, we need to convert
    // the lengths to long int first
    const long int number_of_points = ((long int)npts_global[0]) *
                                      ((long int)npts_global[1]) *
                                      ((long int)npts_global[2]);
    const double scaling_factor = 1.0 / ((double)number_of_points);
    const size_t number_of_points_to_scale =
        index_to_cart_pos != NULL
            ? (size_t)number_of_negative_points +
                  (size_t)number_of_positive_points
            : product3(fft_sizes_gs);

    // We use different data distribution schemes depending on the availability
    // of a distributed FFT library because FFTW requires the data to the
    // different FFTs to be consecutively stored in memory. This is not possible
    // without a distributed FFT library because this would require the
    // implementation of the Guru interface which is not available with all
    // implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      const size_t rs_vol = product3(fft_sizes_rs);
      const size_t gs_vol = product3(fft_sizes_gs);
      double complex *gb_dev_1, *gb_dev_2;
      ensure_driver_buffers(max_size_t(rs_vol, gs_vol), &gb_dev_1, &gb_dev_2);
      if (fft_sizes_rs[2] > 0) {
        ray_fw_r2c_2d_device_resident((const double complex *)grid_rs, gb_dev_2,
                                      gb_dev_1, fft_sizes_rs, npts_global,
                                      npts_global_gspace, fft_sizes_rs[2],
                                      sub_comm[1], stream);
        collect_z_and_distribute_y_blocked_transpose_pack_device(
            gb_dev_1, gb_dev_2, redistribution, proc2local_y_gs, stream);
      }
      offloadStreamSynchronize((offloadStream_t)stream);
      collect_z_and_distribute_y_blocked_comm_device(
          gb_dev_2, gb_dev_1, redistribution, sub_comm[0], stream);
      if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
        fft_gpu_1d_local_device(true, npts_global[2],
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                                npts_global[2], gb_dev_1, gb_dev_2, stream);
        if ((((size_t)number_of_positive_points +
              (size_t)number_of_negative_points) *
             sizeof(double complex)) > 0)
          offloadMemsetAsync(
            grid_gs,
            0,
            ((size_t)number_of_positive_points +
             (size_t)number_of_negative_points) *
            sizeof(double complex),
            (offloadStream_t)stream);
        reorder_scatter_pairs(gb_dev_2, grid_gs, index_to_cart_pos,
                              number_of_positive_points, scaling_factor, false,
                              stream);
        reorder_scatter_pairs(gb_dev_2, grid_gs, index_to_cart_neg,
                              number_of_negative_points, scaling_factor, true,
                              stream);
      } else {
        fft_gpu_1d_local_device(true, npts_global[2],
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                                (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                                npts_global[2], gb_dev_1, grid_gs, stream);
        fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                             number_of_points_to_scale,
                             (offloadStream_t)stream);
      }
    } else if (proc_grid[0] > 1) {
      cp_assert(fft_sizes_rs[1] == npts_global[1]);
#if __FFT_GPU_MPI_BACKEND
      {
        void *fft_stream = stream;
        const size_t rs_vol = product3(fft_sizes_rs);
        const size_t gs_vol = product3(fft_sizes_gs);
        int l0, l0s, l1, l1s;
        const size_t req_r2c = (size_t)fft_gpu_mpi_3d_distributed_sizes_r2c(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], &l0, &l0s, &l1, &l1s);
        double complex *d1, *d2;
        ensure_driver_buffers(
            max_size_t(max_size_t(gs_vol, req_r2c), (rs_vol + 1) / 2),
            &d1, &d2);

        fft_gpu_mpi_3d_r2c_distributed_device(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], (const double *)(const void *)grid_rs, d2, stream);
        if (index_to_cart_pos != NULL && index_to_cart_neg != NULL) {
          const size_t npts_halfspace =
              (size_t)number_of_positive_points +
              (size_t)number_of_negative_points;
          if (number_of_positive_points > 0)
            reorder_scatter_pairs(
                d2, grid_gs, (const int (*)[2])index_to_cart_pos,
                number_of_positive_points, scaling_factor, false, fft_stream);
          if (number_of_negative_points > 0)
            reorder_scatter_pairs(
                d2, grid_gs, (const int (*)[2])index_to_cart_neg,
                number_of_negative_points, scaling_factor, true, fft_stream);
        } else {
          fft_gpu_launch_transpose_2d(
              (const double *)d2, (double *)grid_gs, fft_sizes_gs[0],
              (size_t)fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              (size_t)fft_sizes_gs[1] * fft_sizes_gs[2], 2, FFT_STREAM);
        }
        fft_stop_timer(handle2);
        fft_stop_timer(handle);
        fft_gpu_driver_unlock();
        return;
      }
#endif
    }
    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_fw_r2c_b");
  const int handle2 =
      fft_timer_start("3d_fw_r2c_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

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

  // The total number of points may be larger than the largest representable
  // number of type int (large semiempirical systems) So, we need to convert the
  // lengths to long int first
  const long int number_of_points = ((long int)npts_global[0]) *
                                    ((long int)npts_global[1]) *
                                    ((long int)npts_global[2]);
  const double scaling_factor = 1.0 / ((double)number_of_points);
  const size_t number_of_points_to_scale =
      index_to_cart_pos != NULL
          ? (size_t)number_of_negative_points +
                (size_t)number_of_positive_points
          : product3(fft_sizes_gs);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      fft_gpu_1d_r2c_local_device(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (const double *)grid_rs, grid_buffer_dev_2, stream);

      // Pack buffer
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffer
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);

      // Perform the second FFT
      fft_gpu_1d_local_device(true, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Pack the buffer
      collect_z_and_distribute_y_blocked_pack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);
    }

    // Exchange data
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      if ((((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_gs, index_to_cart_pos,
                            number_of_positive_points, scaling_factor, false,
                            fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_gs, index_to_cart_neg,
                            number_of_negative_points, scaling_factor, true,
                            fft_stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_gs, stream);
      fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    // Perform the first FFT
    fft_gpu_1d_r2c_local_device(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_rs[2], true, false,
        (size_t)npts_global[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (const double *)grid_rs, grid_buffer_dev_2, stream);
    fft_gpu_1d_local_device(
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_rs[2], true,
        false, (size_t)npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
        grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Perform second transpose
    collect_z_and_distribute_y_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    // Perform the third FFT
    if (index_to_cart_neg != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      if ((((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_gs, index_to_cart_pos,
                            number_of_positive_points, scaling_factor, false,
                            fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_gs, index_to_cart_neg,
                            number_of_negative_points, scaling_factor, true,
                            fft_stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_gs, stream);
      fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
    }

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      cp_assert(grid_rs != NULL);

      if (fft_sizes_rs[1] > 0 && fft_sizes_rs[2] > 0) {
        fft_gpu_1d_r2c_local_device(
            npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
            (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
            (const double *)grid_rs, grid_buffer_dev_2, stream);
      }

      // Pack buffer
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffer
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);

      // Perform the second FFT
      if (fft_sizes_gs[0] > 0) {
        fft_gpu_2d_local_device(true,
                                (const int[2]){npts_global[1], npts_global[2]},
                                fft_sizes_gs[0], true, false, grid_buffer_dev_2,
                                grid_buffer_dev_1, stream);
      }
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      if (((size_t)number_of_points_to_scale * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          (size_t)number_of_points_to_scale * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_gs, index_to_cart_pos,
                            number_of_positive_points, scaling_factor, false,
                            fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_gs, index_to_cart_neg,
                            number_of_negative_points, scaling_factor, true,
                            fft_stream);
    } else {
      if (fft_sizes_rs[2] > 0 && fft_sizes_gs[0] > 0) {
        fft_gpu_2d_local_device(
            true, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_gs[0], true, false, grid_buffer_dev_2, grid_gs, stream);
        fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                             number_of_points_to_scale, FFT_STREAM);
      }
    }
  } else {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      fft_gpu_1d_r2c_local_device(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, true,
          (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
          (const double *)grid_rs, grid_buffer_dev_2, stream);

      // Perform the second FFT
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_gs[0],
          false, false, grid_buffer_dev_2, grid_buffer_dev_1, stream);
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      if (((size_t)number_of_points_to_scale * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          (size_t)number_of_points_to_scale * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_gs, index_to_cart_pos,
                            number_of_positive_points, scaling_factor, false,
                            fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_gs, index_to_cart_neg,
                            number_of_negative_points, scaling_factor, true,
                            fft_stream);
    } else {
      if (fft_sizes_rs[2] > 0) {
        fft_gpu_2d_local_device(
            true, (const int[2]){npts_global[1], npts_global[2]},
            fft_sizes_gs[0], false, false, grid_buffer_dev_2, grid_gs, stream);
        fft_gpu_launch_scale((double *)grid_gs, scaling_factor,
                             number_of_points_to_scale, FFT_STREAM);
      }
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing forward R2C 3D-FFT wrapper (blocked). Stages the
 *        real-space grid onto the device, runs the device entry point, and
 *        stages the g-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_blocked(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_count = (size_t)proc2local_gs[my_process][0][1] *
                          proc2local_gs[my_process][1][1] *
                          proc2local_gs[my_process][2][1];
  const size_t out_count =
      (index_to_cart_pos != NULL && index_to_cart_neg != NULL)
          ? (size_t)number_of_positive_points +
                (size_t)number_of_negative_points
          : gs_count;
  fft_gpu_ensure_io_buffer_size(
      max_size_t(1, max_size_t(rs_count, max_size_t(gs_count, out_count))));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t rs_bytes = (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs, rs_bytes,
                           (offloadStream_t)stream);
  fft_3d_gpu_fw_r2c_blocked_device(
      (const double *)dev_rs, dev_gs, index_to_cart_pos, index_to_cart_neg,
      number_of_positive_points, number_of_negative_points, npts_global,
      npts_global_gspace, proc2local_rs, proc2local_ms, proc2local_gs,
      proc2local_x_gs, proc2local_y_gs, redistribution, comm, sub_comm, stream);
  const size_t out_bytes = (size_t)out_count * sizeof(double complex);
  if (out_bytes > 0)
    offloadMemcpyAsyncDtoH(grid_gs, dev_gs, out_bytes,
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Backward blocked 3D GPU FFT on device buffers.
 ******************************************************************************/
void fft_3d_gpu_bw_blocked_device(
    const double complex *grid_gs, int *index_to_cart, int number_of_local_gpts,
    double complex *grid_rs, bool is_complex, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  {
    int periods[2];
    int my_coord[2];
    cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  }
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, false) &&
      (proc_grid[0] > 1 || proc_grid[1] > 1)) {
    const int handle = fft_timer_start("3d_bw_b");
    const int handle2 =
        fft_timer_start("3d_bw_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                        npts_global[2], cp_mpi_comm_size(comm));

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

    // We use different data distribution schemes depending on the availability
    // of a distributed FFT library because FFTW requires the data to the
    // different FFTs to be consecutively stored in memory. This is not possible
    // without a distributed FFT library because this would require the
    // implementation of the Guru interface which is not available with all
    // implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      size_t gs_vol = product3(fft_sizes_gs);
      if (number_of_local_gpts > gs_vol)
        gs_vol = number_of_local_gpts;
      double complex *d1, *d2;
      ensure_driver_buffers(max_size_t(rs_vol, gs_vol), &d1, &d2);

      const double complex *din = grid_gs;
      if (index_to_cart != NULL) {
        if (((size_t)gs_vol * sizeof(double complex)) > 0)
          offloadMemsetAsync(
            d1,
            0,
            (size_t)gs_vol * sizeof(double complex),
            FFT_STREAM);
        reorder_scatter_index(grid_gs, d1, index_to_cart, number_of_local_gpts,
                              1.0, false, fft_stream);
        din = d1;
      }

      fft_gpu_1d_local_device(
          false, npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
          npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], din, d2, stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_z_blocked_comm_device(d2, d1, redistribution,
                                                     sub_comm[0], stream);
      if (fft_sizes_rs[2] > 0) {
        collect_y_and_distribute_z_blocked_transpose_unpack_device(
            d1, d2, redistribution, proc2local_y_gs, fft_stream);
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        ray_bw_c2c_2d_device_d2d(d2, is_complex, fft_sizes_rs, npts_global,
                                 fft_sizes_rs[2], sub_comm[1], grid_rs,
                                 fft_stream);
      }
    } else if (proc_grid[0] > 1) {
#if __FFT_GPU_MPI_BACKEND
      {
        void *fft_stream = stream;
        const size_t rs_vol = product3(fft_sizes_rs);
        size_t gs_vol = product3(fft_sizes_gs);
        if (number_of_local_gpts > gs_vol)
          gs_vol = number_of_local_gpts;
        double complex *d1, *d2;
        ensure_driver_buffers(max_size_t(rs_vol, gs_vol), &d1, &d2);
        double complex *din, *dout, *dtmp;
        if (index_to_cart != NULL) {
          if (((size_t)gs_vol * sizeof(double complex)) > 0)
            offloadMemsetAsync(
              d1,
              0,
              (size_t)gs_vol * sizeof(double complex),
              FFT_STREAM);
          reorder_scatter_index((const double complex *)grid_gs, d1,
                                index_to_cart, number_of_local_gpts, 1.0, false,
                                fft_stream);
          din = d1;
        } else {

          fft_gpu_launch_transpose_2d((const double *)grid_gs, (double *)d2,
                                      (size_t)fft_sizes_gs[1] * fft_sizes_gs[2],
                                      fft_sizes_gs[0],
                                      (size_t)fft_sizes_gs[1] * fft_sizes_gs[2],
                                      fft_sizes_gs[0], 2, FFT_STREAM);
          din = d2;
        }
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        dout = pingpong_other_buffer(din, d1, d2);
        fft_gpu_mpi_3d_distributed_device(
            false,
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], din, dout, stream);
        dtmp = pingpong_other_buffer(dout, d1, d2);
        if (is_complex) {
          fft_gpu_launch_transpose_xyz2zyx(
              (const double *)dout, (double *)grid_rs, fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2], 2, FFT_STREAM);
        } else {
          fft_gpu_launch_transpose_xyz2zyx(
              (const double *)dout, (double *)dtmp, fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2], 2, FFT_STREAM);
          fft_gpu_launch_complex_to_real((const double *)dtmp,
                                         (double *)grid_rs, rs_vol, FFT_STREAM);
        }
        fft_stop_timer(handle2);
        fft_stop_timer(handle);
        fft_gpu_driver_unlock();
        return;
      }
#endif
    } else if (proc_grid[1] > 1) {
#if __FFT_GPU_MPI_BACKEND
      {
        if (fft_sizes_rs[2] > 0) {
          void *fft_stream = stream;
          const size_t rs_vol = product3(fft_sizes_rs);
          size_t gs_vol = product3(fft_sizes_gs);
          if (number_of_local_gpts > gs_vol)
            gs_vol = number_of_local_gpts;
          int l0, l0s, l1, l1s;
          const size_t req = (size_t)fft_gpu_mpi_3d_distributed_sizes(
              (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
              sub_comm[1], &l0, &l0s, &l1, &l1s);
          double complex *d1, *d2;
          ensure_driver_buffers(max_size_t(max_size_t(rs_vol, gs_vol), req), &d1,
                            &d2);
          double complex *din, *dout, *dtmp;
          if (index_to_cart != NULL) {

            if (((size_t)gs_vol * sizeof(double complex)) > 0)
              offloadMemsetAsync(
                d1,
                0,
                (size_t)gs_vol * sizeof(double complex),
                FFT_STREAM);
            if (number_of_local_gpts > 0)
              reorder_scatter_index((const double complex *)grid_gs, d1,
                                    index_to_cart, number_of_local_gpts, 1.0,
                                    false, fft_stream);
            din = d1;
          } else {
            din = (double complex *)grid_gs;
          }
          offloadStreamSynchronize((offloadStream_t)fft_stream);
          dout = pingpong_other_buffer(din, d1, d2);
          fft_gpu_mpi_3d_distributed_device(
              false,
              (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
              sub_comm[1], din, dout, stream);
          dtmp = pingpong_other_buffer(dout, d1, d2);
          if (is_complex) {
            transpose_2d_or_block((const double *)dout, (double *)grid_rs,
                                  fft_sizes_rs[0], fft_sizes_rs[1],
                                  fft_sizes_rs[2], fft_sizes_rs[0],
                                  fft_sizes_rs[1], 2, fft_stream);
          } else {
            transpose_2d_or_block((const double *)dout, (double *)dtmp,
                                  fft_sizes_rs[0], fft_sizes_rs[1],
                                  fft_sizes_rs[2], fft_sizes_rs[0],
                                  fft_sizes_rs[1], 2, fft_stream);
            fft_gpu_launch_complex_to_real(
                (const double *)dtmp, (double *)grid_rs, rs_vol, FFT_STREAM);
          }
        }
        fft_stop_timer(handle2);
        fft_stop_timer(handle);
        fft_gpu_driver_unlock();
        return;
      }
#endif
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_bw_b");
  const int handle2 =
      fft_timer_start("3d_bw_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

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
  /* The scatter map targets the local g-space box, so only that part of the
   * grow-only driver buffer needs to be cleared before each transform. */
  const size_t local_gs_volume = product3(fft_sizes_gs);

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    const double complex *din = grid_gs;
    if (index_to_cart != NULL) {
      if ((local_gs_volume * sizeof(double complex)) > 0)
        offloadMemsetAsync(grid_buffer_dev_1, 0,
                           local_gs_volume * sizeof(double complex),
                           FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                            index_to_cart, number_of_local_gpts, 1.0, false,
                            fft_stream);
      din = grid_buffer_dev_1;
    }

    // Perform the first FFT in z-direction
    fft_gpu_1d_local_device(false, npts_global[2],
                            (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                            din, grid_buffer_dev_2, stream);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    if (fft_sizes_rs[2] > 0) {

      collect_y_and_distribute_z_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);

      // Perform the second FFT and one transposition (z_D,x_D,y)->(y,z_D,x_D)
      fft_gpu_1d_local_device(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);

      // Collect data in z-direction and distribute y-direction
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)
      if (is_complex) {
        fft_gpu_1d_local_device(
            false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false,
            true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_dev_1, (double complex *)grid_rs, stream);
      } else {
        fft_gpu_1d_local_device(
            false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false,
            true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_dev_1, grid_buffer_dev_2, stream);
        fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                       (double *)grid_rs,
                                       product3(fft_sizes_rs), FFT_STREAM);
      }
    }
  } else if (proc_grid[0] > 1) {

    const double complex *din = grid_gs;
    if (index_to_cart != NULL) {
      if ((local_gs_volume * sizeof(double complex)) > 0)
        offloadMemsetAsync(grid_buffer_dev_1, 0,
                           local_gs_volume * sizeof(double complex),
                           FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                            index_to_cart, number_of_local_gpts, 1.0, false,
                            fft_stream);
      din = grid_buffer_dev_1;
    }

    // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                            din, grid_buffer_dev_2, stream);

    // Collect data in y-direction and distribute x-direction
    // (z,x,y_d)->(z_d,x,y)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);
    collect_y_and_distribute_z_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);

    // Perform the second FFT and one transposition (z_d,x,y)->(x,y,z_d)

    if (is_complex) {
      fft_gpu_2d_local_device(false,
                              (const int[2]){npts_global[0], npts_global[1]},
                              fft_sizes_ms[2], false, true, grid_buffer_dev_2,
                              (double complex *)grid_rs, stream);
    } else {
      fft_gpu_2d_local_device(false,
                              (const int[2]){npts_global[0], npts_global[1]},
                              fft_sizes_ms[2], false, true, grid_buffer_dev_2,
                              grid_buffer_dev_1, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }

  } else if (proc_grid[1] > 1) {
    const double complex *din = grid_gs;
    if (index_to_cart != NULL) {
      if ((local_gs_volume * sizeof(double complex)) > 0)
        offloadMemsetAsync(grid_buffer_dev_1, 0,
                           local_gs_volume * sizeof(double complex),
                           FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                            index_to_cart, number_of_local_gpts, 1.0, false,
                            fft_stream);
      din = grid_buffer_dev_1;
    }

    if (fft_sizes_rs[2] > 0) {

      // Perform the first FFT in z-direction
      fft_gpu_2d_local_device(
          false, (const int[2]){npts_global[1], npts_global[2]},
          fft_sizes_gs[0], false, true, din, grid_buffer_dev_2, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
          stream);

      // Collect data in z-direction and distribute y-direction
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)
      if (is_complex) {
        fft_gpu_1d_local_device(
            false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false,
            true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_dev_2, (double complex *)grid_rs, stream);
      } else {
        fft_gpu_1d_local_device(
            false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false,
            true, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_dev_2, grid_buffer_dev_1, stream);
        fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                       (double *)grid_rs,
                                       product3(fft_sizes_rs), FFT_STREAM);
      }
    }
  } else {
    const double complex *din = grid_gs;
    if (index_to_cart != NULL) {
      if ((local_gs_volume * sizeof(double complex)) > 0)
        offloadMemsetAsync(grid_buffer_dev_1, 0,
                           local_gs_volume * sizeof(double complex),
                           FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                            index_to_cart, number_of_local_gpts, 1.0, false,
                            fft_stream);
      din = grid_buffer_dev_1;
    }

    if (is_complex) {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false, din,
                              (double complex *)grid_rs, stream);
    } else {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false, din,
                              grid_buffer_dev_2, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing backward 3D-FFT wrapper (blocked). Stages the g-space
 *        grid onto the device, runs the device entry point, and stages the
 *        real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_blocked(
    const double complex *grid_gs, int *index_to_cart, int number_of_local_gpts,
    double complex *grid_rs, bool is_complex, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_full = (size_t)proc2local_gs[my_process][0][1] *
                         proc2local_gs[my_process][1][1] *
                         proc2local_gs[my_process][2][1];
  const size_t gs_in =
      index_to_cart != NULL ? (size_t)number_of_local_gpts : gs_full;
  fft_gpu_ensure_io_buffer_size(
      max_size_t(1, max_size_t(rs_count, gs_in)));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t gs_bytes = (size_t)gs_in * sizeof(double complex);
  if (gs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_gs, grid_gs, gs_bytes,
                           (offloadStream_t)stream);
  fft_3d_gpu_bw_blocked_device(
      dev_gs, index_to_cart, number_of_local_gpts, dev_rs, is_complex,
      npts_global, proc2local_rs, proc2local_ms, proc2local_gs, proc2local_x_gs,
      proc2local_y_gs, redistribution, comm, sub_comm, stream);
  const size_t rs_bytes = is_complex ? (size_t)rs_count * sizeof(double complex)
                                     : (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs, rs_bytes, (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_blocked_device(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_positive_points, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  {
    int periods[2];
    int my_coord[2];
    cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  }
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, true) && proc_grid[0] > 1) {
    const int handle = fft_timer_start("3d_bw_c2r_b");
    const int handle2 =
        fft_timer_start("3d_bw_c2r_b_%i_%i_%i_%i", npts_global[0],
                        npts_global[1], npts_global[2], cp_mpi_comm_size(comm));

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

    // We use different data distribution schemes depending on the availability
    // of a distributed FFT library because FFTW requires the data to the
    // different FFTs to be consecutively stored in memory. This is not possible
    // without a distributed FFT library because this would require the
    // implementation of the Guru interface which is not available with all
    // implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      const size_t rs_vol_w = product3(fft_sizes_rs);
      const size_t gs_vol_w = product3(fft_sizes_gs);
      const int npos = number_of_positive_points;
      double complex *gb_dev_1, *gb_dev_2;
      ensure_driver_buffers(max_size_t(gs_vol_w, rs_vol_w), &gb_dev_1,
                            &gb_dev_2);
      const double complex *din = grid_gs;
      if (index_to_cart_pos != NULL) {
        if ((gs_vol_w * sizeof(double complex)) > 0)
          offloadMemsetAsync(gb_dev_1, 0,
                             gs_vol_w * sizeof(double complex),
                             (offloadStream_t)stream);
        if (npos > 0)
          reorder_scatter_pairs_reverse((const double complex *)grid_gs,
                                        gb_dev_1, index_to_cart_pos, npos, 1.0,
                                        false, stream);
        din = gb_dev_1;
      }

      // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
      fft_gpu_1d_local_device(false, npts_global[2],
                              (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                              din, gb_dev_2, stream);

      // Perform second redistribution and transpose (z,x_d,y_d)->(x_d,y,z_d)
      offloadStreamSynchronize((offloadStream_t)stream);
      collect_y_and_distribute_z_blocked_comm_device(
          gb_dev_2, gb_dev_1, redistribution, sub_comm[0], stream);

      if (fft_sizes_rs[2] > 0) {
        collect_y_and_distribute_z_blocked_transpose_unpack_device(
            gb_dev_1, gb_dev_2, redistribution, proc2local_y_gs, stream);
        ray_bw_c2r_2d_device_resident(gb_dev_2, gb_dev_1,
                                      (double complex *)grid_rs, fft_sizes_rs,
                                      npts_global, npts_global_gspace,
                                      fft_sizes_rs[2], sub_comm[1], stream);
      }
    } else if (proc_grid[0] > 1) {
#if __FFT_GPU_MPI_BACKEND
      {
        void *fft_stream = stream;
        const size_t rs_vol = product3(fft_sizes_rs);
        const size_t gs_vol = product3(fft_sizes_gs);
        const int npos = number_of_positive_points;
        int l0, l0s, l1, l1s;
        const size_t req_c2r = (size_t)fft_gpu_mpi_3d_distributed_sizes_r2c(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], &l0, &l0s, &l1, &l1s);
        double complex *d1, *d2;
        ensure_driver_buffers(
            max_size_t(max_size_t(gs_vol, req_c2r), (rs_vol + 1) / 2),
            &d1, &d2);
        if (index_to_cart_pos != NULL) {
          if (((size_t)gs_vol * sizeof(double complex)) > 0)
            offloadMemsetAsync(
              d1,
              0,
              (size_t)gs_vol * sizeof(double complex),
              FFT_STREAM);
          if (npos > 0)
            reorder_scatter_pairs_reverse((const double complex *)grid_gs, d1,
                                          (const int (*)[2])index_to_cart_pos,
                                          npos, 1.0, false, fft_stream);
          fft_gpu_mpi_3d_c2r_distributed_device(
              (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
              sub_comm[0], d1, (double *)grid_rs, stream);
        } else {

          fft_gpu_launch_transpose_2d((const double *)grid_gs, (double *)d2,
                                      (size_t)fft_sizes_gs[1] * fft_sizes_gs[2],
                                      fft_sizes_gs[0],
                                      (size_t)fft_sizes_gs[1] * fft_sizes_gs[2],
                                      fft_sizes_gs[0], 2, FFT_STREAM);
          fft_gpu_mpi_3d_c2r_distributed_device(
              (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
              sub_comm[0], d2, (double *)grid_rs, stream);
        }
        fft_stop_timer(handle2);
        fft_stop_timer(handle);
        fft_gpu_driver_unlock();
        return;
      }
#endif
    }
    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_bw_c2r_b");
  const int handle2 =
      fft_timer_start("3d_bw_c2r_b_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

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

  const size_t gs_src_extent =
      index_to_cart_pos != NULL
          ? (size_t)gpu_index_pairs_source_extent(index_to_cart_pos,
                                                  number_of_positive_points)
          : product3(fft_sizes_gs);

  if (index_to_cart_pos != NULL) {

    if ((product3(fft_sizes_gs) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        product3(fft_sizes_gs) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_reverse(
        (const double complex *)grid_gs, grid_buffer_dev_1, index_to_cart_pos,
        number_of_positive_points, 1.0, false, fft_stream);
  }

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {

      if ((product3(fft_sizes_gs) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          product3(fft_sizes_gs) * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_reverse(
          (const double complex *)grid_gs, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);

    if (fft_sizes_rs[2] > 0) {

      collect_y_and_distribute_z_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);

      // Perform the second FFT and one transposition (x,z,y)->(y,x,z)
      fft_gpu_1d_local_device(false, npts_global[1],
                              (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1],
          stream);
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
      fft_gpu_1d_c2r_local_device(
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_1, (double *)grid_rs, stream);
    }
  } else if (proc_grid[0] > 1) {

    if (index_to_cart_pos != NULL) {

      if ((product3(fft_sizes_gs) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          product3(fft_sizes_gs) * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_reverse(
          (const double complex *)grid_gs, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            (size_t)fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], (size_t)fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Collect data in y-direction and distribute x-direction (z,x,y_d) ->
    // (z_d,x,y)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0],
        stream);
    collect_y_and_distribute_z_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);

    // Perform the second FFT and one transposition (z_d,x,y)->(y,z_d,x)
    fft_gpu_1d_local_device(false, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_1, (double *)grid_rs, stream);

  } else if (proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {

      if ((product3(fft_sizes_gs) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          product3(fft_sizes_gs) * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_reverse(
          (const double complex *)grid_gs, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    if (fft_sizes_rs[2] > 0) {

      // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
      if (fft_sizes_gs[0] > 0) {
        fft_gpu_2d_local_device(false,
                                (const int[2]){npts_global[1], npts_global[2]},
                                fft_sizes_gs[0], false, true, grid_buffer_dev_1,
                                grid_buffer_dev_2, stream);
      }

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
          stream);
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
      if (fft_sizes_rs[1] > 0 && fft_sizes_rs[2] > 0) {
        fft_gpu_1d_c2r_local_device(
            npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
            npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
            grid_buffer_dev_2, (double *)grid_rs, stream);
      }
    }
  } else {
    if (index_to_cart_pos != NULL) {

      if ((product3(fft_sizes_gs) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          product3(fft_sizes_gs) * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_reverse(
          (const double complex *)grid_gs, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first two FFTs
    fft_gpu_2d_local_device(false,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // And the R2C FFT separately to get rid of additional transposition steps
    fft_gpu_1d_c2r_local_device(npts_global[0], (size_t)npts_global[1] * npts_global[2],
                                true, true, (size_t)npts_global[1] * npts_global[2],
                                (size_t)npts_global[1] * npts_global[2],
                                grid_buffer_dev_2, (double *)grid_rs, stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
#if __FFT_GPU_MPI_BACKEND

/*******************************************************************************
 * \brief Device-resident distributed GPU 2D transform for the ray path
 *        (forward C2C).
 ******************************************************************************/
static void ray_fw_c2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("r_fw_c2c_2d_dev_res");
  void *fft_stream = stream;

  transpose_2d_or_block((const double *)dev_in, (double *)dev_other,
                        fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[2],
                        fft_sizes_rs[1], fft_sizes_rs[0], 2, fft_stream);
  fft_gpu_mpi_2d_distributed_device(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_other, dev_out, fft_stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident distributed GPU 2D transform for the ray path
 *        (forward R2C).
 ******************************************************************************/
static void ray_fw_r2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream) {
  const int fft_timer_handle = fft_timer_start("r_fw_r2c_2d_dev_res");
  void *fft_stream = stream;

  const int gspace0 = npts_global_gspace[0];
  transpose_2d_or_block((const double *)dev_in, (double *)dev_other,
                        fft_sizes_rs[1], npts_global[0], fft_sizes_rs[2],
                        fft_sizes_rs[1], (long long)2 * gspace0, 1,
                        fft_stream);
  fft_gpu_mpi_2d_r2c_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      dev_other, dev_out, fft_stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident distributed GPU 2D transform for the ray path
 *        (backward C2C).
 ******************************************************************************/
static void ray_bw_c2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("r_bw_c2c_2d_dev_res");
  void *fft_stream = stream;

  fft_gpu_mpi_2d_distributed_device(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_in, dev_other, fft_stream);
  transpose_2d_or_block((const double *)dev_other, (double *)dev_out,
                        fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2],
                        fft_sizes_rs[0], fft_sizes_rs[1], 2, fft_stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident distributed GPU 2D transform for the ray path
 *        (backward C2R).
 ******************************************************************************/
static void ray_bw_c2r_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream) {
  const int fft_timer_handle = fft_timer_start("r_bw_c2r_2d_dev_res");
  void *fft_stream = stream;

  const int gspace0 = npts_global_gspace[0];
  fft_gpu_mpi_2d_c2r_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      dev_in, dev_other, fft_stream);
  transpose_2d_or_block((const double *)dev_other, (double *)dev_out,
                        npts_global[0], fft_sizes_rs[1], fft_sizes_rs[2],
                        (long long)2 * gspace0, fft_sizes_rs[1], 1,
                        fft_stream);
  fft_stop_timer(fft_timer_handle);
}

#else

/*******************************************************************************
 * \brief Ray fw c2c 2d device resident.
 ******************************************************************************/
static void ray_fw_c2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    void *stream) {
  (void)dev_in;
  (void)dev_other;
  (void)dev_out;
  (void)fft_sizes_rs;
  (void)npts_global;
  (void)number_of_ffts;
  (void)sub_comm;
  (void)stream;
}
/*******************************************************************************
 * \brief Ray fw r2c 2d device resident.
 ******************************************************************************/
static void ray_fw_r2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream) {
  (void)dev_in;
  (void)dev_other;
  (void)dev_out;
  (void)fft_sizes_rs;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)number_of_ffts;
  (void)sub_comm;
  (void)stream;
}
/*******************************************************************************
 * \brief Ray bw c2c 2d device resident.
 ******************************************************************************/
static void ray_bw_c2c_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    void *stream) {
  (void)dev_in;
  (void)dev_other;
  (void)dev_out;
  (void)fft_sizes_rs;
  (void)npts_global;
  (void)number_of_ffts;
  (void)sub_comm;
  (void)stream;
}
/*******************************************************************************
 * \brief Ray bw c2r 2d device resident.
 ******************************************************************************/
static void ray_bw_c2r_2d_device_resident(
    const double complex *dev_in, double complex *dev_other,
    double complex *dev_out, const int fft_sizes_rs[3],
    const int npts_global[3], const int npts_global_gspace[3],
    int number_of_ffts, const cp_mpi_comm_t sub_comm, void *stream) {
  (void)dev_in;
  (void)dev_other;
  (void)dev_out;
  (void)fft_sizes_rs;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)number_of_ffts;
  (void)sub_comm;
  (void)stream;
}
#endif

/*******************************************************************************
 * \brief Host-facing backward C2R 3D-FFT wrapper (blocked). Stages the
 *        g-space grid onto the device, runs the device entry point, and stages
 *        the real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_blocked(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_local_gpts, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_full = (size_t)proc2local_gs[my_process][0][1] *
                         proc2local_gs[my_process][1][1] *
                         proc2local_gs[my_process][2][1];
  const size_t gs_in =
      index_to_cart_pos != NULL ? (size_t)number_of_local_gpts : gs_full;
  fft_gpu_ensure_io_buffer_size(
      max_size_t(1, max_size_t(rs_count, max_size_t(gs_full, gs_in))));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t gs_bytes = (size_t)gs_in * sizeof(double complex);
  if (gs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_gs, grid_gs, gs_bytes,
                           (offloadStream_t)stream);
  fft_3d_gpu_bw_c2r_blocked_device(
      dev_gs, index_to_cart_pos, number_of_local_gpts, (double *)dev_rs,
      npts_global, npts_global_gspace, proc2local_rs, proc2local_ms,
      proc2local_gs, proc2local_x_gs, proc2local_y_gs, redistribution, comm,
      sub_comm, stream);
  const size_t rs_bytes = (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs, rs_bytes,
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Forward ray-layout 3D GPU FFT on device buffers.
 ******************************************************************************/
void fft_3d_gpu_fw_ray_device(const double complex *grid_rs, bool is_complex,
                              double complex *grid_gs, int npts_gs_local,
                              const int npts_global[3], int *index_to_ray,
                              int (*proc2local_rs)[3][2],
                              int (*proc2local_ms)[3][2],
                              int (*proc2local_x_gs)[2], int *rays_per_process,
                              fft_redistribution_t *redistribution,
                              cp_mpi_comm_t comm,
                              const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, false)) {
    const int handle = fft_timer_start("3d_fw_r");
    const int handle2 =
        fft_timer_start("3d_fw_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                        npts_global[2], cp_mpi_comm_size(comm));

    const int my_process = cp_mpi_comm_rank(comm);

    // Collect the local sizes (for buffer sizes and FFT dimensions)
    int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                           proc2local_rs[my_process][1][1],
                           proc2local_rs[my_process][2][1]};
    int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                           proc2local_ms[my_process][1][1],
                           proc2local_ms[my_process][2][1]};
    int number_of_local_xy_rays = rays_per_process[my_process];

    // The total number of points may be larger than the largest representable
    // number of type int (large semiempirical systems) So, we need to convert
    // the lengths to long int first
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
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      double complex *grid_buffer_dev_1, *grid_buffer_dev_2;
      ensure_driver_buffers(max_size_t(rs_vol, req), &grid_buffer_dev_1,
                            &grid_buffer_dev_2);
      if (!is_complex) {
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)grid_buffer_dev_1, rs_vol,
                                       FFT_STREAM);
      }
      ray_fw_c2c_2d_device_resident(is_complex ? grid_rs : grid_buffer_dev_1,
                                    grid_buffer_dev_2, grid_buffer_dev_1,
                                    fft_sizes_rs, npts_global, fft_sizes_rs[2],
                                    sub_comm[1], stream);
      collect_z_and_distribute_xy_ray_pack_transposed_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      reorder_gather_index(grid_buffer_dev_1, grid_gs, index_to_ray,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else if (proc_grid[0] > 1) {
      double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
      double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
      void *fft_stream = stream;
      const double complex *din = grid_buffer_dev_1;
      if (is_complex) {
        din = grid_rs;
      } else {
        const size_t npts_real = product3(fft_sizes_rs);
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)grid_buffer_dev_1, npts_real,
                                       FFT_STREAM);
      }

      // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
          true, false, din, grid_buffer_dev_2, stream);

      // Perform second transpose (z_d,x,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_ray,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else if (proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      double complex *grid_buffer_dev_1, *grid_buffer_dev_2;
      ensure_driver_buffers(max_size_t(rs_vol, req), &grid_buffer_dev_1,
                            &grid_buffer_dev_2);
      if (!is_complex) {
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)grid_buffer_dev_1, rs_vol,
                                       FFT_STREAM);
      }
      ray_fw_c2c_2d_device_resident(is_complex ? grid_rs : grid_buffer_dev_1,
                                    grid_buffer_dev_2, grid_buffer_dev_1,
                                    fft_sizes_rs, npts_global, fft_sizes_rs[2],
                                    sub_comm[1], stream);
      collect_z_and_distribute_xy_ray_pack_transposed_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      reorder_gather_index(grid_buffer_dev_1, grid_gs, index_to_ray,
                           npts_gs_local, scaling_factor, false, fft_stream);
    } else {
      const size_t rs_vol_ray = product3(fft_sizes_rs);
      double complex *gb_dev_1, *gb_dev_2;
      ensure_driver_buffers(max_size_t(rs_vol_ray, (size_t)npts_gs_local),
                            &gb_dev_1, &gb_dev_2);
      const double complex *din = gb_dev_1;
      if (is_complex) {
        din = grid_rs;
      } else {
        fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                       (double *)gb_dev_1, rs_vol_ray,
                                       (offloadStream_t)stream);
      }

      fft_gpu_3d_local_device(true, npts_global, 1, false, false, din, gb_dev_2,
                              stream);
      reorder_gather_index(gb_dev_2, grid_gs, index_to_ray, npts_gs_local,
                           scaling_factor, false, stream);
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_fw_r");
  const int handle2 =
      fft_timer_start("3d_fw_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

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

    const double complex *din = grid_buffer_dev_2;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_local_device(true, npts_global[0],
                            (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            din, grid_buffer_dev_1, stream);

    // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
  } else if (proc_grid[0] > 1) {
    const double complex *din = grid_buffer_dev_1;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_gpu_2d_local_device(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        true, false, din, grid_buffer_dev_2, stream);

    // Perform second transpose (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
  } else if (proc_grid[1] > 1) {

    const double complex *din = grid_buffer_dev_2;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_local_device(true, npts_global[0],
                            (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            din, grid_buffer_dev_1, stream);

    // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_gs, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
  } else {
    const double complex *din = grid_buffer_dev_2;
    if (is_complex) {
      din = grid_rs;
    } else {
      const size_t npts_real = product3(fft_sizes_rs);
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    fft_gpu_3d_local_device(true, npts_global, 1, false, false, din,
                            grid_buffer_dev_1, stream);
    reorder_gather_index(grid_buffer_dev_1, grid_gs, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing forward 3D-FFT wrapper (ray). Stages the real-space grid
 *        onto the device, runs the device entry point, and stages the g-space
 *        result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_ray(const double complex *grid_rs, bool is_complex,
                       double complex *grid_gs, int npts_gs_local,
                       const int npts_global[3], int *index_to_ray,
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_count =
      npts_gs_local > 0 ? (size_t)npts_gs_local : 1;
  fft_gpu_ensure_io_buffer_size(
      max_size_t(max_size_t(1, rs_count), gs_count));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t rs_bytes = is_complex ? (size_t)rs_count * sizeof(double complex)
                                     : (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs, rs_bytes, (offloadStream_t)stream);
  fft_3d_gpu_fw_ray_device(dev_rs, is_complex, dev_gs, npts_gs_local,
                           npts_global, index_to_ray, proc2local_rs,
                           proc2local_ms, proc2local_x_gs, rays_per_process,
                           redistribution, comm, sub_comm, stream);
  if (npts_gs_local > 0)
    offloadMemcpyAsyncDtoH(grid_gs, dev_gs,
                           (size_t)npts_gs_local * sizeof(double complex),
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_ray_device(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, true)) {
    const int handle = fft_timer_start("3d_fw_r2c_r");
    const int handle2 =
        fft_timer_start("3d_fw_r2c_r_%i_%i_%i_%i", npts_global[0],
                        npts_global[1], npts_global[2], cp_mpi_comm_size(comm));

    const int my_process = cp_mpi_comm_rank(comm);

    // Collect the local sizes (for buffer sizes and FFT dimensions)
    int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                           proc2local_rs[my_process][1][1],
                           proc2local_rs[my_process][2][1]};
    int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                           proc2local_ms[my_process][1][1],
                           proc2local_ms[my_process][2][1]};
    int number_of_local_xy_rays = rays_per_process[my_process];

    // The total number of points may be larger than the largest representable
    // number of type int (large semiempirical systems) So, we need to convert
    // the lengths to long int first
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
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      const int gspace0 = npts_global_gspace[0];
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes_r2c(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      long long dst_extent;
      if (fft_sizes_rs[2] == 1)
        dst_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
      else
        dst_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 * fft_sizes_rs[2] +
            (long long)npts_global[0] * fft_sizes_rs[2];
      double complex *dev1, *dev2;
      ensure_driver_buffers(
          max_size_t(max_size_t(rs_vol, req), (size_t)((dst_extent + 1) / 2)),
          &dev1, &dev2);
      ray_fw_r2c_2d_device_resident((const double complex *)grid_rs, dev2, dev1,
                                    fft_sizes_rs, npts_global,
                                    npts_global_gspace, fft_sizes_rs[2],
                                    sub_comm[1], stream);
      collect_z_and_distribute_xy_ray_pack_transposed_device(
          dev1, dev2, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(dev2, dev1, redistribution,
                                                  comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(dev1, dev2, redistribution,
                                                    fft_stream);
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev2, dev1, stream);
      if ((((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
           (size_t)number_of_negative_points) *
           sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(
          dev1, grid_gs, index_to_ray_pos, number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_neg, number_of_negative_points, true, scaling_factor,
          false, fft_stream);
    } else if (proc_grid[0] > 1) {
      double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
      double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
      void *fft_stream = stream;

      // The first two FFTs can be performed locally
      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_gpu_1d_r2c_local_device(
          npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], true, false,
          (size_t)npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
          (const double *)grid_rs, grid_buffer_dev_1, stream);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_gpu_1d_local_device(
          true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], true,
          false, (size_t)npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
          grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // but we need to redistribute to rays (z_d,x,y) -> (z,xy_d)
      collect_z_and_distribute_xy_ray_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

      // Perform the third FFT (z,xy_d) -> (xy_d,z)
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      if ((((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(grid_buffer_dev_2, grid_gs, index_to_ray_pos,
                                  number_of_positive_points, false,
                                  index_to_ray_neg, number_of_negative_points,
                                  true, NULL, 0, false, scaling_factor, false,
                                  fft_stream);
    } else if (proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      const int gspace0 = npts_global_gspace[0];
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes_r2c(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      long long dst_extent;
      if (fft_sizes_rs[2] == 1)
        dst_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
      else
        dst_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 * fft_sizes_rs[2] +
            (long long)npts_global[0] * fft_sizes_rs[2];
      double complex *dev1, *dev2;
      ensure_driver_buffers(
          max_size_t(max_size_t(rs_vol, req), (size_t)((dst_extent + 1) / 2)),
          &dev1, &dev2);
      ray_fw_r2c_2d_device_resident((const double complex *)grid_rs, dev2, dev1,
                                    fft_sizes_rs, npts_global,
                                    npts_global_gspace, fft_sizes_rs[2],
                                    sub_comm[1], stream);
      collect_z_and_distribute_xy_ray_pack_transposed_device(
          dev1, dev2, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_z_and_distribute_xy_ray_comm_device(dev2, dev1, redistribution,
                                                  comm, stream);
      collect_z_and_distribute_xy_ray_unpack_device(dev1, dev2, redistribution,
                                                    fft_stream);
      fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev2, dev1, stream);
      if ((((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(
          dev1, grid_gs, index_to_ray_pos, number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_neg, number_of_negative_points, true, scaling_factor,
          false, fft_stream);
    } else {
      double complex *gb_dev_1 = fft_gpu_get_buffer_1();
      double complex *gb_dev_2 = fft_gpu_get_buffer_2();
      fft_gpu_ensure_buffer_size(
          max_size_t(product3(fft_sizes_rs),
                     product3(npts_global_gspace)));

      // FFTs (x,y,z_d) -> (y,z_d,x)
      fft_gpu_1d_r2c_local_device(
          npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
          (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
          (const double *)grid_rs, gb_dev_2, stream);
      // second FFT (y,z_d,x) -> (z_d,x,y)
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, gb_dev_2, gb_dev_1, stream);

      // Copy to the ray format
      if ((((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_gs,
          0,
          ((size_t)number_of_positive_points +
            (size_t)number_of_negative_points) *
           sizeof(double complex),
          (offloadStream_t)stream);
      reorder_scatter_pairs_multi(
          gb_dev_1, grid_gs, index_to_ray_pos, number_of_positive_points, false,
          index_to_ray_neg, number_of_negative_points, true, NULL, 0, false,
          scaling_factor, false, stream);
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_fw_r2c_r");
  const int handle2 =
      fft_timer_start("3d_fw_r2c_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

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

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (const double *)grid_rs, grid_buffer_dev_1, stream);

    // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    if ((((size_t)number_of_positive_points +
          (size_t)number_of_negative_points) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_gs,
        0,
        ((size_t)number_of_positive_points +
         (size_t)number_of_negative_points) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_gs, index_to_ray_pos, number_of_positive_points,
        false, index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
  } else if (proc_grid[0] > 1) {

    // The first two FFTs can be performed locally
    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], true, false,
        (size_t)npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
        (const double *)grid_rs, grid_buffer_dev_1, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_1d_local_device(
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], true,
        false, (size_t)npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // but we need to redistribute to rays (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    if ((((size_t)number_of_positive_points +
          (size_t)number_of_negative_points) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_gs,
        0,
        ((size_t)number_of_positive_points +
         (size_t)number_of_negative_points) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_gs, index_to_ray_pos, number_of_positive_points,
        false, index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
  } else if (proc_grid[1] > 1) {

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (const double *)grid_rs, grid_buffer_dev_1, stream);

    // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    if ((((size_t)number_of_positive_points +
          (size_t)number_of_negative_points) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_gs,
        0,
        ((size_t)number_of_positive_points +
         (size_t)number_of_negative_points) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_gs, index_to_ray_pos, number_of_positive_points,
        false, index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
  } else {

    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
        (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
        (const double *)grid_rs, grid_buffer_dev_2, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_2d_local_device(true,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Copy to the ray format
    if ((((size_t)number_of_positive_points +
          (size_t)number_of_negative_points) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_gs,
        0,
        ((size_t)number_of_positive_points +
         (size_t)number_of_negative_points) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_1, grid_gs, index_to_ray_pos, number_of_positive_points,
        false, index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing forward R2C 3D-FFT wrapper (ray). Stages the real-space
 *        grid onto the device, runs the device entry point, and stages the
 *        g-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_ray(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t out_count =
      max_size_t(1, (size_t)number_of_positive_points +
                        (size_t)number_of_negative_points);
  fft_gpu_ensure_io_buffer_size(
      max_size_t(max_size_t(1, rs_count), out_count));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  if (rs_count > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs, (size_t)rs_count * sizeof(double),
                           (offloadStream_t)stream);
  fft_3d_gpu_fw_r2c_ray_device(
      (const double *)dev_rs, dev_gs, index_to_ray_pos, index_to_ray_neg,
      number_of_positive_points, number_of_positive_conj,
      number_of_negative_points, npts_global, npts_global_gspace, proc2local_rs,
      proc2local_ms, proc2local_x_gs, rays_per_process, redistribution, comm,
      sub_comm, stream);
  if ((size_t)number_of_positive_points +
          (size_t)number_of_negative_points > 0)
    offloadMemcpyAsyncDtoH(
        grid_gs, dev_gs,
        ((size_t)number_of_positive_points +
         (size_t)number_of_negative_points) * sizeof(double complex),
        (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_ray_device(const double complex *grid_gs, int *index_to_ray,
                              int number_of_local_gpts, double complex *grid_rs,
                              bool is_complex, const int npts_global[3],
                              int (*proc2local_rs)[3][2],
                              int (*proc2local_ms)[3][2],
                              int (*proc2local_x_gs)[2], int *rays_per_process,
                              fft_redistribution_t *redistribution,
                              cp_mpi_comm_t comm,
                              const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, false)) {
    const int handle = fft_timer_start("3d_bw_r");
    const int handle2 =
        fft_timer_start("3d_bw_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                        npts_global[2], cp_mpi_comm_size(comm));

    const int my_process = cp_mpi_comm_rank(comm);

    // Collect the local sizes (for buffer sizes and FFT dimensions)
    int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                           proc2local_rs[my_process][1][1],
                           proc2local_rs[my_process][2][1]};
    int number_of_local_xy_rays = rays_per_process[my_process];

    // We use different data distribution schemes depending on the
    // availability of a distributed FFT library because FFTW requires the
    // data to the different FFTs to be consecutively stored in memory. This
    // is not possible without a distributed FFT library because this would
    // require the implementation of the Guru interface which is not available
    // with all implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      double complex *dev1, *dev2;
      ensure_driver_buffers(max_size_t(rs_vol, req), &dev1, &dev2);

      if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          dev1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, dev1, index_to_ray,
                            number_of_local_gpts, 1.0, false, fft_stream);
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev1, dev2, stream);
      collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                  fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                  comm, stream);
      collect_xy_and_distribute_z_ray_unpack_transposed_device(
          dev2, dev1, redistribution, fft_stream);
      if (is_complex) {
        ray_bw_c2c_2d_device_resident(dev1, dev2, (double complex *)grid_rs,
                                      fft_sizes_rs, npts_global,
                                      fft_sizes_rs[2], sub_comm[1], stream);
      } else {
        ray_bw_c2c_2d_device_resident(dev1, dev2, dev1, fft_sizes_rs,
                                      npts_global, fft_sizes_rs[2], sub_comm[1],
                                      stream);
        fft_gpu_launch_complex_to_real((const double *)dev1, (double *)grid_rs,
                                       rs_vol, FFT_STREAM);
      }
    } else if (proc_grid[0] > 1) {
      double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
      double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
      void *fft_stream = stream;

      if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                            index_to_ray, number_of_local_gpts, 1.0, false,
                            fft_stream);
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Perform transpose (z,xy_d) -> (z_d,x,y)
      collect_xy_and_distribute_z_ray_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
      collect_xy_and_distribute_z_ray_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

      // Perform the second FFT
      if (is_complex) {
        fft_gpu_2d_local_device(false,
                                (const int[2]){npts_global[0], npts_global[1]},
                                fft_sizes_rs[2], false, true, grid_buffer_dev_1,
                                (double complex *)grid_rs, stream);
      } else {
        fft_gpu_2d_local_device(false,
                                (const int[2]){npts_global[0], npts_global[1]},
                                fft_sizes_rs[2], false, true, grid_buffer_dev_1,
                                grid_buffer_dev_2, stream);
        fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                       (double *)grid_rs,
                                       product3(fft_sizes_rs), FFT_STREAM);
      }
    } else if (proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      double complex *dev1, *dev2;
      ensure_driver_buffers(max_size_t(rs_vol, req), &dev1, &dev2);

      if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
           sizeof(double complex)) > 0)
        offloadMemsetAsync(
          dev1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_index((const double complex *)grid_gs, dev1, index_to_ray,
                            number_of_local_gpts, 1.0, false, fft_stream);
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev1, dev2, stream);
      collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                  fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                  comm, stream);
      collect_xy_and_distribute_z_ray_unpack_transposed_device(
          dev2, dev1, redistribution, fft_stream);
      if (is_complex) {
        ray_bw_c2c_2d_device_resident(dev1, dev2, (double complex *)grid_rs,
                                      fft_sizes_rs, npts_global,
                                      fft_sizes_rs[2], sub_comm[1], stream);
      } else {
        ray_bw_c2c_2d_device_resident(dev1, dev2, dev1, fft_sizes_rs,
                                      npts_global, fft_sizes_rs[2], sub_comm[1],
                                      stream);
        fft_gpu_launch_complex_to_real((const double *)dev1, (double *)grid_rs,
                                       rs_vol, FFT_STREAM);
      }
    } else {
      // Ray distribution
      double complex *gb_dev_1, *gb_dev_2;
      ensure_driver_buffers(
          max_size_t(product3(npts_global),
                     product3(fft_sizes_rs)),
          &gb_dev_1, &gb_dev_2);
      /* The ray-local 3D FFT consumes the full global grid; every point not
       * written by the local scatter must be zero, so clearing the full
       * product3(npts_global) input volume is required here. */
      if ((product3(npts_global) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          gb_dev_2,
          0,
          product3(npts_global) * sizeof(double complex),
          (offloadStream_t)stream);
      gpu_scatter_index_device(grid_gs, index_to_ray, gb_dev_2,
                               number_of_local_gpts, stream);

      if (is_complex) {
        fft_gpu_3d_local_device(false, npts_global, 1, false, false, gb_dev_2,
                                grid_rs, stream);
      } else {
        fft_gpu_3d_local_device(false, npts_global, 1, false, false, gb_dev_2,
                                gb_dev_1, stream);
        fft_gpu_launch_complex_to_real(
            (const double *)gb_dev_1, (double *)grid_rs, product3(fft_sizes_rs),
            (offloadStream_t)stream);
      }
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_bw_r");
  const int handle2 =
      fft_timer_start("3d_bw_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                          index_to_ray, number_of_local_gpts, 1.0, false,
                          fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    if (is_complex) {
      fft_gpu_1d_local_device(
          false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_2,
          (double complex *)grid_rs, stream);
    } else {
      fft_gpu_1d_local_device(false, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }

  } else if (proc_grid[0] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                          index_to_ray, number_of_local_gpts, 1.0, false,
                          fft_stream);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT
    if (is_complex) {
      fft_gpu_2d_local_device(false,
                              (const int[2]){npts_global[0], npts_global[1]},
                              fft_sizes_rs[2], false, true, grid_buffer_dev_1,
                              (double complex *)grid_rs, stream);
    } else {
      fft_gpu_2d_local_device(false,
                              (const int[2]){npts_global[0], npts_global[1]},
                              fft_sizes_rs[2], false, true, grid_buffer_dev_1,
                              grid_buffer_dev_2, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }
  } else if (proc_grid[1] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_1,
                          index_to_ray, number_of_local_gpts, 1.0, false,
                          fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    if (is_complex) {
      fft_gpu_1d_local_device(
          false, npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_2,
          (double complex *)grid_rs, stream);
    } else {
      fft_gpu_1d_local_device(false, npts_global[0],
                              (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }

  } else {
    // Ray distribution

    /* The ray-local 3D FFT consumes the full global grid; every point not
     * written by the local scatter must be zero, so clearing the full
     * product3(npts_global) input volume is required here. */
    if ((product3(npts_global) * sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_2,
        0,
        product3(npts_global) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index((const double complex *)grid_gs, grid_buffer_dev_2,
                          index_to_ray, number_of_local_gpts, 1.0, false,
                          fft_stream);

    if (is_complex) {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_rs, stream);
    } else {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_rs, product3(fft_sizes_rs),
                                     FFT_STREAM);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing backward 3D-FFT wrapper (ray). Stages the g-space grid
 *        onto the device, runs the device entry point, and stages the
 *        real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_ray(const double complex *grid_gs, int *index_to_ray,
                       int number_of_local_gpts, double complex *grid_rs,
                       bool is_complex, const int npts_global[3],
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_in =
      number_of_local_gpts > 0 ? (size_t)number_of_local_gpts : 1;
  fft_gpu_ensure_io_buffer_size(
      max_size_t(max_size_t(1, rs_count), gs_in));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  if (number_of_local_gpts > 0)
    offloadMemcpyAsyncHtoD(
        dev_gs, grid_gs, (size_t)number_of_local_gpts * sizeof(double complex),
        (offloadStream_t)stream);
  fft_3d_gpu_bw_ray_device(dev_gs, index_to_ray, number_of_local_gpts, dev_rs,
                           is_complex, npts_global, proc2local_rs,
                           proc2local_ms, proc2local_x_gs, rays_per_process,
                           redistribution, comm, sub_comm, stream);
  if (rs_count > 0) {
    const size_t rs_bytes = is_complex
                                ? (size_t)rs_count * sizeof(double complex)
                                : (size_t)rs_count * sizeof(double);
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs, rs_bytes, (offloadStream_t)stream);
  }
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_ray_device(
    const double complex *restrict grid_gs, int (*index_to_ray_pos)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int (*index_to_ray_z0)[2], int number_of_ray_z0_points,
    double *restrict grid_rs, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream) {
  fft_gpu_driver_lock();
  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);
  if ((fft_lib_use_gpu_driver() && fft_lib_use_mpi()) &&
      fft_gpu_mpi_supported(npts_global, proc_grid, true)) {
    const int handle = fft_timer_start("3d_bw_c2r_r");
    const int handle2 =
        fft_timer_start("3d_bw_c2r_r_%i_%i_%i_%i", npts_global[0],
                        npts_global[1], npts_global[2], cp_mpi_comm_size(comm));

    const int my_process = cp_mpi_comm_rank(comm);

    // Collect the local sizes (for buffer sizes and FFT dimensions)
    int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                           proc2local_rs[my_process][1][1],
                           proc2local_rs[my_process][2][1]};
    int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                           proc2local_ms[my_process][1][1],
                           proc2local_ms[my_process][2][1]};
    int number_of_local_xy_rays = rays_per_process[my_process];

    // We use different data distribution schemes depending on the
    // availability of a distributed FFT library because FFTW requires the
    // data to the different FFTs to be consecutively stored in memory. This
    // is not possible without a distributed FFT library because this would
    // require the implementation of the Guru interface which is not available
    // with all implementations of the FFTW interface
    if (proc_grid[0] > 1 && proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      const int gspace0 = npts_global_gspace[0];
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes_r2c(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      long long src_extent;
      if (fft_sizes_rs[2] == 1)
        src_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
      else
        src_extent =
            (long long)(npts_global[0] - 1) * 2 * gspace0 * fft_sizes_rs[2] +
            (long long)fft_sizes_rs[1] * fft_sizes_rs[2];
      double complex *dev1, *dev2;
      ensure_driver_buffers(
          max_size_t(max_size_t(rs_vol, req), (size_t)((src_extent + 1) / 2)),
          &dev1, &dev2);
      size_t ray_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_pos, number_of_positive_points);
      const size_t z0_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_z0, number_of_ray_z0_points);
      if (z0_src_extent > ray_src_extent)
        ray_src_extent = z0_src_extent;

      if (((size_t)number_of_local_xy_rays *
           (size_t)npts_global[2] * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          dev1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(
          (const double complex *)grid_gs, dev1, index_to_ray_pos,
          number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
          fft_stream);
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev1, dev2, stream);
      collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                  fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                  comm, stream);
      collect_xy_and_distribute_z_ray_unpack_transposed_device(
          dev2, dev1, redistribution, fft_stream);
      ray_bw_c2r_2d_device_resident(
          dev1, dev2, (double complex *)grid_rs, fft_sizes_rs, npts_global,
          npts_global_gspace, fft_sizes_rs[2], sub_comm[1], stream);
    } else if (proc_grid[0] > 1) {
      double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
      double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
      void *fft_stream = stream;
      size_t ray_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_pos, number_of_positive_points);
      const size_t z0_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_z0, number_of_ray_z0_points);
      if (z0_src_extent > ray_src_extent)
        ray_src_extent = z0_src_extent;

      if (((size_t)number_of_local_xy_rays *
           (size_t)npts_global[2] * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          grid_buffer_dev_1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(
          (const double complex *)grid_gs, grid_buffer_dev_1, index_to_ray_pos,
          number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
          fft_stream);
      // Perform the first FFT (xy_d,z) -> (z,xy_d)
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Perform transpose (z,xy_d) -> (z_d,x,y)
      collect_xy_and_distribute_z_ray_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
      collect_xy_and_distribute_z_ray_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

      // second FFT (z_d,x,y) -> (y,z_d,x)
      fft_gpu_1d_local_device(
          false, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], false,
          true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2],
          grid_buffer_dev_1, grid_buffer_dev_2, stream);
      // third FFT (y,z_d,x) -> (x,y,z_d)
      fft_gpu_1d_c2r_local_device(
          npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], false, true,
          npts_global[0] / 2 + 1, (size_t)npts_global[1] * fft_sizes_ms[2],
          grid_buffer_dev_2, (double *)grid_rs, stream);

    } else if (proc_grid[1] > 1) {
      void *fft_stream = stream;
      const size_t rs_vol = product3(fft_sizes_rs);
      const int gspace0 = npts_global_gspace[0];
      int l0, l0s, l1, l1s;
      const size_t req = (size_t)fft_gpu_mpi_2d_distributed_sizes_r2c(
          (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
          sub_comm[1], &l0, &l0s, &l1, &l1s);
      long long src_extent;
      if (fft_sizes_rs[2] == 1)
        src_extent =
            (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
      else
        src_extent =
            (long long)(npts_global[0] - 1) * 2 * gspace0 * fft_sizes_rs[2] +
            (long long)fft_sizes_rs[1] * fft_sizes_rs[2];
      double complex *dev1, *dev2;
      ensure_driver_buffers(
          max_size_t(max_size_t(rs_vol, req), (size_t)((src_extent + 1) / 2)),
          &dev1, &dev2);
      size_t ray_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_pos, number_of_positive_points);
      const size_t z0_src_extent = gpu_index_pairs_source_extent(
          index_to_ray_z0, number_of_ray_z0_points);
      if (z0_src_extent > ray_src_extent)
        ray_src_extent = z0_src_extent;

      if (((size_t)number_of_local_xy_rays *
           (size_t)npts_global[2] * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          dev1,
          0,
          (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
              sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs_multi(
          (const double complex *)grid_gs, dev1, index_to_ray_pos,
          number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
          fft_stream);
      fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                              false, false, npts_global[2], npts_global[2],
                              dev1, dev2, stream);
      collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                  fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                  comm, stream);
      collect_xy_and_distribute_z_ray_unpack_transposed_device(
          dev2, dev1, redistribution, fft_stream);
      ray_bw_c2r_2d_device_resident(
          dev1, dev2, (double complex *)grid_rs, fft_sizes_rs, npts_global,
          npts_global_gspace, fft_sizes_rs[2], sub_comm[1], stream);
    } else {
      const size_t ray_src_extent = max_size_t(
          gpu_index_pairs_source_extent(index_to_ray_pos,
                                        number_of_positive_points),
          gpu_index_pairs_source_extent(index_to_ray_z0,
                                        number_of_ray_z0_points));
      double complex *gb_dev_1, *gb_dev_2;
      ensure_driver_buffers(
          max_size_t(ray_src_extent, product3(npts_global_gspace)),
          &gb_dev_1, &gb_dev_2);

      if ((product3(npts_global_gspace) * sizeof(double complex)) > 0)
        offloadMemsetAsync(
          gb_dev_2,
          0,
          product3(npts_global_gspace) * sizeof(double complex),
          (offloadStream_t)stream);
      reorder_scatter_pairs_multi(
          (const double complex *)grid_gs, gb_dev_2, index_to_ray_pos,
          number_of_positive_conj, true,
          index_to_ray_pos + number_of_positive_conj,
          number_of_positive_points - number_of_positive_conj, false,
          index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, stream);
      // second FFT (z_d,x,y) -> (y,z_d,x)
      fft_gpu_2d_local_device(
          false, (const int[2]){npts_global[1], npts_global[2]},
          npts_global_gspace[0], false, false, gb_dev_2, gb_dev_1, stream);
      // third FFT (y,z_d,x) -> (x,y,z_d)
      fft_gpu_1d_c2r_local_device(
          npts_global[0], (size_t)npts_global[1] * npts_global[2], true, true,
          (size_t)npts_global[1] * npts_global[2], (size_t)npts_global[1] * npts_global[2],
          gb_dev_1, (double *)grid_rs, stream);
    }

    fft_stop_timer(handle2);
    fft_stop_timer(handle);

    fft_gpu_driver_unlock();
    return;
  }

  const int handle = fft_timer_start("3d_bw_c2r_r");
  const int handle2 =
      fft_timer_start("3d_bw_c2r_r_%i_%i_%i_%i", npts_global[0], npts_global[1],
                      npts_global[2], cp_mpi_comm_size(comm));

  const int my_process = cp_mpi_comm_rank(comm);

  double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
  double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
  void *fft_stream = stream;

  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
  int fft_sizes_ms[3] = {proc2local_ms[my_process][0][1],
                         proc2local_ms[my_process][1][1],
                         proc2local_ms[my_process][2][1]};
  int number_of_local_xy_rays = rays_per_process[my_process];

  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  size_t ray_src_extent = gpu_index_pairs_source_extent(
      index_to_ray_pos, number_of_positive_points);
  const size_t z0_src_extent =
      gpu_index_pairs_source_extent(index_to_ray_z0, number_of_ray_z0_points);
  if (z0_src_extent > ray_src_extent)
    ray_src_extent = z0_src_extent;

  // We use different data distribution schemes depending on the
  // availability of a distributed FFT library because FFTW requires the
  // data to the different FFTs to be consecutively stored in memory. This
  // is not possible without a distributed FFT library because this would
  // require the implementation of the Guru interface which is not available
  // with all implementations of the FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        (const double complex *)grid_gs, grid_buffer_dev_1, index_to_ray_pos,
        number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);
    // Unpack the buffer
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_rs, stream);

  } else if (proc_grid[0] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        (const double complex *)grid_gs, grid_buffer_dev_1, index_to_ray_pos,
        number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, fft_stream);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_1d_local_device(
        false, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2], false,
        true, npts_global[1], (size_t)npts_global_gspace[0] * fft_sizes_ms[2],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], (size_t)npts_global[1] * fft_sizes_ms[2], false, true,
        npts_global[0] / 2 + 1, (size_t)npts_global[1] * fft_sizes_ms[2],
        grid_buffer_dev_2, (double *)grid_rs, stream);

  } else if (proc_grid[1] > 1) {

    if (((size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_1,
        0,
        (size_t)number_of_local_xy_rays * (size_t)npts_global[2] *
            sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        (const double complex *)grid_gs, grid_buffer_dev_1, index_to_ray_pos,
        number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm, stream);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            (size_t)fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], (size_t)fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1],
        stream);
    // Unpack the buffer
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], (size_t)fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, (size_t)fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_rs, stream);

  } else {

    if ((product3(npts_global_gspace) *
         sizeof(double complex)) > 0)
      offloadMemsetAsync(
        grid_buffer_dev_2,
        0,
        product3(npts_global_gspace) * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_pairs_multi(
        (const double complex *)grid_gs, grid_buffer_dev_2, index_to_ray_pos,
        number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, fft_stream);

    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_2d_local_device(false,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(npts_global[0], (size_t)npts_global[1] * npts_global[2],
                                true, true, (size_t)npts_global[1] * npts_global[2],
                                (size_t)npts_global[1] * npts_global[2],
                                grid_buffer_dev_1, (double *)grid_rs, stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Host-facing backward C2R 3D-FFT wrapper (ray). Stages the g-space
 *        grid onto the device, runs the device entry point, and stages the
 *        real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_ray(
    const double complex *restrict grid_gs, int (*index_to_ray_pos)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int (*index_to_ray_z0)[2], int number_of_ray_z0_points,
    double *restrict grid_rs, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  fft_gpu_driver_lock();
  const int my_process = cp_mpi_comm_rank(comm);
  const size_t rs_count = (size_t)proc2local_rs[my_process][0][1] *
                          proc2local_rs[my_process][1][1] *
                          proc2local_rs[my_process][2][1];
  const size_t gs_source =
      max_size_t((size_t)gpu_index_pairs_source_extent(index_to_ray_pos,
                                                       number_of_positive_points),
                 (size_t)gpu_index_pairs_source_extent(
                     index_to_ray_z0, number_of_ray_z0_points));
  const size_t gs_alloc = max_size_t(1, gs_source);
  fft_gpu_ensure_io_buffer_size(
      max_size_t(max_size_t(1, rs_count), gs_alloc));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t gs_bytes = (size_t)gs_source * sizeof(double complex);
  if (gs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_gs, grid_gs, gs_bytes,
                           (offloadStream_t)stream);
  fft_3d_gpu_bw_c2r_ray_device(
      dev_gs, index_to_ray_pos, number_of_positive_points,
      number_of_positive_conj, index_to_ray_z0, number_of_ray_z0_points,
      (double *)dev_rs, npts_global, npts_global_gspace, proc2local_rs,
      proc2local_ms, proc2local_x_gs, rays_per_process, redistribution, comm,
      sub_comm, stream);
  if (rs_count > 0)
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs, (size_t)rs_count * sizeof(double),
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
  fft_gpu_driver_unlock();
}

#else // !(__OFFLOAD && !__NO_OFFLOAD_FFT)

/* The distributed GPU FFT driver is not available without offload support.
 * These stubs keep fft_grid_layout.c linkable; they are never called because
 * fft_lib_use_gpu_driver() is false in such builds. Parameters are explicitly
 * marked unused to stay warning-free without compiler-specific pragmas. */
/*******************************************************************************
 * \brief Register the blocked 3D GPU FFT plans.
 ******************************************************************************/
void fft_register_3d_gpu_blocked(const int npts_global[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int (*proc2local_gs)[3][2], cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]) {
  (void)npts_global;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Register the blocked 3D GPU R2C FFT plans.
 ******************************************************************************/
void fft_register_3d_gpu_r2c_blocked(const int npts_global[3],
                                     const int npts_global_gspace[3],
                                     int (*proc2local_rs)[3][2],
                                     int (*proc2local_ms)[3][2],
                                     int (*proc2local_gs)[3][2],
                                     cp_mpi_comm_t comm,
                                     const cp_mpi_comm_t sub_comm[2]) {
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Register the ray-layout 3D GPU FFT plans.
 ******************************************************************************/
void fft_register_3d_gpu_ray(const int npts_global[3],
                             int (*proc2local_rs)[3][2],
                             int (*proc2local_ms)[3][2], int *rays_per_process,
                             cp_mpi_comm_t comm,
                             const cp_mpi_comm_t sub_comm[2]) {
  (void)npts_global;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)rays_per_process;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Register the ray-layout 3D GPU R2C FFT plans.
 ******************************************************************************/
void fft_register_3d_gpu_r2c_ray(const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int *rays_per_process, cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]) {
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)rays_per_process;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Forward blocked 3D GPU FFT.
 ******************************************************************************/
void fft_3d_gpu_fw_blocked(
    const double complex *grid_rs, bool is_complex, double complex *grid_gs,
    int *index_to_cart, const int npts_gs_local, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_rs;
  (void)is_complex;
  (void)grid_gs;
  (void)index_to_cart;
  (void)npts_gs_local;
  (void)npts_global;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)proc2local_x_gs;
  (void)proc2local_y_gs;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Forward blocked 3D GPU R2C FFT.
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_blocked(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_rs;
  (void)grid_gs;
  (void)index_to_cart_pos;
  (void)index_to_cart_neg;
  (void)number_of_positive_points;
  (void)number_of_negative_points;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)proc2local_x_gs;
  (void)proc2local_y_gs;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Backward blocked 3D GPU FFT.
 ******************************************************************************/
void fft_3d_gpu_bw_blocked(
    const double complex *grid_gs, int *index_to_cart, int number_of_local_gpts,
    double complex *grid_rs, bool is_complex, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_gs;
  (void)index_to_cart;
  (void)number_of_local_gpts;
  (void)grid_rs;
  (void)is_complex;
  (void)npts_global;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)proc2local_x_gs;
  (void)proc2local_y_gs;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Backward blocked 3D GPU C2R FFT.
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_blocked(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_local_gpts, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_gs;
  (void)index_to_cart_pos;
  (void)number_of_local_gpts;
  (void)grid_rs;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_gs;
  (void)proc2local_x_gs;
  (void)proc2local_y_gs;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Forward ray-layout 3D GPU FFT.
 ******************************************************************************/
void fft_3d_gpu_fw_ray(const double complex *grid_rs, bool is_complex,
                       double complex *grid_gs, const int npts_gs_local,
                       const int npts_global[3], int *index_to_cart,
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_rs;
  (void)is_complex;
  (void)grid_gs;
  (void)npts_gs_local;
  (void)npts_global;
  (void)index_to_cart;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_x_gs;
  (void)rays_per_process;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Forward ray-layout 3D GPU R2C FFT.
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_ray(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_rs;
  (void)grid_gs;
  (void)index_to_ray_pos;
  (void)index_to_ray_neg;
  (void)number_of_positive_points;
  (void)number_of_positive_conj;
  (void)number_of_negative_points;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_x_gs;
  (void)rays_per_process;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Backward ray-layout 3D GPU FFT.
 ******************************************************************************/
void fft_3d_gpu_bw_ray(const double complex *grid_gs, int *index_to_g,
                       int number_of_local_gpts, double complex *grid_rs,
                       bool is_complex, const int npts_global[3],
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_gs;
  (void)index_to_g;
  (void)number_of_local_gpts;
  (void)grid_rs;
  (void)is_complex;
  (void)npts_global;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_x_gs;
  (void)rays_per_process;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}
/*******************************************************************************
 * \brief Backward ray-layout 3D GPU C2R FFT.
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_ray(
    const double complex *restrict grid_gs, int (*index_to_ray_pos)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int (*index_to_ray_z0)[2], int number_of_ray_z0_points,
    double *restrict grid_rs, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  (void)grid_gs;
  (void)index_to_ray_pos;
  (void)number_of_positive_points;
  (void)number_of_positive_conj;
  (void)index_to_ray_z0;
  (void)number_of_ray_z0_points;
  (void)grid_rs;
  (void)npts_global;
  (void)npts_global_gspace;
  (void)proc2local_rs;
  (void)proc2local_ms;
  (void)proc2local_x_gs;
  (void)rays_per_process;
  (void)redistribution;
  (void)comm;
  (void)sub_comm;
}

#endif

// EOF
