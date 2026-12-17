/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_redistribution.h"
#include "../mpiwrap/cp_mpi.h"
#include "fft_lib.h"
#include "fft_timer.h"
#include "fft_utils.h"
#include "gpu/fft_gpu.h"
#if defined(__OFFLOAD_CUDA) || defined(__OFFLOAD_HIP)
#include "../offload/offload_library.h"
#include "../offload/offload_runtime.h"
#include "gpu/fft_gpu_kernels.h"
#endif

#include "../base/cp_assert.h"
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int fft_redistribution_checked_int(const size_t value) {
  cp_assert(value <= (size_t)INT_MAX &&
            "Redistribution count, offset, or extent exceeds int range");
  return (int)value;
}

/*******************************************************************************
 * \brief Cleanup the redistribution type
 * \author Frederick Stein
 ******************************************************************************/
void cleanup_redistribution(fft_redistribution_t *redistribution) {
  const int fft_timer_handle = fft_timer_start("cleanup_redistr");

  free(redistribution->displacements_xy_x);
  free(redistribution->displacements_xy_y);
  free(redistribution->counts_xy_x);
  free(redistribution->counts_xy_y);
  free(redistribution->displacements_yz_y);
  free(redistribution->displacements_yz_z);
  free(redistribution->counts_yz_y);
  free(redistribution->counts_yz_z);
  free(redistribution->counts_yz_ray_y);
  free(redistribution->counts_yz_ray_z);
  free(redistribution->displacements_yz_ray_y);
  free(redistribution->displacements_yz_ray_z);
  /* The ray maps below are uploaded to the GPU index-map cache.  Drop only
   * their cached device copies before freeing the host arrays, otherwise a
   * later allocation at the same address and length could receive a stale map
   * or unrelated grids would lose their cached maps. */
  if (redistribution->xy_to_proc_ray_y != NULL) {
    const size_t number_of_xy =
        (size_t)imax(redistribution->my_size_x_gs, 0) *
        (size_t)imax(redistribution->npts_global_gspace[1], 0);
    fft_gpu_map_cache_invalidate_range(redistribution->xy_to_proc_ray_y,
                                       number_of_xy);
  }
  if (redistribution->xy_to_proc_ray_z != NULL)
    fft_gpu_map_cache_invalidate_range(
        (const int *)redistribution->xy_to_proc_ray_z,
        3 * (size_t)imax(redistribution->rays_z, 0));
  if (redistribution->ray_xy_segments != NULL)
    fft_gpu_map_cache_invalidate_range(
        redistribution->ray_xy_segments,
        3 * (size_t)imax(redistribution->ray_xy_segments_count, 0));
  free(redistribution->xy_to_proc_ray_y);
  free(redistribution->xy_to_proc_ray_z);
  free(redistribution->ray_xy_segments);
  redistribution->xy_to_proc_ray_y = NULL;
  redistribution->xy_to_proc_ray_z = NULL;
  redistribution->ray_xy_segments = NULL;
  redistribution->ray_xy_segments_count = 0;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Prepare the redistribution steps
 * \author Frederick Stein
 ******************************************************************************/
void prepare_redistribution(
    fft_redistribution_t *redistribution, const int npts_global_gspace[3],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_rs)[2], int (*proc2local_y_gs)[2],
    int (*proc2local_z_rs)[2], int *rays_per_process, int (*ray_to_xy)[2],
    const cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]) {
  const int fft_timer_handle = fft_timer_start("prepare_redistr");

  cp_assert(redistribution != NULL);

  cleanup_redistribution(redistribution);

  const int process_grid[2] = {cp_mpi_comm_size(sub_comm[0]),
                               cp_mpi_comm_size(sub_comm[1])};
  memcpy(redistribution->process_grid, process_grid, 2 * sizeof(int));
  const int process_coords[2] = {cp_mpi_comm_rank(sub_comm[0]),
                                 cp_mpi_comm_rank(sub_comm[1])};
  redistribution->my_size_x_gs = proc2local_x_gs[process_coords[1]][1];
  redistribution->my_size_y_rs = proc2local_y_rs[process_coords[1]][1];
  redistribution->my_size_y_gs = proc2local_y_gs[process_coords[0]][1];
  redistribution->my_size_z_rs = proc2local_z_rs[process_coords[0]][1];

  // Copy the general information on the data
  memcpy(redistribution->npts_global_gspace, npts_global_gspace,
         3 * sizeof(int));

  // Setup the redistribution between x and y being local
  redistribution->displacements_xy_x = calloc(process_grid[1], sizeof(int));
  redistribution->displacements_xy_y = calloc(process_grid[1], sizeof(int));
  redistribution->counts_xy_x = calloc(process_grid[1], sizeof(int));
  redistribution->counts_xy_y = calloc(process_grid[1], sizeof(int));
  size_t send_offset = 0;
  size_t recv_offset = 0;
  for (int process = 0; process < process_grid[1]; process++) {
    // Setup arrays
    redistribution->displacements_xy_x[process] =
        fft_redistribution_checked_int(send_offset);
    redistribution->displacements_xy_y[process] =
        fft_redistribution_checked_int(recv_offset);
    const size_t current_send_count =
        (size_t)proc2local_x_gs[process][1] *
        (size_t)redistribution->my_size_y_rs *
        (size_t)redistribution->my_size_z_rs;
    redistribution->counts_xy_x[process] =
        fft_redistribution_checked_int(current_send_count);
    const size_t current_recv_count =
        (size_t)redistribution->my_size_x_gs *
        (size_t)proc2local_y_rs[process][1] *
        (size_t)redistribution->my_size_z_rs;
    redistribution->counts_xy_y[process] =
        fft_redistribution_checked_int(current_recv_count);
    send_offset += current_send_count;
    recv_offset += current_recv_count;
  }
  cp_assert(send_offset == (size_t)npts_global_gspace[0] *
                               (size_t)redistribution->my_size_y_rs *
                               (size_t)redistribution->my_size_z_rs);
  cp_assert(recv_offset == (size_t)redistribution->my_size_x_gs *
                               (size_t)npts_global_gspace[1] *
                               (size_t)redistribution->my_size_z_rs);

  // yz redistribution non-transposed
  redistribution->displacements_yz_y = calloc(process_grid[0], sizeof(int));
  redistribution->displacements_yz_z = calloc(process_grid[0], sizeof(int));
  redistribution->counts_yz_y = calloc(process_grid[0], sizeof(int));
  redistribution->counts_yz_z = calloc(process_grid[0], sizeof(int));

  send_offset = 0;
  recv_offset = 0;
  for (int process = 0; process < process_grid[0]; process++) {
    // Setup arrays
    redistribution->displacements_yz_y[process] =
        fft_redistribution_checked_int(send_offset);
    redistribution->displacements_yz_z[process] =
        fft_redistribution_checked_int(recv_offset);
    const size_t current_send_count =
        (size_t)redistribution->my_size_x_gs *
        (size_t)proc2local_y_gs[process][1] *
        (size_t)redistribution->my_size_z_rs;
    redistribution->counts_yz_y[process] =
        fft_redistribution_checked_int(current_send_count);
    send_offset += current_send_count;
    const size_t current_recv_count =
        (size_t)redistribution->my_size_x_gs *
        (size_t)redistribution->my_size_y_gs *
        (size_t)proc2local_z_rs[process][1];
    redistribution->counts_yz_z[process] =
        fft_redistribution_checked_int(current_recv_count);
    recv_offset += current_recv_count;
  }
  cp_assert(send_offset == (size_t)redistribution->my_size_x_gs *
                               (size_t)npts_global_gspace[1] *
                               (size_t)redistribution->my_size_z_rs);
  cp_assert(recv_offset == (size_t)redistribution->my_size_x_gs *
                               (size_t)redistribution->my_size_y_gs *
                               (size_t)npts_global_gspace[2]);

  // Prepare Ray-based distribution
  if (rays_per_process != NULL && ray_to_xy != NULL) {
    const int number_of_processes = cp_mpi_comm_size(comm);
    const int my_process = cp_mpi_comm_rank(comm);
    int (*my_bounds)[2] = proc2local_ms[my_process];
    const int my_number_of_rays = rays_per_process[my_process];
    int (*my_rays)[2] = ray_to_xy;
    for (int process = 0; process < my_process; process++)
      my_rays += rays_per_process[process];

    // Allocate buffers
    redistribution->counts_yz_ray_y = calloc(number_of_processes, sizeof(int));
    redistribution->counts_yz_ray_z = calloc(number_of_processes, sizeof(int));
    redistribution->displacements_yz_ray_y =
        calloc(number_of_processes, sizeof(int));
    redistribution->displacements_yz_ray_z =
        calloc(number_of_processes, sizeof(int));
    redistribution->xy_to_proc_ray_y =
        calloc((size_t)my_bounds[0][1] * (size_t)my_bounds[1][1],
               sizeof(int));
    redistribution->rays_z = fft_redistribution_checked_int(
        (size_t)my_number_of_rays * (size_t)cp_mpi_comm_size(sub_comm[0]));
    redistribution->xy_to_proc_ray_z =
        calloc(redistribution->rays_z, sizeof(int[3]));
    for (int process_shift = 0; process_shift < number_of_processes;
         process_shift++) {
      const int send_process =
          modulo(my_process + process_shift, number_of_processes);
      const int recv_process =
          modulo(my_process - process_shift, number_of_processes);

      int (*proc2local_recv)[2] = proc2local_ms[recv_process];

      // Determine the number of rays to receive from the given process
      int number_of_rays_to_recv = 0;
#pragma omp parallel for default(none)                                         \
    shared(my_number_of_rays, my_rays, proc2local_recv)                        \
    reduction(+ : number_of_rays_to_recv)
      for (int ray = 0; ray < my_number_of_rays; ray++) {
        const int index_x = my_rays[ray][0];
        if (index_x >= proc2local_recv[0][0] &&
            index_x <= proc2local_recv[0][0] + proc2local_recv[0][1] - 1) {
          number_of_rays_to_recv++;
        }
      }
      redistribution->counts_yz_ray_z[recv_process] =
          fft_redistribution_checked_int((size_t)number_of_rays_to_recv *
                                         (size_t)proc2local_recv[2][1]);

      // Determine the number of rays to send to the given process
      const int number_of_rays_send = rays_per_process[send_process];
      int (*send_rays)[2] = ray_to_xy;
      for (int process = 0; process < send_process; process++)
        send_rays += rays_per_process[process];
      int number_of_rays_to_send = 0;
      for (int ray = 0; ray < number_of_rays_send; ray++) {
        const int index_x = send_rays[ray][0];
        if (index_x >= my_bounds[0][0] &&
            index_x <= my_bounds[0][0] + my_bounds[0][1] - 1) {
          number_of_rays_to_send++;
        }
      }
      redistribution->counts_yz_ray_y[send_process] =
          fft_redistribution_checked_int((size_t)number_of_rays_to_send *
                                         (size_t)my_bounds[2][1]);
    }
    for (int process = 1; process < number_of_processes; process++) {
      redistribution->displacements_yz_ray_y[process] =
          fft_redistribution_checked_int(
              (size_t)redistribution->displacements_yz_ray_y[process - 1] +
              (size_t)redistribution->counts_yz_ray_y[process - 1]);
      redistribution->displacements_yz_ray_z[process] =
          fft_redistribution_checked_int(
              (size_t)redistribution->displacements_yz_ray_z[process - 1] +
              (size_t)redistribution->counts_yz_ray_z[process - 1]);
    }
    int ray_position = 0;
    for (int process = 0; process < number_of_processes; process++) {
      int (*proc2local_recv)[2] = proc2local_ms[process];

      // Unpack the received data
      int recv_ray = 0;
      for (int ray = 0; ray < my_number_of_rays; ray++) {
        const int index_x = my_rays[ray][0];
        if (index_x >= proc2local_recv[0][0] &&
            index_x <= proc2local_recv[0][0] + proc2local_recv[0][1] - 1) {
          redistribution->xy_to_proc_ray_z[ray_position][0] =
              fft_redistribution_checked_int((size_t)ray *
                                                 (size_t)npts_global_gspace[2] +
                                             (size_t)proc2local_recv[2][0]);
          redistribution->xy_to_proc_ray_z[ray_position][1] =
              fft_redistribution_checked_int(
                  (size_t)redistribution->displacements_yz_ray_z[process] +
                  (size_t)recv_ray * (size_t)proc2local_recv[2][1]);
          redistribution->xy_to_proc_ray_z[ray_position][2] =
              proc2local_recv[2][1];
          ray_position++;
          recv_ray++;
        }
      }
    }
    cp_assert(ray_position == redistribution->rays_z);

    for (int process = 0; process < number_of_processes; process++) {
      // Determine the number of rays to send to the given process
      const int number_of_rays_send = rays_per_process[process];
      int (*send_rays)[2] = ray_to_xy;
      for (int preceding_process = 0; preceding_process < process;
           preceding_process++)
        send_rays += rays_per_process[preceding_process];
      int number_of_rays_to_send = 0;
      for (int ray = 0; ray < number_of_rays_send; ray++) {
        const int index_x = send_rays[ray][0];
        if (index_x >= my_bounds[0][0] &&
            index_x <= my_bounds[0][0] + my_bounds[0][1] - 1) {
          number_of_rays_to_send++;
        }
      }
      redistribution->counts_yz_ray_y[process] =
          fft_redistribution_checked_int((size_t)number_of_rays_to_send *
                                         (size_t)my_bounds[2][1]);
      // Determine the index map for the xy-pairs
      int ray_position = 0;
      for (int ray = 0; ray < number_of_rays_send; ray++) {
        const int index_x = send_rays[ray][0];
        const int index_y = send_rays[ray][1];
        if (index_x >= my_bounds[0][0] &&
            index_x <= my_bounds[0][0] + my_bounds[0][1] - 1) {
          // An empty local z slab carries no rays; avoid dividing by zero in
          // that degenerate fallback layout.
          const int previous_rays =
              my_bounds[2][1] > 0
                  ? redistribution->displacements_yz_ray_y[process] /
                        my_bounds[2][1]
                  : 0;
          for (int index_z = 0; index_z < my_bounds[2][1]; index_z++) {
            redistribution->xy_to_proc_ray_y[(size_t)(index_x -
                                                       my_bounds[0][0]) *
                                                 (size_t)my_bounds[1][1] +
                                             (size_t)index_y] =
                previous_rays + ray_position;
          }
          ray_position++;
        }
      }
      cp_assert((size_t)ray_position * (size_t)my_bounds[2][1] ==
                (size_t)redistribution->counts_yz_ray_y[process]);
    }

    const size_t number_of_xy =
        (size_t)redistribution->my_size_x_gs *
        (size_t)redistribution->npts_global_gspace[1];
    redistribution->ray_xy_segments_count =
        fft_redistribution_checked_int(number_of_xy);
    redistribution->ray_xy_segments =
        malloc(number_of_xy * 3 * sizeof(int));
    cp_assert(redistribution->ray_xy_segments != NULL);
    for (size_t xy = 0; xy < number_of_xy; xy++) {
      redistribution->ray_xy_segments[3 * xy] =
          fft_redistribution_checked_int((size_t)xy *
                                         (size_t)redistribution->my_size_z_rs);
      redistribution->ray_xy_segments[3 * xy + 1] =
          fft_redistribution_checked_int(
              (size_t)redistribution->xy_to_proc_ray_y[xy] *
              (size_t)redistribution->my_size_z_rs);
      redistribution->ray_xy_segments[3 * xy + 2] =
          redistribution->my_size_z_rs;
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs the packing of (y_d,z_D,x)->(y,z_D,x_d).
 * \author Frederick Stein
 ******************************************************************************/
void collect_y_and_distribute_x_blocked_pack(
    double complex *restrict grid, double complex *restrict grid_packed,
    const fft_redistribution_t *redistribution, int (*proc2local_x_ms)[2]) {
  const int handle = fft_timer_start("coll_y_dist_x_b_pack");
  const int number_of_processes = redistribution->process_grid[1];

  // Reorder the input data to enable MPI_alltoall
  const size_t number_of_yz_pairs = (size_t)redistribution->my_size_y_rs *
                                    (size_t)redistribution->my_size_z_rs;
#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    const int current_send_size_0 = proc2local_x_ms[process][1];
    double complex *send_buffer =
        grid_packed + redistribution->displacements_xy_x[process];
    const double complex *grid_ptr = grid + proc2local_x_ms[process][0];
    for (size_t index_yz = 0; index_yz < number_of_yz_pairs; index_yz++) {
      memcpy(send_buffer + index_yz * current_send_size_0,
             grid_ptr + index_yz * redistribution->npts_global_gspace[0],
             current_send_size_0 * sizeof(double complex));
    }
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the communication (y_d,z_D,x)->(y,z_D,x_d).
 * \author Frederick Stein
 ******************************************************************************/
void collect_y_and_distribute_x_blocked_comm(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_y_dist_x_b_comm");
  cp_mpi_alltoallv_double_complex(grid, redistribution->counts_xy_x,
                                  redistribution->displacements_xy_x,
                                  transposed, redistribution->counts_xy_y,
                                  redistribution->displacements_xy_y, comm);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the communication of the transposition of (y,z_d,x_d) ->
 *(y_d,z_d,x). \author Frederick Stein
 ******************************************************************************/
void collect_x_and_distribute_y_blocked_comm(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_x_dist_y_b_comm");

  cp_mpi_alltoallv_double_complex(grid, redistribution->counts_xy_y,
                                  redistribution->displacements_xy_y,
                                  transposed, redistribution->counts_xy_x,
                                  redistribution->displacements_xy_x, comm);

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the unpacking of the transposition of (y,z_d,x_d) ->
 *(y_d,z_d,x). \author Frederick Stein
 ******************************************************************************/
void collect_x_and_distribute_y_blocked_unpack(
    double complex *restrict grid_packed, double complex *restrict grid,
    const fft_redistribution_t *redistribution, int (*proc2local_x_ms)[2]) {
  const int handle = fft_timer_start("coll_x_dist_y_b_unpack");
  const int number_of_processes = redistribution->process_grid[1];

  const size_t number_of_yz_pairs = (size_t)redistribution->my_size_y_rs *
                                    (size_t)redistribution->my_size_z_rs;

#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    const int current_recv_size_0 = proc2local_x_ms[process][1];
    double complex *transposed_ptr = grid + proc2local_x_ms[process][0];
    const double complex *recv_buffer =
        grid_packed + redistribution->displacements_xy_x[process];
    for (size_t index_yz = 0; index_yz < number_of_yz_pairs; index_yz++) {
      memcpy(transposed_ptr + index_yz * redistribution->npts_global_gspace[0],
             recv_buffer + index_yz * current_recv_size_0,
             current_recv_size_0 * sizeof(double complex));
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the packing to a transposition of the kind
 *(x_d,y,z_D)->(z,x_D,y_D). \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_transpose_pack(
    double complex *restrict grid, double complex *restrict grid_packed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2]) {
  const int handle = fft_timer_start("coll_z_dist_y_bt_pack");
  const int number_of_processes = redistribution->process_grid[0];

  memset(grid_packed, 0,
         (size_t)redistribution->my_size_x_gs *
             (size_t)redistribution->npts_global_gspace[1] *
             (size_t)redistribution->my_size_z_rs * sizeof(double complex));

#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    // Setup arrays
    const int send_size_1 = proc2local_y_gs[process][1];
    double complex *send_buffer =
        grid_packed + redistribution->displacements_yz_y[process];
    double complex *grid_ptr =
        grid + (size_t)proc2local_y_gs[process][0] *
                   (size_t)redistribution->my_size_z_rs;
    // Use an explicit loop because we need all values in x-direction but not
    // all in y-direction
    for (int index_x = 0; index_x < redistribution->my_size_x_gs; index_x++) {
      transpose_local_complex(
          grid_ptr + (size_t)index_x *
                         (size_t)redistribution->npts_global_gspace[1] *
                         (size_t)redistribution->my_size_z_rs,
          send_buffer + (size_t)index_x * (size_t)send_size_1,
          redistribution->my_size_z_rs, send_size_1,
          redistribution->my_size_z_rs,
          (size_t)send_size_1 * (size_t)redistribution->my_size_x_gs);
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the unpacking to transposition of the kind
 *(z,x_d,y_d)->(x_d,y,z_d). \author Frederick Stein
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_transpose_unpack(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2]) {
  const int handle = fft_timer_start("coll_y_dist_z_bt_unpack");
  const int number_of_processes = redistribution->process_grid[0];

#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    const int recv_size_1 = proc2local_y_gs[process][1];
    double complex *transposed_ptr =
        transposed + (size_t)proc2local_y_gs[process][0] *
                         (size_t)redistribution->my_size_z_rs;
    double complex *recv_buffer =
        grid + redistribution->displacements_yz_y[process];
    for (int index_x = 0; index_x < redistribution->my_size_x_gs; index_x++) {
      transpose_local_complex(
          recv_buffer + (size_t)index_x * (size_t)recv_size_1,
          transposed_ptr + (size_t)index_x *
                               (size_t)redistribution->npts_global_gspace[1] *
                               (size_t)redistribution->my_size_z_rs,
          recv_size_1, redistribution->my_size_z_rs,
          (size_t)redistribution->my_size_x_gs * (size_t)recv_size_1,
          redistribution->my_size_z_rs);
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the packing to a redistribution of (z_d,x_d,y)->(z,x_d,y_d).
 * \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_pack(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2]) {
  const int handle = fft_timer_start("coll_z_dist_y_b_pack");
  const int number_of_processes = redistribution->process_grid[0];

  memset(transposed, 0,
         (size_t)redistribution->my_size_x_gs *
             (size_t)redistribution->npts_global_gspace[1] *
             (size_t)redistribution->my_size_z_rs * sizeof(double complex));

#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    const double complex *grid_ptr = grid + proc2local_y_gs[process][0];
    double complex *send_buffer =
        transposed + redistribution->displacements_yz_y[process];
    const size_t number_of_xz_pairs =
        (size_t)redistribution->my_size_x_gs *
        (size_t)redistribution->my_size_z_rs;
    for (size_t index_xz = 0; index_xz < number_of_xz_pairs; index_xz++) {
      memcpy(send_buffer +
                 index_xz * (size_t)proc2local_y_gs[process][1],
             grid_ptr +
                 index_xz * (size_t)redistribution->npts_global_gspace[1],
             (size_t)proc2local_y_gs[process][1] * sizeof(double complex));
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs the communication to a redistribution of
 *(z_d,x_d,y)->(z,x_d,y_d). \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_comm(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_z_dist_y_b_comm");

  // Use collective MPI communication
  cp_mpi_alltoallv_double_complex(grid, redistribution->counts_yz_y,
                                  redistribution->displacements_yz_y,
                                  transposed, redistribution->counts_yz_z,
                                  redistribution->displacements_yz_z, comm);

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution of (z,x_d,y_d)->(z_d,x_d,y).
 * \author Frederick Stein
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_comm(
    double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_y_dist_z_b_comm");

  // Use collective MPI communication
  cp_mpi_alltoallv_double_complex(grid, redistribution->counts_yz_z,
                                  redistribution->displacements_yz_z,
                                  transposed, redistribution->counts_yz_y,
                                  redistribution->displacements_yz_y, comm);

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution of (z,x_d,y_d)->(z_d,x_d,y).
 * \author Frederick Stein
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_unpack(
    double complex *restrict grid_packed, double complex *restrict grid,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2]) {
  const int handle = fft_timer_start("coll_y_dist_z_b");
  const int number_of_processes = redistribution->process_grid[0];

  const size_t number_of_xz_pairs = (size_t)redistribution->my_size_x_gs *
                                    (size_t)redistribution->my_size_z_rs;
#pragma omp parallel for
  for (int process = 0; process < number_of_processes; process++) {
    const int recv_size_1 = proc2local_y_gs[process][1];
    double complex *transp = grid + proc2local_y_gs[process][0];
    const double complex *received_data =
        grid_packed + redistribution->displacements_yz_y[process];
    for (size_t index_xz = 0; index_xz < number_of_xz_pairs; index_xz++) {
      memcpy(transp +
                 index_xz * (size_t)redistribution->npts_global_gspace[1],
             received_data + index_xz * (size_t)recv_size_1,
             (size_t)recv_size_1 * sizeof(double complex));
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_pack(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_z_dist_xy_r_pack");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#pragma omp parallel for
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
#pragma omp simd
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      send_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                      (size_t)redistribution->my_size_z_rs +
                  (size_t)index_z] =
          grid[(size_t)index_z * (size_t)redistribution->my_size_x_gs *
                   (size_t)redistribution->npts_global_gspace[1] +
               xy_pair];
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_comm(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_z_dist_xy_r_comm");

  cp_mpi_alltoallv_double_complex(send_buffer, redistribution->counts_yz_ray_y,
                                  redistribution->displacements_yz_ray_y,
                                  recv_buffer, redistribution->counts_yz_ray_z,
                                  redistribution->displacements_yz_ray_z, comm);

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_unpack(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_z_dist_xy_r_unpack");

#pragma omp parallel for
  for (int ray_position = 0; ray_position < redistribution->rays_z;
       ray_position++) {
    memcpy(transposed + redistribution->xy_to_proc_ray_z[ray_position][0],
           recv_buffer + redistribution->xy_to_proc_ray_z[ray_position][1],
           redistribution->xy_to_proc_ray_z[ray_position][2] *
               sizeof(double complex));
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_pack(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_xy_dist_z_r_pack");

#pragma omp parallel for
  for (int ray_position = 0; ray_position < redistribution->rays_z;
       ray_position++) {
    memcpy(send_buffer + redistribution->xy_to_proc_ray_z[ray_position][1],
           grid + redistribution->xy_to_proc_ray_z[ray_position][0],
           redistribution->xy_to_proc_ray_z[ray_position][2] *
               sizeof(double complex));
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_comm(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm) {
  const int handle = fft_timer_start("coll_xy_dist_z_r_comm");

  cp_mpi_alltoallv_double_complex(send_buffer, redistribution->counts_yz_ray_z,
                                  redistribution->displacements_yz_ray_z,
                                  recv_buffer, redistribution->counts_yz_ray_y,
                                  redistribution->displacements_yz_ray_y, comm);

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_unpack(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_xy_dist_z_r_unpack");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#pragma omp parallel for
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
#pragma omp simd
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      transposed[(size_t)index_z * (size_t)redistribution->my_size_x_gs *
                     (size_t)redistribution->npts_global_gspace[1] +
                 xy_pair] =
          recv_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                          (size_t)redistribution->my_size_z_rs +
                      (size_t)index_z];
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_pack_transposed(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_z_dist_xy_rt_pack");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#pragma omp parallel for
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
#pragma omp simd
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      send_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                      (size_t)redistribution->my_size_z_rs +
                  (size_t)index_z] =
          grid[(size_t)index_z +
               xy_pair * (size_t)redistribution->my_size_z_rs];
    }
  }

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a redistribution (z_D, x_D, y) -> (z, xy_D).
 * \author Frederick Stein
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_unpack_transposed(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution) {
  const int handle = fft_timer_start("coll_xy_dist_z_rt_unpack");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#pragma omp parallel for
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
#pragma omp simd
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      transposed[(size_t)index_z +
                 xy_pair * (size_t)redistribution->my_size_z_rs] =
          recv_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                          (size_t)redistribution->my_size_z_rs +
                      (size_t)index_z];
    }
  }

  fft_stop_timer(handle);
}

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
static void
staged_alltoallv(const double complex *send_buffer, const int *send_counts,
                 const int *send_displacements, double complex *recv_buffer,
                 const int *recv_counts, const int *recv_displacements,
                 const int number_of_processes, const cp_mpi_comm_t comm,
                 void *stream_arg) {
  const int fft_timer_handle = fft_timer_start("staged_alltoallv");
  (void)number_of_processes;
#if defined(__USE_GPU_AWARE_MPI)
  if (cp_mpi_use_g2g()) {
    /* GPU-aware MPI: hand the device buffers directly to MPI. */
    cp_mpi_alltoallv_double_complex(send_buffer, send_counts,
                                    send_displacements, recv_buffer,
                                    recv_counts, recv_displacements, comm);
    fft_stop_timer(fft_timer_handle);
    return;
  }
#endif
  /* No GPU-aware MPI (or disabled at runtime): stage the communication through
   * the host buffers owned by the FFT library. This is portable and correct
   * regardless of how many ranks share a device. */
  size_t send_total = 0, recv_total = 0;
  for (int p = 0; p < number_of_processes; p++) {
    const size_t s = (size_t)send_displacements[p] + send_counts[p];
    const size_t r = (size_t)recv_displacements[p] + recv_counts[p];
    if (s > send_total)
      send_total = s;
    if (r > recv_total)
      recv_total = r;
  }
  const size_t need = send_total > recv_total ? send_total : recv_total;
  // Keep valid host buffers even when this rank sends/receives nothing, and
  // skip zero-sized device transfers.
  ensure_host_buffer_size(need > 0 ? need : 1);
  double complex *host_send = get_buffer_1();
  double complex *host_recv = get_buffer_2();
  offloadStream_t stream = (offloadStream_t)stream_arg;
  if (send_total > 0) {
    offloadMemcpyAsyncDtoH(host_send, send_buffer,
                           send_total * sizeof(double complex), stream);
  }
  offloadStreamSynchronize(stream);
  cp_mpi_alltoallv_double_complex(host_send, send_counts, send_displacements,
                                  host_recv, recv_counts, recv_displacements,
                                  comm);
  if (recv_total > 0) {
    offloadMemcpyAsyncHtoD(recv_buffer, host_recv,
                           recv_total * sizeof(double complex), stream);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect y and distribute x blocked comm device.
 ******************************************************************************/
void collect_y_and_distribute_x_blocked_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_y_distr_x_b_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_xy_x,
                   redistribution->displacements_xy_x, recv_buffer,
                   redistribution->counts_xy_y,
                   redistribution->displacements_xy_y,
                   redistribution->process_grid[1], comm, stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect x and distribute y blocked comm device.
 ******************************************************************************/
void collect_x_and_distribute_y_blocked_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_x_distr_y_b_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_xy_y,
                   redistribution->displacements_xy_y, recv_buffer,
                   redistribution->counts_xy_x,
                   redistribution->displacements_xy_x,
                   redistribution->process_grid[1], comm, stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute y blocked comm device.
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_y_b_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_yz_y,
                   redistribution->displacements_yz_y, recv_buffer,
                   redistribution->counts_yz_z,
                   redistribution->displacements_yz_z,
                   redistribution->process_grid[0], comm, stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect y and distribute z blocked comm device.
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_y_distr_z_b_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_yz_z,
                   redistribution->displacements_yz_z, recv_buffer,
                   redistribution->counts_yz_y,
                   redistribution->displacements_yz_y,
                   redistribution->process_grid[0], comm, stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute xy ray comm device.
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_xy_r_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_yz_ray_y,
                   redistribution->displacements_yz_ray_y, recv_buffer,
                   redistribution->counts_yz_ray_z,
                   redistribution->displacements_yz_ray_z,
                   cp_mpi_comm_size(comm), comm, stream);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect xy and distribute z ray comm device.
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_comm_device(
    const double complex *restrict send_buffer,
    double complex *restrict recv_buffer,
    const fft_redistribution_t *redistribution, const cp_mpi_comm_t comm,
    void *stream) {
  const int fft_timer_handle = fft_timer_start("coll_xy_distr_z_r_comm_dev");

  staged_alltoallv(send_buffer, redistribution->counts_yz_ray_z,
                   redistribution->displacements_yz_ray_z, recv_buffer,
                   redistribution->counts_yz_ray_y,
                   redistribution->displacements_yz_ray_y,
                   cp_mpi_comm_size(comm), comm, stream);
  fft_stop_timer(fft_timer_handle);
}

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
#define FFT_STREAM ((offloadStream_t)stream_in)
#define FFT_D2D_MEMCPY2D(dst, dpitch, src, spitch, width, height)              \
  offloadMemcpy2DAsyncDtoD((dst), (dpitch), (src), (spitch), (width),          \
                           (height), FFT_STREAM)
#define FFT_D2D_MEMSET(ptr, val, size)                                         \
  offloadMemsetAsync((ptr), (val), (size), FFT_STREAM)
#else
#define FFT_STREAM NULL
#define FFT_D2D_MEMCPY2D(dst, dpitch, src, spitch, width, height)              \
  do {                                                                         \
    for (size_t _row = 0; _row < (height); _row++) {                           \
      memcpy((char *)(dst) + _row * (dpitch),                                  \
             (const char *)(src) + _row * (spitch), (width));                  \
    }                                                                          \
  } while (0)
#define FFT_D2D_MEMSET memset
#endif

/*******************************************************************************
 * \brief Collect y and distribute x blocked pack device.
 ******************************************************************************/
void collect_y_and_distribute_x_blocked_pack_device(
    const double complex *restrict grid, double complex *restrict grid_packed,
    const fft_redistribution_t *redistribution, int (*proc2local_x_ms)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_y_distr_x_b_pack_dev");

  const int number_of_processes = redistribution->process_grid[1];
  const size_t number_of_yz_pairs = (size_t)redistribution->my_size_y_rs *
                                    (size_t)redistribution->my_size_z_rs;
  const size_t element_size = sizeof(double complex);
  for (int process = 0; process < number_of_processes; process++) {
    const int current_send_size_0 = proc2local_x_ms[process][1];
    double complex *send_buffer =
        grid_packed + redistribution->displacements_xy_x[process];
    const double complex *grid_ptr = grid + proc2local_x_ms[process][0];
    FFT_D2D_MEMCPY2D(
        send_buffer, (size_t)current_send_size_0 * element_size, grid_ptr,
        (size_t)redistribution->npts_global_gspace[0] * element_size,
        (size_t)current_send_size_0 * element_size, number_of_yz_pairs);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect x and distribute y blocked unpack device.
 ******************************************************************************/
void collect_x_and_distribute_y_blocked_unpack_device(
    const double complex *restrict grid_packed, double complex *restrict grid,
    const fft_redistribution_t *redistribution, int (*proc2local_x_ms)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_x_distr_y_b_unpack_dev");

  const int number_of_processes = redistribution->process_grid[1];
  const size_t number_of_yz_pairs = (size_t)redistribution->my_size_y_rs *
                                    (size_t)redistribution->my_size_z_rs;
  const size_t element_size = sizeof(double complex);
  for (int process = 0; process < number_of_processes; process++) {
    const int current_recv_size_0 = proc2local_x_ms[process][1];
    double complex *transposed_ptr = grid + proc2local_x_ms[process][0];
    const double complex *recv_buffer =
        grid_packed + redistribution->displacements_xy_x[process];
    FFT_D2D_MEMCPY2D(
        transposed_ptr,
        (size_t)redistribution->npts_global_gspace[0] * element_size,
        recv_buffer, (size_t)current_recv_size_0 * element_size,
        (size_t)current_recv_size_0 * element_size, number_of_yz_pairs);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute y blocked pack device.
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_pack_device(
    const double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_y_b_pack_dev");

  const int number_of_processes = redistribution->process_grid[0];
  const size_t element_size = sizeof(double complex);
  FFT_D2D_MEMSET(transposed, 0,
                 (size_t)redistribution->my_size_x_gs *
                     redistribution->npts_global_gspace[1] *
                     redistribution->my_size_z_rs * element_size);
  for (int process = 0; process < number_of_processes; process++) {
    const double complex *grid_ptr = grid + proc2local_y_gs[process][0];
    double complex *send_buffer =
        transposed + redistribution->displacements_yz_y[process];
    FFT_D2D_MEMCPY2D(
        send_buffer, (size_t)proc2local_y_gs[process][1] * element_size,
        grid_ptr, (size_t)redistribution->npts_global_gspace[1] * element_size,
        (size_t)proc2local_y_gs[process][1] * element_size,
        (size_t)redistribution->my_size_x_gs * redistribution->my_size_z_rs);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect y and distribute z blocked unpack device.
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_unpack_device(
    const double complex *restrict grid_packed, double complex *restrict grid,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_y_distr_z_b_unpack_dev");

  const int number_of_processes = redistribution->process_grid[0];
  const size_t number_of_xz_pairs = (size_t)redistribution->my_size_x_gs *
                                    (size_t)redistribution->my_size_z_rs;
  const size_t element_size = sizeof(double complex);
  for (int process = 0; process < number_of_processes; process++) {
    const int recv_size_1 = proc2local_y_gs[process][1];
    double complex *transp = grid + proc2local_y_gs[process][0];
    const double complex *received_data =
        grid_packed + redistribution->displacements_yz_y[process];
    FFT_D2D_MEMCPY2D(
        transp, (size_t)redistribution->npts_global_gspace[1] * element_size,
        received_data, (size_t)recv_size_1 * element_size,
        (size_t)recv_size_1 * element_size, number_of_xz_pairs);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute y blocked transpose pack device.
 ******************************************************************************/
void collect_z_and_distribute_y_blocked_transpose_pack_device(
    const double complex *restrict grid, double complex *restrict grid_packed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_y_b_t_pack_dev");

  const int number_of_processes = redistribution->process_grid[0];
  const int my_size_x_gs = redistribution->my_size_x_gs;
  const int my_size_z_rs = redistribution->my_size_z_rs;
  const int gspace_1 = redistribution->npts_global_gspace[1];
  const size_t element_size = sizeof(double complex);
  FFT_D2D_MEMSET(grid_packed, 0,
                 (size_t)my_size_x_gs * gspace_1 * my_size_z_rs * element_size);
  for (int process = 0; process < number_of_processes; process++) {
    const int send_size_1 = proc2local_y_gs[process][1];
    double complex *send_buffer =
        grid_packed + redistribution->displacements_yz_y[process];
    const double complex *grid_ptr =
        grid + (size_t)proc2local_y_gs[process][0] * (size_t)my_size_z_rs;
    for (int index_x = 0; index_x < my_size_x_gs; index_x++) {
      fft_gpu_launch_transpose_2d(
          (const double *)(grid_ptr + (size_t)index_x * (size_t)gspace_1 *
                                             (size_t)my_size_z_rs),
          (double *)(send_buffer + (size_t)index_x * (size_t)send_size_1),
          my_size_z_rs, send_size_1, my_size_z_rs,
          (long long)send_size_1 * my_size_x_gs, 2, FFT_STREAM);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect y and distribute z blocked transpose unpack device.
 ******************************************************************************/
void collect_y_and_distribute_z_blocked_transpose_unpack_device(
    const double complex *restrict grid, double complex *restrict transposed,
    const fft_redistribution_t *redistribution, int (*proc2local_y_gs)[2],
    void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_y_distr_z_b_t_unpack_dev");

  const int number_of_processes = redistribution->process_grid[0];
  const int my_size_x_gs = redistribution->my_size_x_gs;
  const int my_size_z_rs = redistribution->my_size_z_rs;
  const int gspace_1 = redistribution->npts_global_gspace[1];
  for (int process = 0; process < number_of_processes; process++) {
    const int recv_size_1 = proc2local_y_gs[process][1];
    double complex *transposed_ptr =
        transposed + (size_t)proc2local_y_gs[process][0] *
                         (size_t)my_size_z_rs;
    const double complex *recv_buffer =
        grid + redistribution->displacements_yz_y[process];
    for (int index_x = 0; index_x < my_size_x_gs; index_x++) {
      fft_gpu_launch_transpose_2d(
          (const double *)(recv_buffer + (size_t)index_x *
                                             (size_t)recv_size_1),
          (double *)(transposed_ptr + (size_t)index_x * (size_t)gspace_1 *
                                           (size_t)my_size_z_rs),
          recv_size_1, my_size_z_rs,
          (long long)my_size_x_gs * recv_size_1, my_size_z_rs, 2, FFT_STREAM);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute xy ray pack device.
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_pack_device(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_xy_r_pack_dev");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  int *map_dev = fft_gpu_get_device_map(redistribution->xy_to_proc_ray_y,
                                        number_of_xy, FFT_STREAM);
  fft_gpu_launch_ray_pack_z_xy(
      (const double *)grid, (double *)send_buffer, map_dev, number_of_xy,
      redistribution->my_size_x_gs, redistribution->npts_global_gspace[1],
      redistribution->my_size_z_rs, FFT_STREAM);
#else
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      send_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                      (size_t)redistribution->my_size_z_rs +
                  (size_t)index_z] =
          grid[(size_t)index_z * (size_t)redistribution->my_size_x_gs *
                   (size_t)redistribution->npts_global_gspace[1] +
               xy_pair];
    }
  }
#endif
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute xy ray unpack device.
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_unpack_device(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_z_distr_xy_r_unpack_dev");

  const int nsegments = redistribution->rays_z;
  if (nsegments <= 0) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  int *map_dev = fft_gpu_get_device_map(
      (const int *)redistribution->xy_to_proc_ray_z, (size_t)3 * nsegments,
      FFT_STREAM);
  fft_gpu_launch_ray_segment_copy((const double *)recv_buffer,
                                  (double *)transposed, map_dev, nsegments, 0,
                                  FFT_STREAM);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect xy and distribute z ray pack device.
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_pack_device(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_xy_distr_z_r_pack_dev");

  const int nsegments = redistribution->rays_z;
  if (nsegments <= 0) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  int *map_dev = fft_gpu_get_device_map(
      (const int *)redistribution->xy_to_proc_ray_z, (size_t)3 * nsegments,
      FFT_STREAM);
  fft_gpu_launch_ray_segment_copy((const double *)grid, (double *)send_buffer,
                                  map_dev, nsegments, 1, FFT_STREAM);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect xy and distribute z ray unpack device.
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_unpack_device(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_xy_distr_z_r_unpack_dev");

  const size_t number_of_xy = (size_t)redistribution->my_size_x_gs *
                              (size_t)redistribution->npts_global_gspace[1];
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  int *map_dev = fft_gpu_get_device_map(redistribution->xy_to_proc_ray_y,
                                        number_of_xy, FFT_STREAM);
  fft_gpu_launch_ray_unpack_z_xy(
      (const double *)recv_buffer, (double *)transposed, map_dev, number_of_xy,
      redistribution->my_size_x_gs, redistribution->npts_global_gspace[1],
      redistribution->my_size_z_rs, FFT_STREAM);
#else
  for (size_t xy_pair = 0; xy_pair < number_of_xy; xy_pair++) {
    for (int index_z = 0; index_z < redistribution->my_size_z_rs; index_z++) {
      transposed[(size_t)index_z * (size_t)redistribution->my_size_x_gs *
                     (size_t)redistribution->npts_global_gspace[1] +
                 xy_pair] =
          recv_buffer[(size_t)redistribution->xy_to_proc_ray_y[xy_pair] *
                          (size_t)redistribution->my_size_z_rs +
                      (size_t)index_z];
    }
  }
#endif
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect z and distribute xy ray pack transposed device.
 ******************************************************************************/
void collect_z_and_distribute_xy_ray_pack_transposed_device(
    const double complex *restrict grid, double complex *restrict send_buffer,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_z_dist_xy_rt_pack_dev");

  const int nsegments = redistribution->ray_xy_segments_count;
  if (nsegments > 0) {
    int *map_dev = fft_gpu_get_device_map(redistribution->ray_xy_segments,
                                          (size_t)3 * nsegments, FFT_STREAM);
    fft_gpu_launch_ray_segment_copy((const double *)grid, (double *)send_buffer,
                                    map_dev, nsegments, 1, FFT_STREAM);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Collect xy and distribute z ray unpack transposed device.
 ******************************************************************************/
void collect_xy_and_distribute_z_ray_unpack_transposed_device(
    const double complex *restrict recv_buffer,
    double complex *restrict transposed,
    const fft_redistribution_t *redistribution, void *stream_in) {
  const int fft_timer_handle = fft_timer_start("coll_xy_dist_z_rt_unpack_dev");

  const int nsegments = redistribution->ray_xy_segments_count;
  if (nsegments > 0) {
    int *map_dev = fft_gpu_get_device_map(redistribution->ray_xy_segments,
                                          (size_t)3 * nsegments, FFT_STREAM);
    fft_gpu_launch_ray_segment_copy((const double *)recv_buffer,
                                    (double *)transposed, map_dev, nsegments, 0,
                                    FFT_STREAM);
  }
  fft_stop_timer(fft_timer_handle);
}

#endif

// EOF
