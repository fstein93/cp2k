/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_grid_layout.h"
#include "fft_driver.h"
#include "fft_driver_gpu.h"
#include "fft_gpu_mpi.h"
#include "fft_lib.h"
#include "fft_lib_fftw.h"
#include "fft_utils.h"
#include "gpu/fft_gpu.h"

#include "../base/cp_assert.h"
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Grid layout map values and counts are stored as int. Compute wide products
 * in size_t and reject values that would be truncated. */
static inline int fft_grid_layout_checked_int(const size_t value) {
  cp_assert(value <= (size_t)INT_MAX &&
            "FFT grid layout count or index exceeds int range");
  return (int)value;
}

static void build_z0_mirror_maps(fft_grid_layout *g);

static double squared_length_of_g_vector(const int g[3],
                                         const double h_inv[3][3]);
static void sort_g_vectors(fft_grid_layout *my_fft_grid);
static void setup_proc2local(fft_grid_layout *my_fft_grid,
                             const int *external_local_bounds);
static void fft_register_3d(const fft_grid_layout *grid_layout);
static void fft_choose_proc_grid(const int number_of_processes,
                                 const int npts_global[3],
                                 const int *pgrid_guess, int proc_grid[2]);
static void grid_prepare_ray_mapping(fft_grid_layout *g,
                                     const fft_grid_layout *ref);
static void grid_get_index_to_fft(const fft_grid_layout *g, const int *g_hat,
                                  int *index_to_fft);
static void grid_compute_g_vectors(const int *g_hat, const int ng,
                                   const double *h_inv, double *g_out,
                                   double *gsquared_out);
static void grid_get_local_ghatmap(const int *g_hat, const int ng,
                                   const int nmaps, const int npts[3],
                                   int *ghatmap);
static int grid_generate_g_space(fft_grid_layout *g);
static void grid_dim_n_from_cutoff(const double *hmat, const double cutoff,
                                   int n[3]);
static bool grid_use_ray_distribution(const int num_pe, const int pgrid0,
                                      const int pgrid1, const bool spherical,
                                      const bool halfspace,
                                      const int blocked_policy);
static void grid_distribute_g_space(fft_grid_layout *g,
                                    const bool is_local_mode);

/*******************************************************************************
 * \brief Invalidate the device-cached copies of all host index maps of a grid.
 *
 * The GPU map cache is keyed by the base pointer of a host map and assumes the
 * host array stays immutable and alive while cached.  Call this before freeing
 * or replacing any of the grid's host index maps.  Only the entries belonging
 * to this grid are dropped; each entry drains just its last consumer stream.
 ******************************************************************************/
static void grid_invalidate_device_maps(const fft_grid_layout *g) {
  if (g == NULL)
    return;
  const size_t npos = (size_t)imax(g->gspace.number_of_positive_gs_points, 0);
  const size_t nneg = (size_t)imax(g->gspace.number_of_negative_gs_points, 0);
  const size_t nlocal = (size_t)imax(g->npts_gs_local, 0);
  const size_t nz0 = (size_t)imax(g->gspace.number_of_z0_gs_points, 0);
  const size_t nray_z0 = (size_t)imax(g->gspace.number_of_ray_z0_points, 0);
  if (g->gspace.index_to_cart != NULL)
    fft_gpu_map_cache_invalidate_range(g->gspace.index_to_cart, nlocal);
  if (g->gspace.index_to_cart_pos != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_cart_pos,
                                       2 * npos);
  if (g->gspace.index_to_cart_neg != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_cart_neg,
                                       2 * nneg);
  if (g->gspace.index_to_ray != NULL)
    fft_gpu_map_cache_invalidate_range(g->gspace.index_to_ray, nlocal);
  if (g->gspace.index_to_ray_pos != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_ray_pos,
                                       2 * npos);
  if (g->gspace.index_to_ray_neg != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_ray_neg,
                                       2 * nneg);
  if (g->gspace.index_to_cart_z0 != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_cart_z0,
                                       2 * nz0);
  if (g->gspace.index_to_ray_z0 != NULL)
    fft_gpu_map_cache_invalidate_range((const int *)g->gspace.index_to_ray_z0,
                                       2 * nray_z0);
}

/*******************************************************************************
 * \brief Determinant of a 3x3 matrix (row-major).
 ******************************************************************************/
static double det_3x3_c(const double a[3][3]) {
  return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
         a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
         a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
}

/*******************************************************************************
 * \brief Inverse of a 3x3 matrix (row-major).
 ******************************************************************************/
static void invert_3x3_c(const double a[3][3], double inv[3][3]) {
  const double d = det_3x3_c(a);
  inv[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d;
  inv[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d;
  inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d;
  inv[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d;
  inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d;
  inv[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d;
  inv[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d;
  inv[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d;
  inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d;
}

/*******************************************************************************
 * \brief Derive all Fortran-convention cell metrics from the stored |g|^2
 *        metric (`dhmat`, which is the reversed inverse cell matrix).
 *        npts_global is in (z, y, x) order, Fortran npts is (x, y, z).
 ******************************************************************************/
static void compute_cell_info(fft_cell_info *ci, const int npts_global[3]) {
  // If holds cell_h_inv(i,j) in Fortran convention (0-based C rows).
  double If[3][3], Hf[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      If[i][j] = ci->dhmat[2 - j][2 - i];
  invert_3x3_c(If, Hf); // Hf = cell_hmat in Fortran convention

  const int npts_f[3] = {npts_global[2], npts_global[1], npts_global[0]};
  ci->volume = fabs(det_3x3_c(Hf));
  ci->dvolume =
      ci->volume / ((double)npts_f[0] * (double)npts_f[1] * (double)npts_f[2]);
  for (int i = 0; i < 3; i++) {
    double sq = 0.0;
    for (int j = 0; j < 3; j++)
      sq += Hf[j][i] * Hf[j][i];
    ci->dr[i] = sqrt(sq) / (double)npts_f[i];
    for (int j = 0; j < 3; j++) {
      ci->dh[j][i] = Hf[j][i] / (double)npts_f[i];
      ci->dh_inv[i][j] = If[i][j] * (double)npts_f[i];
    }
  }
  ci->orthorhombic = true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      if (i != j && Hf[i][j] != 0.0)
        ci->orthorhombic = false;
}

// Could be reformulated with Lapack or calculated
// For orthorhombic cells, this is at the order of
// 3*eps(multiplication)+6*eps(addition) For non-orthorhombic cells, this
// depends on the cell shape

typedef struct {
  uint64_t key; // order-preserving monotonic encoding of the value
  int index;
} double_index_pair;

/*******************************************************************************
 * \brief Shifted index from c index.
 * \return Return value.
 ******************************************************************************/
static inline int shifted_index_from_c_index(const fft_grid_layout *g,
                                             const int c_index,
                                             const int direction) {
  if (direction == 0 && g->use_halfspace) {
    if (g->props.z0_halfplane) {
      // Legacy negative-z half (matches reference_shifted_index).
      if (c_index == 0)
        return 0;
      return -c_index;
    }
    return c_index;
  }
  return convert_c_index_to_shifted_index(c_index, g->npts_global[direction]);
}

/*******************************************************************************
 * \brief Reference shifted index.
 * \return Return value.
 ******************************************************************************/
static inline int reference_shifted_index(const fft_grid_layout *g,
                                          const int c_index,
                                          const int direction) {
  if (direction == 0 && g->use_halfspace) {
    if (c_index == 0)
      return 0;
    if (c_index >= GRID_NPTS_GSPACE(g)[0])
      return c_index - g->npts_global[0];
    return -c_index;
  }
  return convert_c_index_to_shifted_index(c_index, g->npts_global[direction]);
}

/*******************************************************************************
 * \brief Squared length of g vector.
 * \return Return value.
 ******************************************************************************/
static double squared_length_of_g_vector(const int g[3],
                                         const double h_inv[3][3]) {
  if (g[0] == 0 && g[1] == 0 && g[2] == 0) {
    return 0.0;
  }
  const double two_pi = 2.0 * acos(-1.0);
  const double gx = g[2];
  const double gy = g[1];
  const double gz = g[0];
  double length_x = gx * h_inv[2][2] + gy * h_inv[2][1] + gz * h_inv[2][0];
  double length_y = gx * h_inv[1][2] + gy * h_inv[1][1] + gz * h_inv[1][0];
  double length_z = gx * h_inv[0][2] + gy * h_inv[0][1] + gz * h_inv[0][0];
  length_x *= two_pi;
  length_y *= two_pi;
  length_z *= two_pi;
  return length_x * length_x + length_y * length_y + length_z * length_z;
}

static inline uint64_t double_sort_key(const double value) {
  double v = value == 0.0 ? 0.0 : value; // canonicalize -0.0
  uint64_t key;
  memcpy(&key, &v, sizeof(key));
  return (key & 0x8000000000000000ULL) ? ~key : (key | 0x8000000000000000ULL);
}

/*******************************************************************************
 * \brief Double from sort key.
 * \return Return value.
 ******************************************************************************/
static inline double double_from_sort_key(const uint64_t key) {
  uint64_t u =
      (key & 0x8000000000000000ULL) ? (key & ~0x8000000000000000ULL) : ~key;
  double v;
  memcpy(&v, &u, sizeof(v));
  return v;
}

#define FFT_RADIX_WIDE_MAX_THREADS 16
#define FFT_RADIX_WIDE_MIN_ELEMENTS (1 << 18)
#define FFT_RADIX_WIDE_BITS 16
#define FFT_RADIX_NARROW_BITS 11
#define FFT_RADIX_KEY_BITS 64

/*******************************************************************************
 * \brief Sort pairs radix.
 ******************************************************************************/
static void sort_pairs_radix(double_index_pair *a, double_index_pair *scratch,
                             const int n) {
  if (n <= 1)
    return;
  const int max_threads = omp_get_max_threads();
  // Wider digits need fewer passes but larger per-thread bucket tables. Use
  // them for the common small/medium thread counts.
  const int radix_bits = (max_threads <= FFT_RADIX_WIDE_MAX_THREADS &&
                          n >= FFT_RADIX_WIDE_MIN_ELEMENTS)
                             ? FFT_RADIX_WIDE_BITS
                             : FFT_RADIX_NARROW_BITS;
  const int radix_size = 1 << radix_bits;
  const int radix_mask = radix_size - 1;
  const int radix_passes = (FFT_RADIX_KEY_BITS + radix_bits - 1) / radix_bits;
  int *counts = calloc((size_t)max_threads * radix_size, sizeof(int));
  int *offsets = malloc((size_t)max_threads * radix_size * sizeof(int));
  cp_assert(counts != NULL && offsets != NULL);
  double_index_pair *in = a;
  double_index_pair *out = scratch;
#pragma omp parallel shared(a, scratch, counts, offsets, in, out, n,           \
                                radix_bits, radix_size, radix_mask,            \
                                radix_passes) num_threads(max_threads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const int lo = (int)((int64_t)n * tid / nt);
    const int hi = (int)((int64_t)n * (tid + 1) / nt);
    int *local_counts = counts + (size_t)tid * radix_size;
    int *local_offsets = offsets + (size_t)tid * radix_size;
    for (int pass = 0; pass < radix_passes; pass++) {
      const int shift = pass * radix_bits;
      for (int b = 0; b < radix_size; b++)
        local_counts[b] = 0;
#pragma omp barrier
      for (int i = lo; i < hi; i++)
        local_counts[(in[i].key >> shift) & radix_mask]++;
#pragma omp barrier
#pragma omp single
      {
        int running = 0;
        for (int b = 0; b < radix_size; b++) {
          for (int t = 0; t < nt; t++) {
            offsets[(size_t)t * radix_size + b] = running;
            running += counts[(size_t)t * radix_size + b];
          }
        }
      }
#pragma omp barrier
      for (int i = lo; i < hi; i++) {
        const int digit = (int)((in[i].key >> shift) & radix_mask);
        out[local_offsets[digit]++] = in[i];
      }
#pragma omp barrier
#pragma omp single
      {
        double_index_pair *tmp = in;
        in = out;
        out = tmp;
      }
#pragma omp barrier
    }
  }
  if (in != a)
    memcpy(a, in, (size_t)n * sizeof(double_index_pair));
  free(counts);
  free(offsets);
}

/*******************************************************************************
 * \brief Sort g vectors.
 ******************************************************************************/
static void sort_g_vectors(fft_grid_layout *my_fft_grid) {
  const int fft_timer_handle = fft_timer_start("sort_g_vectors");

  cp_assert(my_fft_grid != NULL);
  cp_assert(my_fft_grid->npts_gs_local >= 0);
  const int ng = my_fft_grid->npts_gs_local;
  if (ng == 0) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  double_index_pair *g_square_index_pair =
      malloc((size_t)ng * sizeof(double_index_pair));
  cp_assert(g_square_index_pair != NULL);
#pragma omp parallel for default(none)                                         \
    shared(my_fft_grid, g_square_index_pair, ng)
  for (int index = 0; index < ng; index++) {
    const int *index_g = my_fft_grid->gspace.index_to_g[index];
    g_square_index_pair[index].key = double_sort_key(squared_length_of_g_vector(
        (const int[3]){shifted_index_from_c_index(my_fft_grid, index_g[0], 0),
                       shifted_index_from_c_index(my_fft_grid, index_g[1], 1),
                       shifted_index_from_c_index(my_fft_grid, index_g[2], 2)},
        my_fft_grid->cell_info.dhmat));
    g_square_index_pair[index].index = index;
  }

  double_index_pair *sort_scratch =
      malloc((size_t)ng * sizeof(double_index_pair));
  cp_assert(sort_scratch != NULL);
  sort_pairs_radix(g_square_index_pair, sort_scratch, ng);
  free(sort_scratch);

  // Gather the sorted indices into a temporary and write the squared lengths
  // directly into their final destination.
  int (*index_to_g_sorted)[3] = malloc((size_t)ng * sizeof(int[3]));
  cp_assert(index_to_g_sorted != NULL);
#pragma omp parallel for default(none)                                         \
    shared(my_fft_grid, index_to_g_sorted, g_square_index_pair, ng)
  for (int index = 0; index < ng; index++) {
    memcpy(index_to_g_sorted[index],
           my_fft_grid->gspace.index_to_g[g_square_index_pair[index].index],
           3 * sizeof(int));
    if (my_fft_grid->index_to_gsquared != NULL)
      my_fft_grid->index_to_gsquared[index] =
          double_from_sort_key(g_square_index_pair[index].key);
  }
  free(my_fft_grid->gspace.index_to_g);
  my_fft_grid->gspace.index_to_g = index_to_g_sorted;
  free(g_square_index_pair);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid free fft grid layout.
 ******************************************************************************/
void grid_free_fft_grid_layout(fft_grid_layout *fft_grid) {
  if (fft_grid == NULL) {
    return;
  }
  const int handle = fft_timer_start("free_grid_layout");
  if (fft_grid != NULL) {
    cp_assert((fft_grid->ref_counter) > 0);
    fft_grid->ref_counter--;
    if (fft_grid->ref_counter == 0) {
      /* The host-side index maps referenced by the device cache are about to
       * be freed, so drop only their cached device copies (the redistribution
       * cleans up its own ray maps below). */
      grid_invalidate_device_maps(fft_grid);
#if defined(__parallel) && defined(__FFTW3_MPI)
      fft_fftw_free_distributed_plans(fft_grid->comm);
      fft_fftw_free_distributed_plans(fft_grid->sub_comm[0]);
      fft_fftw_free_distributed_plans(fft_grid->sub_comm[1]);
#endif
#if __FFT_GPU_MPI_BACKEND && defined(__parallel)
      /* Drop distributed GPU plans that belong to this grid's communicator
       * hierarchy before its communicator handles can be reused. */
      fft_gpu_mpi_release_comm_plans(fft_grid->comm);
      fft_gpu_mpi_release_comm_plans(fft_grid->sub_comm[0]);
      fft_gpu_mpi_release_comm_plans(fft_grid->sub_comm[1]);
#endif
      cp_mpi_comm_free(&fft_grid->comm);
      cp_mpi_comm_free(&fft_grid->sub_comm[0]);
      cp_mpi_comm_free(&fft_grid->sub_comm[1]);
      if (fft_grid->redistribution != NULL) {
        cleanup_redistribution(fft_grid->redistribution);
        free(fft_grid->redistribution);
      }
      free(fft_grid->proc2local_rs);
      free(fft_grid->proc2local_ms);
      free(fft_grid->proc2local_gs);
      free(fft_grid->proc2local_y_rs);
      free(fft_grid->proc2local_z_rs);
      free(fft_grid->proc2local_x_gs);
      free(fft_grid->proc2local_y_gs);
      free(fft_grid->xy_to_process);
      free(fft_grid->dist.yz_to_process);
      free(fft_grid->dist.yzp);
      free(fft_grid->dist.ray_to_xy);
      free(fft_grid->dist.xy_to_ray);
      free(fft_grid->rays_per_process);
      free(fft_grid->gspace.index_to_g);
      free(fft_grid->gspace.local_index_to_ref_grid);
      fft_lib_free_int(fft_grid->gspace.index_to_cart);
      fft_lib_free_int(fft_grid->gspace.index_to_cart_neg);
      fft_lib_free_int(fft_grid->gspace.index_to_cart_pos);
      free(fft_grid->gspace.index_to_ray);
      free(fft_grid->gspace.index_to_ray_neg);
      free(fft_grid->gspace.index_to_ray_pos);
      free(fft_grid->gspace.index_to_cart_z0);
      free(fft_grid->gspace.index_to_ray_z0);
      free(fft_grid->index_to_gsquared);
      free(fft_grid->gspace.g_flat);
      free(fft_grid->gspace.g_hat_flat);
      free(fft_grid->gspace.ghatmap);
      free(fft_grid);
    }
  }
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Setup proc2local.
 ******************************************************************************/
static void setup_proc2local(fft_grid_layout *my_fft_grid,
                             const int *external_local_bounds) {
  const int fft_timer_handle = fft_timer_start("setup_proc2local");

  const int number_of_processes = cp_mpi_comm_size(my_fft_grid->comm);
  const int my_process = cp_mpi_comm_rank(my_fft_grid->comm);

  my_fft_grid->proc2local_rs = calloc(6 * number_of_processes, sizeof(int));
  my_fft_grid->proc2local_ms = calloc(6 * number_of_processes, sizeof(int));
  my_fft_grid->proc2local_gs = calloc(6 * number_of_processes, sizeof(int));
  my_fft_grid->proc2local_y_rs =
      calloc(2 * my_fft_grid->proc_grid[1], sizeof(int));
  my_fft_grid->proc2local_z_rs =
      calloc(2 * my_fft_grid->proc_grid[0], sizeof(int));
  my_fft_grid->proc2local_x_gs =
      calloc(2 * my_fft_grid->proc_grid[1], sizeof(int));
  my_fft_grid->proc2local_y_gs =
      calloc(2 * my_fft_grid->proc_grid[0], sizeof(int));

  bool gpu_mpi_layout_ok = true;
  if (fft_lib_use_gpu_driver() && fft_lib_use_mpi()) {
    gpu_mpi_layout_ok =
        fft_gpu_mpi_supported(my_fft_grid->npts_global, my_fft_grid->proc_grid,
                              my_fft_grid->use_halfspace);
  }

  my_fft_grid->props.use_mpi_backend =
      fft_lib_use_mpi() && gpu_mpi_layout_ok &&
      cp_mpi_comm_size(my_fft_grid->comm) > 1 && !external_local_bounds;

  // With distributed FFT libraries, we thereby determine a buffer size which is
  // refined later
  size_t buffer_size = 0;
  int my_bounds[2] = {0, 0};
  if (my_fft_grid->props.use_mpi_backend) {
    // The data distribution is taken optimized for use with FFTW
    // The first index is distributed, the others are not
    // We ask for output data with the first two indices swapped (transposed
    // mode) to save communication within the library Several distributed 2D
    // FFTs require the distance between elements of adjacent FFTs to be 1
    // Starting from the order (z, y, x), we have to distribute the first index
    // and, in case of a pencil distribution, the LAST index (this should be
    // related to improved vectorization within the library)

    // As a first step, we determine the data distribution in each process
    // dimension
    if (my_fft_grid->proc_grid[1] > 1) {
      // Start with a distributed FFT using the first sub-communicator in y- and
      // z-direction
      int local_y_rs, local_y_start_rs, local_x_gs, local_x_start_gs;
      // We need to pre-distribute the z-direction
      const int block_size_z_rs =
          (GRID_NPTS_GSPACE(my_fft_grid)[2] + my_fft_grid->proc_grid[0] - 1) /
          my_fft_grid->proc_grid[0];
      // In the last step, y is distributed in the second direction
      const int block_size_y_gs =
          (GRID_NPTS_GSPACE(my_fft_grid)[1] + my_fft_grid->proc_grid[0] - 1) /
          my_fft_grid->proc_grid[0];
      // Determine a maximum buffer size
      // With half-space, we need different routines
      if (my_fft_grid->use_halfspace) {
        my_fft_grid->buffer_size = (size_t)fft_2d_distributed_sizes_r2c(
            (const int[2]){my_fft_grid->npts_global[1],
                           my_fft_grid->npts_global[0]},
            block_size_z_rs, my_fft_grid->sub_comm[1], &local_y_rs,
            &local_y_start_rs, &local_x_gs, &local_x_start_gs);
      } else {
        my_fft_grid->buffer_size = (size_t)fft_2d_distributed_sizes(
            (const int[2]){my_fft_grid->npts_global[1],
                           my_fft_grid->npts_global[0]},
            block_size_z_rs, my_fft_grid->sub_comm[1], &local_y_rs,
            &local_y_start_rs, &local_x_gs, &local_x_start_gs);
      }
      // Setup the bounds in real space
      // In z-direction, we need to define them ourselves
      // The distributions in x- and y-direction are provided by the FFT library
      // With y (second index) required to be locally available
      my_bounds[0] = local_y_start_rs;
      my_bounds[1] = local_y_rs;
      // Exchange the distribution with the other processes
      cp_mpi_allgather_int((const int *)my_bounds, 2,
                           (int *)my_fft_grid->proc2local_y_rs, 2,
                           my_fft_grid->sub_comm[1]);
      my_bounds[0] = local_x_start_gs;
      my_bounds[1] = local_x_gs;
      // Exchange the distribution with the other processes
      cp_mpi_allgather_int((const int *)my_bounds, 2,
                           (int *)my_fft_grid->proc2local_x_gs, 2,
                           my_fft_grid->sub_comm[1]);
      for (int process = 0; process < my_fft_grid->proc_grid[0]; process++) {
        my_fft_grid->proc2local_z_rs[process][0] =
            imin(process * block_size_z_rs, GRID_NPTS_GSPACE(my_fft_grid)[2]);
        my_fft_grid->proc2local_z_rs[process][1] =
            imin((process + 1) * block_size_z_rs - 1,
                 GRID_NPTS_GSPACE(my_fft_grid)[2] - 1) -
            imin(process * block_size_z_rs, GRID_NPTS_GSPACE(my_fft_grid)[2]) +
            1;
        my_fft_grid->proc2local_y_gs[process][0] =
            imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]);
        my_fft_grid->proc2local_y_gs[process][1] =
            imin((process + 1) * block_size_y_gs - 1,
                 GRID_NPTS_GSPACE(my_fft_grid)[1] - 1) -
            imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]) +
            1;
      }
    } else {
      // With distributed 3D FFTs, we ask the library to perform all FFT steps
      // This data distribution is obtained from the 2D case without data
      // distribution in the second process direction
      int local_z_rs = 0, local_z_start_rs = 0, local_y_gs = 0,
          local_y_start_gs = 0;
      // With ray distribution, we perform only a local 2D FFT to be able
      // to perform the final local FFT of the own rays only
      // So, we need to define the distribution in z-direction ourselves
      if (my_fft_grid->ray_distribution) {
        const int block_size_z_rs =
            (GRID_NPTS_GSPACE(my_fft_grid)[2] + my_fft_grid->proc_grid[0] - 1) /
            my_fft_grid->proc_grid[0];
        const int block_size_y_gs =
            (GRID_NPTS_GSPACE(my_fft_grid)[1] + my_fft_grid->proc_grid[0] - 1) /
            my_fft_grid->proc_grid[0];
        for (int process = 0; process < my_fft_grid->proc_grid[0]; process++) {
          my_fft_grid->proc2local_z_rs[process][0] =
              imin(process * block_size_z_rs, GRID_NPTS_GSPACE(my_fft_grid)[2]);
          my_fft_grid->proc2local_z_rs[process][1] =
              imin((process + 1) * block_size_z_rs - 1,
                   GRID_NPTS_GSPACE(my_fft_grid)[2] - 1) -
              imin(process * block_size_z_rs,
                   GRID_NPTS_GSPACE(my_fft_grid)[2]) +
              1;
          my_fft_grid->proc2local_y_gs[process][0] =
              imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]);
          my_fft_grid->proc2local_y_gs[process][1] =
              imin((process + 1) * block_size_y_gs - 1,
                   GRID_NPTS_GSPACE(my_fft_grid)[1] - 1) -
              imin(process * block_size_y_gs,
                   GRID_NPTS_GSPACE(my_fft_grid)[1]) +
              1;
        }
      } else {
        // In blocked distribution, we use a distributed 3d FFT
        if (my_fft_grid->use_halfspace) {
          my_fft_grid->buffer_size = (size_t)fft_3d_distributed_sizes_r2c(
              (const int[3]){my_fft_grid->npts_global[2],
                             my_fft_grid->npts_global[1],
                             my_fft_grid->npts_global[0]},
              my_fft_grid->sub_comm[0], &local_z_rs, &local_z_start_rs,
              &local_y_gs, &local_y_start_gs);
        } else {
          my_fft_grid->buffer_size = (size_t)fft_3d_distributed_sizes(
              (const int[3]){my_fft_grid->npts_global[2],
                             my_fft_grid->npts_global[1],
                             my_fft_grid->npts_global[0]},
              my_fft_grid->sub_comm[0], &local_z_rs, &local_z_start_rs,
              &local_y_gs, &local_y_start_gs);
        }
        my_bounds[0] = local_z_start_rs;
        my_bounds[1] = local_z_rs;
        // Exchange the distribution with the other processes
        cp_mpi_allgather_int((const int *)my_bounds, 2,
                             (int *)my_fft_grid->proc2local_z_rs, 2,
                             my_fft_grid->sub_comm[0]);
        my_bounds[0] = local_y_start_gs;
        my_bounds[1] = local_y_gs;
        // Exchange the distribution with the other processes
        cp_mpi_allgather_int((const int *)my_bounds, 2,
                             (int *)my_fft_grid->proc2local_y_gs, 2,
                             my_fft_grid->sub_comm[0]);
      }
      for (int process = 0; process < my_fft_grid->proc_grid[1]; process++) {
        my_fft_grid->proc2local_y_rs[process][0] = 0;
        my_fft_grid->proc2local_y_rs[process][1] =
            GRID_NPTS_GSPACE(my_fft_grid)[1];
        my_fft_grid->proc2local_x_gs[process][0] = 0;
        my_fft_grid->proc2local_x_gs[process][1] =
            GRID_NPTS_GSPACE(my_fft_grid)[0];
      }
    }
  } else if (external_local_bounds != NULL) {
    // Determine the distribution in g-space
    const int block_size_x_gs =
        (GRID_NPTS_GSPACE(my_fft_grid)[0] + my_fft_grid->proc_grid[1] - 1) /
        my_fft_grid->proc_grid[1];
    const int block_size_y_gs =
        (GRID_NPTS_GSPACE(my_fft_grid)[1] + my_fft_grid->proc_grid[0] - 1) /
        my_fft_grid->proc_grid[0];
    for (int process = 0; process < my_fft_grid->proc_grid[1]; process++) {
      int proc_coord[2] = {0, process};
      const int global_rank = cp_mpi_cart_rank(my_fft_grid->comm, proc_coord);
      my_fft_grid->proc2local_y_rs[process][0] =
          external_local_bounds[6 * global_rank + 2];
      my_fft_grid->proc2local_y_rs[process][1] =
          external_local_bounds[6 * global_rank + 3] -
          external_local_bounds[6 * global_rank + 2] + 1;
      my_fft_grid->proc2local_x_gs[process][0] =
          imin(process * block_size_x_gs, GRID_NPTS_GSPACE(my_fft_grid)[0]);
      my_fft_grid->proc2local_x_gs[process][1] =
          imin((process + 1) * block_size_x_gs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[0] - 1) -
          imin(process * block_size_x_gs, GRID_NPTS_GSPACE(my_fft_grid)[0]) + 1;
    }
    for (int process = 0; process < my_fft_grid->proc_grid[0]; process++) {
      int proc_coord[2] = {process, 0};
      const int global_rank = cp_mpi_cart_rank(my_fft_grid->comm, proc_coord);
      my_fft_grid->proc2local_z_rs[process][0] =
          external_local_bounds[6 * global_rank + 4];
      my_fft_grid->proc2local_z_rs[process][1] =
          external_local_bounds[6 * global_rank + 5] -
          external_local_bounds[6 * global_rank + 4] + 1;
      my_fft_grid->proc2local_y_gs[process][0] =
          imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]);
      my_fft_grid->proc2local_y_gs[process][1] =
          imin((process + 1) * block_size_y_gs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[1] - 1) -
          imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]) + 1;
    }
  } else {
    // Serial case or without distributed FFT
    const int block_size_y_rs =
        (GRID_NPTS_GSPACE(my_fft_grid)[1] + my_fft_grid->proc_grid[1] - 1) /
        my_fft_grid->proc_grid[1];
    const int block_size_z_rs =
        (GRID_NPTS_GSPACE(my_fft_grid)[2] + my_fft_grid->proc_grid[0] - 1) /
        my_fft_grid->proc_grid[0];
    const int block_size_x_gs =
        (GRID_NPTS_GSPACE(my_fft_grid)[0] + my_fft_grid->proc_grid[1] - 1) /
        my_fft_grid->proc_grid[1];
    const int block_size_y_gs =
        (GRID_NPTS_GSPACE(my_fft_grid)[1] + my_fft_grid->proc_grid[0] - 1) /
        my_fft_grid->proc_grid[0];
    for (int process = 0; process < my_fft_grid->proc_grid[1]; process++) {
      my_fft_grid->proc2local_y_rs[process][0] =
          imin(process * block_size_y_rs, GRID_NPTS_GSPACE(my_fft_grid)[1]);
      my_fft_grid->proc2local_y_rs[process][1] =
          imin((process + 1) * block_size_y_rs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[1] - 1) -
          imin(process * block_size_y_rs, GRID_NPTS_GSPACE(my_fft_grid)[1]) + 1;
      my_fft_grid->proc2local_x_gs[process][0] =
          imin(process * block_size_x_gs, GRID_NPTS_GSPACE(my_fft_grid)[0]);
      my_fft_grid->proc2local_x_gs[process][1] =
          imin((process + 1) * block_size_x_gs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[0] - 1) -
          imin(process * block_size_x_gs, GRID_NPTS_GSPACE(my_fft_grid)[0]) + 1;
    }
    for (int process = 0; process < my_fft_grid->proc_grid[0]; process++) {
      my_fft_grid->proc2local_z_rs[process][0] =
          imin(process * block_size_z_rs, GRID_NPTS_GSPACE(my_fft_grid)[2]);
      my_fft_grid->proc2local_z_rs[process][1] =
          imin((process + 1) * block_size_z_rs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[2] - 1) -
          imin(process * block_size_z_rs, GRID_NPTS_GSPACE(my_fft_grid)[2]) + 1;
      my_fft_grid->proc2local_y_gs[process][0] =
          imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]);
      my_fft_grid->proc2local_y_gs[process][1] =
          imin((process + 1) * block_size_y_gs - 1,
               GRID_NPTS_GSPACE(my_fft_grid)[1] - 1) -
          imin(process * block_size_y_gs, GRID_NPTS_GSPACE(my_fft_grid)[1]) + 1;
    }
  }
  // Then, we collect the mappings of the ranges in each representation
  // RS/MS/GS
  for (int process = 0; process < number_of_processes; process++) {
    int proc_coords[2];
    cp_mpi_cart_coords(my_fft_grid->comm, process, 2, proc_coords);
    // Compile the distribution in real space
    my_fft_grid->proc2local_rs[process][0][0] = 0;
    my_fft_grid->proc2local_rs[process][0][1] = my_fft_grid->npts_global[0];
    my_fft_grid->proc2local_rs[process][1][0] =
        my_fft_grid->proc2local_y_rs[proc_coords[1]][0];
    my_fft_grid->proc2local_rs[process][1][1] =
        my_fft_grid->proc2local_y_rs[proc_coords[1]][1];
    my_fft_grid->proc2local_rs[process][2][0] =
        my_fft_grid->proc2local_z_rs[proc_coords[0]][0];
    my_fft_grid->proc2local_rs[process][2][1] =
        my_fft_grid->proc2local_z_rs[proc_coords[0]][1];
    // Compile the distribution in reciprocal space
    my_fft_grid->proc2local_gs[process][0][0] =
        my_fft_grid->proc2local_x_gs[proc_coords[1]][0];
    my_fft_grid->proc2local_gs[process][0][1] =
        my_fft_grid->proc2local_x_gs[proc_coords[1]][1];
    my_fft_grid->proc2local_gs[process][1][0] =
        my_fft_grid->proc2local_y_gs[proc_coords[0]][0];
    my_fft_grid->proc2local_gs[process][1][1] =
        my_fft_grid->proc2local_y_gs[proc_coords[0]][1];
    my_fft_grid->proc2local_gs[process][2][0] = 0;
    my_fft_grid->proc2local_gs[process][2][1] = my_fft_grid->npts_global[2];
    // Compile the distribution in mixed space
    my_fft_grid->proc2local_ms[process][0][0] =
        my_fft_grid->proc2local_gs[process][0][0];
    my_fft_grid->proc2local_ms[process][0][1] =
        my_fft_grid->proc2local_gs[process][0][1];
    my_fft_grid->proc2local_ms[process][1][0] = 0;
    my_fft_grid->proc2local_ms[process][1][1] = my_fft_grid->npts_global[1];
    my_fft_grid->proc2local_ms[process][2][0] =
        my_fft_grid->proc2local_rs[process][2][0];
    my_fft_grid->proc2local_ms[process][2][1] =
        my_fft_grid->proc2local_rs[process][2][1];
  }

  // Finally, we determine the buffer size
  buffer_size = max_size_t(
      buffer_size,
      (size_t)GRID_NPTS_GSPACE(my_fft_grid)[0] *
          (size_t)my_fft_grid->proc2local_rs[my_process][1][1] *
          (size_t)my_fft_grid->proc2local_rs[my_process][2][1]);
  buffer_size = max_size_t(
      buffer_size,
      (size_t)my_fft_grid->proc2local_ms[my_process][0][1] *
          (size_t)GRID_NPTS_GSPACE(my_fft_grid)[1] *
          (size_t)my_fft_grid->proc2local_ms[my_process][2][1]);
  buffer_size = max_size_t(
      buffer_size,
      (size_t)my_fft_grid->proc2local_gs[my_process][0][1] *
          (size_t)my_fft_grid->proc2local_gs[my_process][1][1] *
          (size_t)GRID_NPTS_GSPACE(my_fft_grid)[2]);
  my_fft_grid->buffer_size = buffer_size;

  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Registers all required FFTs for a grid layout
 * \param grid_rs complex-valued data in real space.
 * \param grid_gs complex data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
static void fft_register_3d(const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("reg_3d");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->use_halfspace) {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_register_3d_gpu_r2c_ray(
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->rays_per_process, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_register_3d_r2c_ray(
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->rays_per_process, grid_layout->comm,
            grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver()) {
        fft_register_3d_gpu_r2c_blocked(
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_register_3d_r2c_blocked(
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->comm,
            grid_layout->sub_comm);
      }
    }
  } else {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_register_3d_gpu_ray(
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->rays_per_process,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_register_3d_ray(
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->rays_per_process,
            grid_layout->comm, grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver()) {
        fft_register_3d_gpu_blocked(
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_register_3d_blocked(
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->comm, grid_layout->sub_comm);
      }
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Choose the Cartesian process grid exactly as grid creation does.
 ******************************************************************************/
static void fft_choose_proc_grid(const int number_of_processes,
                                 const int npts_global[3],
                                 const int *pgrid_guess, int proc_grid[2]) {
  const int fft_timer_handle = fft_timer_start("choose_proc_grid");

  proc_grid[0] = -1;
  proc_grid[1] = -1;
  if (pgrid_guess)
    memcpy(proc_grid, pgrid_guess, 2 * sizeof(int));
  if (proc_grid[0]) {
    if (proc_grid[1]) {
      if (proc_grid[0] * proc_grid[1] != number_of_processes) {
        proc_grid[0] = -1;
        proc_grid[1] = -1;
      }
    } else if (number_of_processes % proc_grid[0] == 0) {
      proc_grid[1] = number_of_processes / proc_grid[0];
    } else {
      proc_grid[0] = -1;
      proc_grid[1] = -1;
    }
  } else if (proc_grid[1]) {
    if (number_of_processes % proc_grid[1] == 0) {
      proc_grid[0] = number_of_processes / proc_grid[1];
    } else {
      proc_grid[1] = -1;
    }
  }
  if (proc_grid[0] <= 0 || proc_grid[1] <= 0 ||
      proc_grid[0] * proc_grid[1] != number_of_processes) {
    if (npts_global[2] < number_of_processes) {
      proc_grid[0] = 0;
      proc_grid[1] = 0;
      cp_mpi_dims_create(number_of_processes, 2, proc_grid);
      if ((npts_global[2] - npts_global[1]) * (proc_grid[0] - proc_grid[1]) <
          0) {
        const int proc_grid_0 = proc_grid[0];
        proc_grid[0] = proc_grid[1];
        proc_grid[1] = proc_grid_0;
      }
    } else {
      proc_grid[0] = number_of_processes;
      proc_grid[1] = 1;
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Convert a layout into the ray distribution using caller data.
 ******************************************************************************/
static void build_yz_to_process(fft_grid_layout *g) {
  const int fft_timer_handle = fft_timer_start("build_yz_to_process");

  const int nz = g->npts_global[0];
  const int ny = g->npts_global[1];
  const size_t size = (size_t)nz * (size_t)ny;
  free(g->dist.yz_to_process);
  g->dist.yz_to_process = malloc(size * sizeof(int));
  cp_assert(g->dist.yz_to_process != NULL);
#pragma omp parallel for
  for (size_t i = 0; i < size; i++)
    g->dist.yz_to_process[i] = -1;

  int offset = 0;
  for (int p = 0; p < cp_mpi_comm_size(g->comm); p++) {
    for (int r = 0; r < g->rays_per_process[p]; r++) {
      const int c0 = g->dist.ray_to_xy[offset + r][0];
      const int c1 = g->dist.ray_to_xy[offset + r][1];
      const int z = g->use_halfspace && c0 != 0 ? nz - c0 : c0;
      g->dist.yz_to_process[(size_t)z * ny + c1] = p;
    }
    offset += g->rays_per_process[p];
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Build final yzp.
 ******************************************************************************/
static void build_final_yzp(fft_grid_layout *g) {
  const int fft_timer_handle = fft_timer_start("build_final_yzp");

  const int nz = g->npts_global[0];
  const int ny = g->npts_global[1];
  const int nproc = cp_mpi_comm_size(g->comm);
  const int me = cp_mpi_comm_rank(g->comm);
  int *yz = calloc((size_t)nz * ny, sizeof(int));
  cp_assert(yz != NULL);

  for (int idx = 0; idx < g->npts_gs_local; idx++) {
    const int c0 = g->gspace.index_to_g[idx][0]; // C z index (pos convention)
    const int c1 = g->gspace.index_to_g[idx][1]; // C y index (pos convention)
    yz[(size_t)c0 * ny + c1]++;
    if (g->use_halfspace) {
      const int s0 = c0 > nz / 2 ? c0 - nz : c0;
      const int s1 = c1 > ny / 2 ? c1 - ny : c1;
      const int n0 = s0 <= 0 ? -s0 : nz - s0;
      const int n1 = s1 <= 0 ? -s1 : ny - s1;
      yz[(size_t)n0 * ny + n1]++;
    }
  }

  int local_nray = 0;
  for (size_t k = 0; k < (size_t)nz * ny; k++)
    local_nray += yz[k] > 0;
  int max_nray = local_nray;
  cp_mpi_max_int(&max_nray, 1, g->comm);

  int *local_yzp =
      calloc((size_t)2 * (size_t)max_nray * (size_t)nproc, sizeof(int));
  cp_assert(local_yzp != NULL);
  int is = 0;
  for (int i = 1; i <= nz; i++) {
    for (int j = 1; j <= ny; j++) {
      if (yz[(size_t)(i - 1) * ny + j - 1] == 0)
        continue;
      is++;
      const size_t slot =
          (size_t)2 * ((size_t)me * (size_t)max_nray + (size_t)(is - 1));
      local_yzp[slot] = j;
      local_yzp[slot + 1] = i;
    }
  }
  cp_mpi_sum_int(
      local_yzp,
      fft_grid_layout_checked_int((size_t)2 * (size_t)max_nray *
                                  (size_t)nproc),
      g->comm);
  free(yz);
  free(g->dist.yzp);
  g->dist.yzp = local_yzp;
  g->dist.yzp_max = max_nray;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Update buffer size from redistribution.
 ******************************************************************************/
static void update_buffer_size_from_redistribution(fft_grid_layout *g) {
  const int fft_timer_handle =
      fft_timer_start("update_buffer_size_from_redistr");

  if (g == NULL || g->redistribution == NULL) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  const fft_redistribution_t *r = g->redistribution;
  const int np = cp_mpi_comm_size(g->comm);
  int *counts[6] = {r->counts_xy_x, r->counts_xy_y,     r->counts_yz_y,
                    r->counts_yz_z, r->counts_yz_ray_y, r->counts_yz_ray_z};
  int *disps[6] = {r->displacements_xy_x,     r->displacements_xy_y,
                   r->displacements_yz_y,     r->displacements_yz_z,
                   r->displacements_yz_ray_y, r->displacements_yz_ray_z};
  const int lens[6] = {g->proc_grid[1],
                       g->proc_grid[1],
                       g->proc_grid[0],
                       g->proc_grid[0],
                       np,
                       np};
  size_t need = g->buffer_size;
  for (int a = 0; a < 6; a++) {
    if (counts[a] == NULL || disps[a] == NULL)
      continue;
    for (int p = 0; p < lens[a]; p++) {
      const size_t end = (size_t)disps[a][p] + (size_t)counts[a][p];
      if (end > need)
        need = end;
    }
  }
  g->buffer_size = need;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid enable ray distribution internal.
 * \return Return value.
 ******************************************************************************/
static int grid_enable_ray_distribution_internal(
    fft_grid_layout *g, const int *xy_to_process, const int nlocal,
    const int (*index_to_g)[3], const double *gsquared,
    const bool register_plans, const bool sort_input) {
  const int fft_timer_handle = fft_timer_start("grid_enable_r_distr_internal");

  cp_assert(g != NULL);
  cp_assert(xy_to_process != NULL);
  cp_assert(index_to_g != NULL);
  cp_assert(gsquared != NULL);
  const int number_of_processes = cp_mpi_comm_size(g->comm);
  const int n0 = GRID_NPTS_GSPACE(g)[0];
  const int n1 = g->npts_global[1];
  const size_t map_size = (size_t)n0 * (size_t)n1;

  /* The index/ray arrays below may have cached device copies in the GPU map
   * cache; invalidate them before the host maps are replaced. */
  grid_invalidate_device_maps(g);
  free(g->gspace.index_to_g);
  free(g->index_to_gsquared);
  free(g->gspace.local_index_to_ref_grid);
  fft_lib_free_int(g->gspace.index_to_cart);
  fft_lib_free_int(g->gspace.index_to_cart_pos);
  fft_lib_free_int(g->gspace.index_to_cart_neg);
  free(g->gspace.index_to_ray);
  free(g->gspace.index_to_ray_pos);
  free(g->gspace.index_to_ray_neg);
  free(g->gspace.index_to_cart_z0);
  free(g->gspace.index_to_ray_z0);
  g->gspace.index_to_cart_z0 = NULL;
  g->gspace.index_to_ray_z0 = NULL;
  g->gspace.number_of_z0_gs_points = 0;
  g->gspace.number_of_ray_z0_points = 0;
  free(g->xy_to_process);
  free(g->dist.ray_to_xy);
  free(g->dist.xy_to_ray);
  free(g->rays_per_process);
  if (g->redistribution != NULL) {
    cleanup_redistribution(g->redistribution);
    free(g->redistribution);
    g->redistribution = NULL;
  }

  g->ray_distribution = true;
  g->npts_gs_local = nlocal;
  g->xy_to_process = malloc(map_size * sizeof(int));
  memcpy(g->xy_to_process, xy_to_process, map_size * sizeof(int));
  g->rays_per_process = calloc(number_of_processes, sizeof(int));
  for (size_t i = 0; i < map_size; i++) {
    const int p = g->xy_to_process[i];
    cp_assert(p >= 0 && p < number_of_processes);
    cp_assert(g->rays_per_process[p] < INT_MAX);
    g->rays_per_process[p]++;
  }
  size_t total_number_of_rays = 0;
  size_t *ray_offsets = calloc(number_of_processes, sizeof(size_t));
  int *ray_index_per_process = calloc(number_of_processes, sizeof(int));
  for (int p = 0; p < number_of_processes; p++) {
    ray_offsets[p] = total_number_of_rays;
    total_number_of_rays += (size_t)g->rays_per_process[p];
  }
  g->dist.ray_to_xy = malloc(total_number_of_rays * sizeof(int[2]));
  g->dist.xy_to_ray = malloc(map_size * sizeof(int));
  for (int c0 = 0; c0 < n0; c0++) {
    for (int c1 = 0; c1 < n1; c1++) {
      const int p = g->xy_to_process[(size_t)c0 * n1 + c1];
      const int idx = ray_index_per_process[p];
      cp_assert(idx < INT_MAX);
      ray_index_per_process[p]++;
      const size_t ray = ray_offsets[p] + (size_t)idx;
      g->dist.ray_to_xy[ray][0] = c0;
      g->dist.ray_to_xy[ray][1] = c1;
      g->dist.xy_to_ray[(size_t)c0 * n1 + c1] = idx;
    }
  }
  free(ray_offsets);
  free(ray_index_per_process);

  g->gspace.number_of_positive_gs_points = 0;
  if (g->use_halfspace) {
    for (int i = 0; i < nlocal; i++)
      g->gspace.number_of_positive_gs_points += index_to_g[i][0] < n0;
    g->gspace.number_of_negative_gs_points =
        nlocal - g->gspace.number_of_positive_gs_points;
  } else {
    g->gspace.number_of_positive_gs_points = nlocal;
    g->gspace.number_of_negative_gs_points = 0;
  }
  g->gspace.index_to_g = malloc((size_t)nlocal * sizeof(int[3]));
  memcpy(g->gspace.index_to_g, index_to_g, (size_t)nlocal * sizeof(int[3]));
  g->index_to_gsquared = malloc((size_t)nlocal * sizeof(double));
  memcpy(g->index_to_gsquared, gsquared, (size_t)nlocal * sizeof(double));
  g->gspace.local_index_to_ref_grid = malloc((size_t)nlocal * sizeof(int));
  for (int i = 0; i < nlocal; i++)
    g->gspace.local_index_to_ref_grid[i] = i;

  g->gspace.index_to_cart = NULL;
  g->gspace.index_to_cart_pos = NULL;
  g->gspace.index_to_cart_neg = NULL;
  g->gspace.index_to_ray = NULL;
  g->gspace.index_to_ray_pos = NULL;
  g->gspace.index_to_ray_neg = NULL;
  if (g->use_halfspace) {
    g->gspace.index_to_ray_pos =
        calloc(g->gspace.number_of_positive_gs_points, sizeof(int[2]));
    g->gspace.index_to_ray_neg =
        calloc(g->gspace.number_of_negative_gs_points, sizeof(int[2]));
  } else {
    g->gspace.index_to_ray = calloc(nlocal, sizeof(int));
  }

  if (sort_input)
    sort_g_vectors(g);
  g->gspace.number_of_ray_pos_conj = 0;
  if (g->use_halfspace) {
    const int npos = g->gspace.number_of_positive_gs_points;
    int positive_index = 0;
    int conj_index = 0;
    int direct_index = 0;
    int negative_index = 0;
    for (int index = 0; index < g->npts_gs_local; index++) {
      int *index_g = g->gspace.index_to_g[index];
      if (index_g[0] < GRID_NPTS_GSPACE(g)[0]) {
        int slot;
        if (!g->props.z0_halfplane) {
          slot = positive_index++;
        } else if (index_g[0] != 0) {
          // n = -c0 < 0 -> conjugate prefix.
          slot = conj_index++;
        } else {
          // n = 0 plane -> direct suffix (filled from the end).
          slot = npos - 1 - direct_index++;
        }
        int bc1 = index_g[1];
        int bc2 = index_g[2];
        if (g->props.z0_halfplane && index_g[0] != 0) {
          // Negative-z half: the (+kz) buffer slot is the in-plane mirror.
          bc1 = (n1 - bc1) % n1;
          bc2 = (g->npts_global[2] - bc2) % g->npts_global[2];
        }
        g->gspace.index_to_ray_pos[slot][0] = index;
        const size_t ray =
            (size_t)g->dist.xy_to_ray[(size_t)index_g[0] * (size_t)n1 + bc1] *
                (size_t)g->npts_global[2] +
            (size_t)bc2;
        g->gspace.index_to_ray_pos[slot][1] =
            fft_grid_layout_checked_int(ray);
      } else {
        g->gspace.index_to_ray_neg[negative_index][0] = index;
        const size_t ray_index =
            (size_t)(g->npts_global[0] - index_g[0]) * (size_t)n1 +
            (size_t)((g->npts_global[1] - index_g[1]) % g->npts_global[1]);
        const size_t ray =
            (size_t)g->dist.xy_to_ray[ray_index] *
                (size_t)g->npts_global[2] +
            (size_t)((g->npts_global[2] - index_g[2]) % g->npts_global[2]);
        g->gspace.index_to_ray_neg[negative_index][1] =
            fft_grid_layout_checked_int(ray);
        negative_index++;
      }
    }
    if (g->props.z0_halfplane) {
      cp_assert(conj_index + direct_index == npos);
      g->gspace.number_of_ray_pos_conj = conj_index;
    } else {
      cp_assert(positive_index == npos);
    }
    cp_assert(negative_index == g->gspace.number_of_negative_gs_points);
  } else {
    for (int index = 0; index < g->npts_gs_local; index++) {
      int *index_g = g->gspace.index_to_g[index];
      const size_t ray =
          (size_t)g->dist.xy_to_ray[(size_t)index_g[0] * (size_t)n1 +
                                    index_g[1]] *
              (size_t)g->npts_global[2] +
          (size_t)index_g[2];
      g->gspace.index_to_ray[index] = fft_grid_layout_checked_int(ray);
    }
  }

  g->buffer_size = max_size_t(
      g->buffer_size, nlocal > 0 ? (size_t)nlocal : (size_t)0);
  g->redistribution = calloc(1, sizeof(fft_redistribution_t));
  prepare_redistribution(g->redistribution, GRID_NPTS_GSPACE(g),
                         g->proc2local_ms, g->proc2local_x_gs,
                         g->proc2local_y_rs, g->proc2local_y_gs,
                         g->proc2local_z_rs, g->rays_per_process,
                         g->dist.ray_to_xy, g->comm, g->sub_comm);
  update_buffer_size_from_redistribution(g);
  if (register_plans)
    fft_register_3d(g);
  build_yz_to_process(g);
  build_final_yzp(g);
  build_z0_mirror_maps(g);
  {
    fft_stop_timer(fft_timer_handle);
    return 0;
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid enable ray distribution.
 * \return Return value.
 ******************************************************************************/
int grid_enable_ray_distribution(fft_grid_layout *g, const int *xy_to_process,
                                 const int nlocal, const int (*index_to_g)[3],
                                 const double *gsquared) {
  return grid_enable_ray_distribution_internal(
      g, xy_to_process, nlocal, index_to_g, gsquared, true, true);
}

/*******************************************************************************
 * \brief Prepare a provisional ray-to-process map without building ray plans.
 ******************************************************************************/
static void grid_prepare_ray_mapping(fft_grid_layout *g,
                                     const fft_grid_layout *ref) {
  const int fft_timer_handle = fft_timer_start("grid_prepare_r_mapping");

  cp_assert(g != NULL);
  const int number_of_processes = cp_mpi_comm_size(g->comm);
  const int n0 = GRID_NPTS_GSPACE(g)[0];
  const int n1 = g->npts_global[1];
  const size_t map_size = (size_t)n0 * (size_t)n1;

  free(g->xy_to_process);
  free(g->rays_per_process);
  g->xy_to_process = malloc(map_size * sizeof(int));
  g->rays_per_process = calloc(number_of_processes, sizeof(int));
  unsigned char *has_data = calloc(map_size, sizeof(unsigned char));
  cp_assert(g->xy_to_process != NULL && g->rays_per_process != NULL &&
            has_data != NULL);

  for (int c0 = 0; c0 < n0; c0++) {
    const int s0 = convert_c_index_to_shifted_index(c0, g->npts_global[0]);
    for (int c1 = 0; c1 < n1; c1++) {
      const int s1 = convert_c_index_to_shifted_index(c1, g->npts_global[1]);
      for (int c2 = 0; c2 < g->npts_global[2]; c2++) {
        const int s2 = convert_c_index_to_shifted_index(c2, g->npts_global[2]);
        if (g->use_halfspace && s0 == 0 && ((s1 == 0 && s2 > 0) || s1 > 0))
          continue;
        if (g->spherical && g->cutoff > 0.0) {
          const double gsq = squared_length_of_g_vector(
              (const int[3]){s0, s1, s2}, g->cell_info.dhmat);
          if (0.5 * gsq > g->cutoff)
            continue;
        }
        has_data[(size_t)c0 * n1 + c1] = 1;
        break;
      }
    }
  }

  const int ref_n0 = ref != NULL ? GRID_NPTS_GSPACE(ref)[0] : 0;
  const int ref_n1 = ref != NULL ? ref->npts_global[1] : 0;
  const int nz = g->npts_global[0];
  const int lbz = -(nz / 2);
  const int lby = -(n1 / 2);
  const int nz_ray = GRID_NPTS_GSPACE(g)[0];

  int rr_data = 0;
  for (int i = 1; i <= nz; i++) {
    if (g->use_halfspace && i > nz_ray)
      continue;
    const int sz = i - 1 + lbz;
    const int c0 = g->use_halfspace ? nz_ray - i : (sz < 0 ? sz + nz : sz);
    for (int j = 1; j <= n1; j++) {
      const int sy = j - 1 + lby;
      const int c1 = sy < 0 ? sy + n1 : sy;
      const size_t index = (size_t)c0 * n1 + c1;
      int process = -1;
      if (ref != NULL) {
        int z_ref = sz;
        if (ref->use_halfspace && z_ref > 0)
          z_ref = -z_ref;
        const int ref_cz = z_ref < 0 ? z_ref + ref->npts_global[0] : z_ref;
        const int ref_cy = sy < 0 ? sy + ref_n1 : sy;
        if (ref_cz >= 0 && ref_cz < ref->npts_global[0] && ref_cy >= 0 &&
            ref_cy < ref_n1) {
          const int j_ref = ref_cy + 1;
          const int i_ref = ref_cz + 1;
          if (ref->dist.yz_to_process != NULL) {
            process =
                ref->dist
                    .yz_to_process[(size_t)(i_ref - 1) * ref_n1 + j_ref - 1];
          } else {
            const int rc0 =
                ref->use_halfspace
                    ? abs(z_ref)
                    : (z_ref < 0 ? z_ref + ref->npts_global[0] : z_ref);
            const int rc1 = sy < 0 ? sy + ref_n1 : sy;
            if (rc0 >= 0 && rc0 < ref_n0 && rc1 >= 0 && rc1 < ref_n1) {
              if (ref->xy_to_process != NULL)
                process = ref->xy_to_process[(size_t)rc0 * ref_n1 + rc1];
              else if (ref->proc2local_gs != NULL) {
                for (int p = 0; p < number_of_processes; p++) {
                  if (rc0 >= ref->proc2local_gs[p][1][0] &&
                      rc0 < ref->proc2local_gs[p][1][0] +
                                ref->proc2local_gs[p][1][1] &&
                      rc1 >= ref->proc2local_gs[p][0][0] &&
                      rc1 < ref->proc2local_gs[p][0][0] +
                                ref->proc2local_gs[p][0][1]) {
                    process = p;
                    break;
                  }
                }
              }
            }
          }
        }
      }
      g->xy_to_process[index] = process;
      if (has_data[index] && process < 0) {
        process = rr_data % number_of_processes;
        rr_data++;
        g->xy_to_process[index] = process;
      }
      if (has_data[index] && process >= 0)
        g->rays_per_process[process]++;
    }
  }

  int rr_empty = 0;
  for (size_t index = 0; index < map_size; index++) {
    if (g->xy_to_process[index] >= 0)
      continue;
    g->xy_to_process[index] = rr_empty % number_of_processes;
    rr_empty++;
  }

  // Keep the in-plane mirror rays (c0,c1) <-> (c0,-c1) on the same process.
  // The legacy half-space stores the negative-z half, so filling the (+kz) r2c
  // buffer needs the stored entry at (-l,-m,-kz): both the y- and x-index are
  // mirrored.  The x mirror stays local inside a ray (full x is stored), but
  // the y mirror is a different ray and must be co-located.
  if (g->use_halfspace) {
    for (int c0 = 0; c0 < n0; c0++) {
      for (int c1 = 0; c1 < n1; c1++) {
        const int c1p = (n1 - c1) % n1;
        if (c1 >= c1p)
          continue;
        g->xy_to_process[(size_t)c0 * n1 + c1p] =
            g->xy_to_process[(size_t)c0 * n1 + c1];
      }
    }
    // Refresh the per-process ray counts after moving the mirror rays.
    memset(g->rays_per_process, 0, (size_t)number_of_processes * sizeof(int));
    for (size_t index = 0; index < map_size; index++)
      g->rays_per_process[g->xy_to_process[index]]++;
  }
  free(has_data);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid get yzp max.
 * \return Return value.
 ******************************************************************************/
int grid_get_yzp_max(const fft_grid_layout *g) {
  cp_assert(g != NULL);
  return g->dist.yzp_max;
}

/*******************************************************************************
 * \brief Grid get yzp.
 ******************************************************************************/
void grid_get_yzp(const fft_grid_layout *g, int *yzp) {
  cp_assert(g != NULL && yzp != NULL);
  const int nproc = cp_mpi_comm_size(g->comm);
  memcpy(yzp, g->dist.yzp,
         (size_t)2 * (size_t)g->dist.yzp_max * (size_t)nproc * sizeof(int));
}

/*******************************************************************************
 * \brief Grid get npts gs local.
 * \return Return value.
 ******************************************************************************/
int grid_get_npts_gs_local(const fft_grid_layout *g) {
  cp_assert(g != NULL);
  return g->npts_gs_local;
}

/*******************************************************************************
 * \brief Grid get index to fft.
 ******************************************************************************/
static void grid_get_index_to_fft(const fft_grid_layout *g, const int *g_hat,
                                  int *index_to_fft) {
  const int fft_timer_handle = fft_timer_start("grid_get_index_to_fft");

  cp_assert(g != NULL && g_hat != NULL && index_to_fft != NULL);
  const int nx = g->npts_global[2];
  const int ny = g->npts_global[1];
  const int nz = g->npts_global[0];
  const int nlocal = g->npts_gs_local;
  int *yzq = calloc((size_t)nz * ny, sizeof(int));
  cp_assert(yzq != NULL);

  for (int i = 0; i < nlocal; i++) {
    const int m = g_hat[3 * i + 1];
    const int n = g_hat[3 * i + 2];
    const int mp = m < 0 ? m + ny : m;
    const int np = n < 0 ? n + nz : n;
    yzq[(size_t)np * ny + mp] = 1;
    if (g->use_halfspace) {
      const int mn = m <= 0 ? -m : ny - m;
      const int nn = n <= 0 ? -n : nz - n;
      yzq[(size_t)nn * ny + mn] = 1;
    }
  }

  int is = 0;
  for (int n = 0; n < nz; n++)
    for (int m = 0; m < ny; m++)
      if (yzq[(size_t)n * ny + m] > 0)
        yzq[(size_t)n * ny + m] = is++;

  for (int i = 0; i < nlocal; i++) {
    int l = g_hat[3 * i];
    int m = g_hat[3 * i + 1];
    int n = g_hat[3 * i + 2];
    const int lp = l < 0 ? l + nx : l;
    const int mp = m < 0 ? m + ny : m;
    const int np = n < 0 ? n + nz : n;
    const size_t fft_index =
        (size_t)nx * (size_t)yzq[(size_t)np * ny + mp] + (size_t)lp;
    cp_assert(fft_index <= (size_t)INT_MAX);
    index_to_fft[2 * i] = (int)fft_index;
    index_to_fft[2 * i + 1] = -1;
    if (g->use_halfspace) {
      const int ln = l <= 0 ? -l : nx - l;
      const int mn = m <= 0 ? -m : ny - m;
      const int nn = n <= 0 ? -n : nz - n;
      const size_t mirror_index =
          (size_t)nx * (size_t)yzq[(size_t)nn * ny + mn] + (size_t)ln;
      cp_assert(mirror_index <= (size_t)INT_MAX);
      index_to_fft[2 * i + 1] = (int)mirror_index;
    }
  }

  free(yzq);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid get local index to ref grid.
 ******************************************************************************/
void grid_get_local_index_to_ref_grid(fft_grid_layout *g,
                                      const fft_grid_layout *ref,
                                      const int *g_hat, const int *ref_g_hat,
                                      int *local_index_to_ref_grid) {
  const int fft_timer_handle =
      fft_timer_start("grid_get_local_index_to_ref_grid");

  cp_assert(g != NULL && ref != NULL && g_hat != NULL && ref_g_hat != NULL &&
            local_index_to_ref_grid != NULL);
  const int nx = ref->npts_global[2];
  const int ny = ref->npts_global[1];
  const int nz = ref->npts_global[0];
  const int ox = (nx - 1) / 2;
  const int oy = (ny - 1) / 2;
  const int oz = (nz - 1) / 2;
  const int nref = ref->npts_gs_local;

  size_t table_size = 1;
  while (table_size < (size_t)2 * (size_t)nref)
    table_size <<= 1;
  long long *keys = malloc(table_size * sizeof(long long));
  int *values = malloc(table_size * sizeof(int));
  cp_assert(keys != NULL && values != NULL);
  for (size_t i = 0; i < table_size; i++)
    keys[i] = -1;

  for (int ref_index = 0; ref_index < nref; ref_index++) {
    const long long key =
        (((long long)(ref_g_hat[3 * ref_index + 2] + oz)) * ny +
         (ref_g_hat[3 * ref_index + 1] + oy)) *
            nx +
        (ref_g_hat[3 * ref_index] + ox);
    size_t pos = (size_t)((unsigned long long)key * 11400714819323198485ull) &
                 (table_size - 1);
    while (keys[pos] != -1)
      pos = (pos + 1) & (table_size - 1);
    keys[pos] = key;
    values[pos] = ref_index;
  }

  free(g->gspace.local_index_to_ref_grid);
  g->gspace.local_index_to_ref_grid =
      malloc((size_t)g->npts_gs_local * sizeof(int));
  cp_assert(g->gspace.local_index_to_ref_grid != NULL);
  for (int index = 0; index < g->npts_gs_local; index++) {
    const long long key = (((long long)(g_hat[3 * index + 2] + oz)) * ny +
                           (g_hat[3 * index + 1] + oy)) *
                              nx +
                          (g_hat[3 * index] + ox);
    size_t pos = (size_t)((unsigned long long)key * 11400714819323198485ull) &
                 (table_size - 1);
    while (keys[pos] != -1 && keys[pos] != key)
      pos = (pos + 1) & (table_size - 1);
    cp_assert(keys[pos] == key);
    g->gspace.local_index_to_ref_grid[index] = values[pos];
    local_index_to_ref_grid[index] = values[pos];
  }

  free(keys);
  free(values);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Computes the shifted integer frequency indices (l, m, n) of all local
 *        g-vectors from the stored C-indices. Result is in Fortran (3, n) order
 *        with l at row 1, m at row 2, n at row 3 (matching the PW convention).
 * \author Frederick Stein
 ******************************************************************************/
void grid_get_g_hat(const fft_grid_layout *g, int *g_hat) {
  const int fft_timer_handle = fft_timer_start("grid_get_g_hat");

  cp_assert(g != NULL && g_hat != NULL);
  // In the C layout npts_global and index_to_g are stored in (z, y, x) order.
  const int nz = g->npts_global[0];
  const int ny = g->npts_global[1];
  const int nx = g->npts_global[2];
  for (int i = 0; i < g->npts_gs_local; i++) {
    const int c0 = g->gspace.index_to_g[i][0]; // z (C convention)
    const int c1 = g->gspace.index_to_g[i][1]; // y
    const int c2 = g->gspace.index_to_g[i][2]; // x
    const int l = convert_c_index_to_shifted_index(c2, nx);
    const int m = convert_c_index_to_shifted_index(c1, ny);
    int n;
    if (g->use_halfspace) {
      if (g->props.z0_halfplane) {
        // Legacy representation: the stored set is the n<=0 half.  The r2c
        // buffer holds c0 = kz >= 0, so z>0 stored entries (c0>0) represent
        // n = -c0 and are conjugated in the r2c drivers.  The z=0 plane is
        // self-conjugate and is therefore stored directly (only G=0 is real).
        n = (c0 == 0) ? 0 : -c0;
      } else {
        // r2c convention: store the n=+c0 half directly.
        n = c0;
      }
    } else {
      n = convert_c_index_to_shifted_index(c0, nz);
    }
    g_hat[3 * i + 0] = l;
    g_hat[3 * i + 1] = m;
    g_hat[3 * i + 2] = n;
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Computes Cartesian g-vectors and their squared lengths from the
 *        shifted indices. Replicates the PW `pw_vec_length` arithmetic exactly.
 *        h_inv is the Fortran array cell_h_inv(3,3) in column-major order.
 * \author Frederick Stein
 ******************************************************************************/
static void grid_compute_g_vectors(const int *g_hat, const int ng,
                                   const double *h_inv, double *g_out,
                                   double *gsquared_out) {
  const int fft_timer_handle = fft_timer_start("grid_compute_g_vectors");

  cp_assert(g_hat != NULL && h_inv != NULL && g_out != NULL);
  const double twopi = 2.0 * acos(-1.0);
  for (int p = 0; p < ng; p++) {
    const double l = (double)g_hat[3 * p + 0];
    const double m = (double)g_hat[3 * p + 1];
    const double n = (double)g_hat[3 * p + 2];
    // length_x = l*h_inv(1,1) + m*h_inv(2,1) + n*h_inv(3,1), etc.
    double lx =
        l * h_inv[0 + 0 * 3] + m * h_inv[1 + 0 * 3] + n * h_inv[2 + 0 * 3];
    double ly =
        l * h_inv[0 + 1 * 3] + m * h_inv[1 + 1 * 3] + n * h_inv[2 + 1 * 3];
    double lz =
        l * h_inv[0 + 2 * 3] + m * h_inv[1 + 2 * 3] + n * h_inv[2 + 2 * 3];
    if (l == 0.0 && m == 0.0 && n == 0.0) {
      lx = 0.0;
      ly = 0.0;
      lz = 0.0;
    }
    lx *= twopi;
    ly *= twopi;
    lz *= twopi;
    g_out[3 * p + 0] = lx;
    g_out[3 * p + 1] = ly;
    g_out[3 * p + 2] = lz;
    if (gsquared_out != NULL)
      gsquared_out[p] = lx * lx + ly * ly + lz * lz;
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Local (non-distributed) g_hatmap, replicating pw_grid_create_ghatmap's
 *        local branch. g_hat is Fortran (3, ng); ghatmap is Fortran (ng,
 * nmaps).
 * \author Frederick Stein
 ******************************************************************************/
static void grid_get_local_ghatmap(const int *g_hat, const int ng,
                                   const int nmaps, const int npts[3],
                                   int *ghatmap) {
  const int fft_timer_handle = fft_timer_start("grid_get_local_ghatmap");

  cp_assert(g_hat != NULL && ghatmap != NULL);
  const int nx = npts[0];
  const int ny = npts[1];
  const int nz = npts[2];
  for (int p = 0; p < ng; p++) {
    int l = g_hat[3 * p + 0];
    int m = g_hat[3 * p + 1];
    int n = g_hat[3 * p + 2];
    int lp = l < 0 ? l + nx : l;
    int mp = m < 0 ? m + ny : m;
    int np = n < 0 ? n + nz : n;
    ghatmap[p] = fft_grid_layout_checked_int(
        (size_t)lp + (size_t)nx * ((size_t)mp + (size_t)ny * (size_t)np));
    if (nmaps > 1) {
      lp = (l <= 0) ? -l : nx - l;
      mp = (m <= 0) ? -m : ny - m;
      np = (n <= 0) ? -n : nz - n;
      ghatmap[ng + p] = fft_grid_layout_checked_int(
          (size_t)lp + (size_t)nx * ((size_t)mp + (size_t)ny * (size_t)np));
    }
  }
  fft_stop_timer(fft_timer_handle);
}

static long z0_cart_index(const int bounds[3][2], const bool swap, const int c0,
                          const int c1, const int c2) {
  if (swap)
    return ((long)(c1 - bounds[1][0]) * bounds[2][1] + (c2 - bounds[2][0])) *
               bounds[0][1] +
           (c0 - bounds[0][0]);
  return ((long)(c0 - bounds[0][0]) * bounds[1][1] + (c1 - bounds[1][0])) *
             bounds[2][1] +
         (c2 - bounds[2][0]);
}

/*******************************************************************************
 * \brief Build the conjugate mirror map for the stored half of the z=0 plane.
 *
 * The half-space g-space layout stores only half of the z=0 plane (matching the
 * legacy Fortran backend).  The real-to-complex inverse FFT nevertheless
 * requires the complete z=0 plane.  For every stored z=0 point whose in-plane
 * mirror (-m,-l) is not stored, record the local buffer index of the mirror so
 * that the c2r driver can fill it with the complex conjugate of the stored
 * value.  This works on the local buffer; mirrors that live on another process
 * (distributed half-space layouts) are skipped here.
 ******************************************************************************/
static void build_z0_mirror_maps(fft_grid_layout *g) {
  const int fft_timer_handle = fft_timer_start("build_z0_mirror_maps");

  cp_assert(g != NULL);
  /* The z=0 mirror maps may be cached on the device from a previous grid. */
  if (g->gspace.index_to_cart_z0 != NULL)
    fft_gpu_map_cache_invalidate_range(
        (const int *)g->gspace.index_to_cart_z0,
        2 * (size_t)imax(g->gspace.number_of_z0_gs_points, 0));
  if (g->gspace.index_to_ray_z0 != NULL)
    fft_gpu_map_cache_invalidate_range(
        (const int *)g->gspace.index_to_ray_z0,
        2 * (size_t)imax(g->gspace.number_of_ray_z0_points, 0));
  free(g->gspace.index_to_cart_z0);
  free(g->gspace.index_to_ray_z0);
  g->gspace.index_to_cart_z0 = NULL;
  g->gspace.index_to_ray_z0 = NULL;
  g->gspace.number_of_z0_gs_points = 0;
  g->gspace.number_of_ray_z0_points = 0;
  if (!g->use_halfspace || !g->props.z0_halfplane) {
    fft_stop_timer(fft_timer_handle);
    return;
  }

  const int n0 = GRID_NPTS_GSPACE(g)[0];
  const int ny = g->npts_global[1];
  const int nx = g->npts_global[2];
  const int me = cp_mpi_comm_rank(g->comm);

  int count = 0;
  for (int i = 0; i < g->npts_gs_local; i++)
    if (g->gspace.index_to_g[i][0] == 0 && g->gspace.index_to_g[i][0] < n0)
      count++;
  if (count == 0) {
    fft_stop_timer(fft_timer_handle);
    return;
  }

  if (g->ray_distribution) {
    unsigned char *stored =
        calloc((size_t)ny * (size_t)nx, sizeof(unsigned char));
    cp_assert(stored != NULL);
    for (int i = 0; i < g->npts_gs_local; i++)
      if (g->gspace.index_to_g[i][0] == 0)
        stored[(size_t)g->gspace.index_to_g[i][1] * nx +
               g->gspace.index_to_g[i][2]] = 1;
    int (*z0)[2] = malloc((size_t)count * sizeof(int[2]));
    cp_assert(z0 != NULL);
    int nz0 = 0;
    for (int i = 0; i < g->npts_gs_local; i++) {
      if (g->gspace.index_to_g[i][0] != 0)
        continue;
      const int c1 = g->gspace.index_to_g[i][1];
      const int c2 = g->gspace.index_to_g[i][2];
      const int c1p = (ny - c1) % ny;
      const int c2p = (nx - c2) % nx;
      if (c1p == c1 && c2p == c2)
        continue;
      if (g->xy_to_process != NULL && g->xy_to_process[(size_t)c1p] != me)
        continue;
      if (stored[(size_t)c1p * nx + c2p])
        continue;
      const size_t ray = (size_t)g->dist.xy_to_ray[(size_t)c1p];
      z0[nz0][0] = i;
      z0[nz0][1] = fft_grid_layout_checked_int(ray * (size_t)nx +
                                               (size_t)c2p);
      nz0++;
    }
    free(stored);
    g->gspace.index_to_ray_z0 = z0;
    g->gspace.number_of_ray_z0_points = nz0;
    {
      fft_stop_timer(fft_timer_handle);
      return;
    }
  }

  const int (*bounds)[2] = g->proc2local_gs[me];
  int b[3][2];
  for (int d = 0; d < 3; d++) {
    b[d][0] = bounds[d][0];
    b[d][1] = bounds[d][1];
  }
  const long size = (long)b[0][1] * b[1][1] * b[2][1];
  if (size <= 0) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  const bool swap =
      g->props.use_mpi_backend && g->proc_grid[0] > 1 && g->proc_grid[1] == 1;
  unsigned char *stored = calloc((size_t)size, sizeof(unsigned char));
  cp_assert(stored != NULL);
  for (int i = 0; i < g->npts_gs_local; i++) {
    if (g->gspace.index_to_g[i][0] != 0)
      continue;
    const long cart = z0_cart_index(b, swap, 0, g->gspace.index_to_g[i][1],
                                    g->gspace.index_to_g[i][2]);
    if (cart >= 0 && cart < size)
      stored[cart] = 1;
  }
  int (*z0)[2] = malloc((size_t)count * sizeof(int[2]));
  cp_assert(z0 != NULL);
  int nz0 = 0;
  for (int i = 0; i < g->npts_gs_local; i++) {
    if (g->gspace.index_to_g[i][0] != 0)
      continue;
    const int c1 = g->gspace.index_to_g[i][1];
    const int c2 = g->gspace.index_to_g[i][2];
    const int c1p = (ny - c1) % ny;
    const int c2p = (nx - c2) % nx;
    if (c1p == c1 && c2p == c2)
      continue;
    const long target = z0_cart_index(b, swap, 0, c1p, c2p);
    if (target < 0 || target >= size)
      continue;
    if (stored[target])
      continue;
    z0[nz0][0] = i;
    z0[nz0][1] = (int)target;
    nz0++;
  }
  free(stored);
  g->gspace.index_to_cart_z0 = z0;
  g->gspace.number_of_z0_gs_points = nz0;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid include g vector.
 * \return Return value.
 ******************************************************************************/
static inline bool grid_include_g_vector(const fft_grid_layout *g,
                                         const int c[3], const int me,
                                         const bool check_owner,
                                         double *gsq_out) {
  const int n0 = g->npts_global[0];
  const int n1 = g->npts_global[1];
  const int n2 = g->npts_global[2];
  if (check_owner && g->xy_to_process[(size_t)c[0] * n1 + c[1]] != me)
    return false;
  const int s0 =
      g->use_halfspace ? c[0] : convert_c_index_to_shifted_index(c[0], n0);
  const int s1 = convert_c_index_to_shifted_index(c[1], n1);
  if (g->use_halfspace &&
      ((n0 % 2 == 0 && s0 == n0 / 2) || (n1 % 2 == 0 && s1 == -(n1 / 2))))
    return false;
  const int s2 = convert_c_index_to_shifted_index(c[2], n2);
  if (g->use_halfspace && g->props.z0_halfplane && s0 == 0 &&
      ((s1 == 0 && s2 > 0) || s1 > 0))
    return false;
  const double gsq = squared_length_of_g_vector((const int[3]){s0, s1, s2},
                                                g->cell_info.dhmat);
  if (g->spherical && g->cutoff > 0.0 && 0.5 * gsq > g->cutoff)
    return false;
  if (gsq_out != NULL)
    *gsq_out = gsq;
  return true;
}

/*******************************************************************************
 * \brief Grid generate local g space.
 * \return Return value.
 ******************************************************************************/
int grid_generate_local_g_space(fft_grid_layout *g) {
  const int fft_timer_handle = fft_timer_start("grid_generate_local_g_space");

  cp_assert(g != NULL);
  cp_assert(!g->ray_distribution);
  // Direct g-space-sum-only grids (fft_usage=.FALSE.) use the legacy half z=0
  // plane; FFT grids keep the complete z=0 plane.
  g->props.z0_halfplane = g->use_halfspace && !g->props.fft_usage;
  cp_assert(cp_mpi_comm_size(g->comm) == 1);
  const int ny = g->npts_global[1];
  const int nx = g->npts_global[2];
  const int n0 = GRID_NPTS_GSPACE(g)[0];
  const int me = cp_mpi_comm_rank(g->comm);

  int nlocal = 0;
  for (int c0 = 0; c0 < n0; c0++) {
    for (int c1 = 0; c1 < ny; c1++) {
      for (int c2 = 0; c2 < nx; c2++) {
        const int c[3] = {c0, c1, c2};
        if (grid_include_g_vector(g, c, me, false, NULL))
          nlocal++;
      }
    }
  }

  const size_t nalloc = (size_t)imax(nlocal, 1);
  int (*index_to_g)[3] = malloc(nalloc * sizeof(int[3]));
  double *gsquared = malloc(nalloc * sizeof(double));
  cp_assert(index_to_g != NULL && gsquared != NULL);

  nlocal = 0;
  for (int c0 = 0; c0 < n0; c0++) {
    for (int c1 = 0; c1 < ny; c1++) {
      for (int c2 = 0; c2 < nx; c2++) {
        const int c[3] = {c0, c1, c2};
        double gsq;
        if (!grid_include_g_vector(g, c, me, false, &gsq))
          continue;
        index_to_g[nlocal][0] = c0;
        index_to_g[nlocal][1] = c1;
        index_to_g[nlocal][2] = c2;
        gsquared[nlocal] = gsq;
        nlocal++;
      }
    }
  }

  /* The index/ray arrays replaced below may have cached device copies in the
   * GPU map cache; invalidate them before releasing the old host maps. */
  grid_invalidate_device_maps(g);
  free(g->gspace.index_to_g);
  free(g->index_to_gsquared);
  g->npts_gs_local = nlocal;
  g->gspace.index_to_g = index_to_g;
  g->index_to_gsquared = gsquared;

  sort_g_vectors(g);

  int number_of_positive_gs_points = 0;
  for (int index = 0; index < nlocal; index++)
    number_of_positive_gs_points += g->gspace.index_to_g[index][0] < n0;
  g->gspace.number_of_positive_gs_points = number_of_positive_gs_points;
  g->gspace.number_of_negative_gs_points =
      nlocal - number_of_positive_gs_points;

  int (*bounds_gs)[2] = g->proc2local_gs[me];
  fft_lib_free_int(g->gspace.index_to_cart);
  fft_lib_free_int(g->gspace.index_to_cart_pos);
  fft_lib_free_int(g->gspace.index_to_cart_neg);
  free(g->gspace.index_to_cart_z0);
  free(g->gspace.index_to_ray_z0);
  g->gspace.index_to_cart_z0 = NULL;
  g->gspace.index_to_ray_z0 = NULL;
  g->gspace.number_of_z0_gs_points = 0;
  g->gspace.number_of_ray_z0_points = 0;
  free(g->gspace.index_to_ray);
  free(g->gspace.index_to_ray_pos);
  free(g->gspace.index_to_ray_neg);
  g->gspace.index_to_ray = NULL;
  g->gspace.index_to_ray_pos = NULL;
  g->gspace.index_to_ray_neg = NULL;

  if (g->use_halfspace) {
    g->gspace.index_to_cart = NULL;
    g->gspace.index_to_cart_pos = fft_lib_allocate_int_zeroed(
        (size_t)(g->gspace.number_of_positive_gs_points) * (sizeof(int[2])));
    g->gspace.index_to_cart_neg = fft_lib_allocate_int_zeroed(
        (size_t)(g->gspace.number_of_negative_gs_points) * (sizeof(int[2])));
    int positive_index = 0;
    int negative_index = 0;
    for (int index = 0; index < nlocal; index++) {
      int *index_g = g->gspace.index_to_g[index];
      if (index_g[0] < n0) {
        g->gspace.index_to_cart_pos[positive_index][0] = index;
        const size_t cart =
          ((size_t)(index_g[0] - bounds_gs[0][0]) *
               (size_t)bounds_gs[1][1] +
           (size_t)(index_g[1] - bounds_gs[1][0])) *
              (size_t)bounds_gs[2][1] +
          (size_t)(index_g[2] - bounds_gs[2][0]);
        g->gspace.index_to_cart_pos[positive_index][1] =
            fft_grid_layout_checked_int(cart);
        positive_index++;
      } else {
        g->gspace.index_to_cart_neg[negative_index][0] = index;
        const size_t cart =
            ((size_t)((g->npts_global[0] - index_g[0]) % g->npts_global[0] -
                      bounds_gs[0][0]) *
                 (size_t)bounds_gs[1][1] +
             (size_t)((g->npts_global[1] - index_g[1]) % g->npts_global[1] -
                      bounds_gs[1][0])) *
                (size_t)bounds_gs[2][1] +
            (size_t)((g->npts_global[2] - index_g[2]) %
                         g->npts_global[2] -
                     bounds_gs[2][0]);
        g->gspace.index_to_cart_neg[negative_index][1] =
            fft_grid_layout_checked_int(cart);
        negative_index++;
      }
    }
  } else {
    g->gspace.index_to_cart =
        fft_lib_allocate_int_zeroed((size_t)((size_t)nlocal) * (sizeof(int)));
    g->gspace.index_to_cart_pos = NULL;
    g->gspace.index_to_cart_neg = NULL;
    for (int index = 0; index < nlocal; index++) {
      int *index_g = g->gspace.index_to_g[index];
      const size_t cart =
          ((size_t)(index_g[0] - bounds_gs[0][0]) *
               (size_t)bounds_gs[1][1] +
           (size_t)(index_g[1] - bounds_gs[1][0])) *
              (size_t)bounds_gs[2][1] +
          (size_t)(index_g[2] - bounds_gs[2][0]);
      g->gspace.index_to_cart[index] = fft_grid_layout_checked_int(cart);
    }
  }

  free(g->gspace.local_index_to_ref_grid);
  g->gspace.local_index_to_ref_grid = malloc((size_t)nlocal * sizeof(int));
  cp_assert(g->gspace.local_index_to_ref_grid != NULL);
  for (int index = 0; index < nlocal; index++)
    g->gspace.local_index_to_ref_grid[index] = index;
  build_z0_mirror_maps(g);
  {
    fft_stop_timer(fft_timer_handle);
    return 0;
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid generate g space.
 * \return Return value.
 ******************************************************************************/
static int grid_generate_g_space(fft_grid_layout *g) {
  const int fft_timer_handle = fft_timer_start("grid_generate_g_space");

  cp_assert(g != NULL);
  g->props.z0_halfplane = false;
  if (!g->ray_distribution && g->xy_to_process == NULL) {
    cp_assert(g->gspace.index_to_g != NULL && g->index_to_gsquared != NULL);
    {
      fft_stop_timer(fft_timer_handle);
      return 0;
    }
  }
  // FFT grids keep the complete z=0 plane; only direct-sum grids use the
  // legacy half z=0 plane.  This matches the reference (FFT_new_backend)
  // rounding for Fist/SPME.
  g->props.z0_halfplane = g->use_halfspace && !g->props.fft_usage;
  cp_assert(g->xy_to_process != NULL);
  const int n0 = GRID_NPTS_GSPACE(g)[0];
  const int n1 = g->npts_global[1];
  const int n2 = g->npts_global[2];
  const int me = cp_mpi_comm_rank(g->comm);
  const size_t map_size = (size_t)n0 * n1;

  int nlocal = 0;
  for (int c0 = 0; c0 < n0; c0++) {
    for (int c1 = 0; c1 < n1; c1++) {
      for (int c2 = 0; c2 < n2; c2++) {
        const int c[3] = {c0, c1, c2};
        if (grid_include_g_vector(g, c, me, true, NULL))
          nlocal++;
      }
    }
  }

  const size_t nalloc = (size_t)imax(nlocal, 1);
  int (*index_to_g)[3] = malloc(nalloc * sizeof(int[3]));
  double *gsquared = malloc(nalloc * sizeof(double));
  cp_assert(index_to_g != NULL && gsquared != NULL);

  nlocal = 0;
  for (int c0 = 0; c0 < n0; c0++) {
    for (int c1 = 0; c1 < n1; c1++) {
      for (int c2 = 0; c2 < n2; c2++) {
        const int c[3] = {c0, c1, c2};
        double gsq;
        if (!grid_include_g_vector(g, c, me, true, &gsq))
          continue;
        index_to_g[nlocal][0] = c0;
        index_to_g[nlocal][1] = c1;
        index_to_g[nlocal][2] = c2;
        gsquared[nlocal] = gsq;
        nlocal++;
      }
    }
  }

  int *mapping = malloc(map_size * sizeof(int));
  cp_assert(mapping != NULL);
  memcpy(mapping, g->xy_to_process, map_size * sizeof(int));
  const int status = grid_enable_ray_distribution_internal(
      g, mapping, nlocal, (const int (*)[3])index_to_g, gsquared, false, true);
  free(mapping);
  free(index_to_g);
  free(gsquared);
  {
    fft_stop_timer(fft_timer_handle);
    return status;
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid set spherical.
 ******************************************************************************/
void grid_set_spherical(fft_grid_layout *g, const bool spherical) {
  cp_assert(g != NULL);
  g->spherical = spherical;
}

/*******************************************************************************
 * \brief Grid create local layout.
 ******************************************************************************/
void grid_create_local_layout(fft_grid_layout **fft_grid,
                              const cp_mpi_comm_t comm,
                              const int npts_global[3]) {
  const int fft_timer_handle = fft_timer_start("grid_create_local_layout");

  cp_assert(fft_grid != NULL);
  fft_grid_layout *g = calloc(1, sizeof(fft_grid_layout));
  cp_assert(g != NULL);
  g->ref_counter = 1;
  memcpy(g->npts_global, npts_global, 3 * sizeof(int));
  g->use_halfspace = false;
  g->props.fft_usage = true;
  g->spherical = false;
  g->cutoff = 0.0;
  g->ray_distribution = false;
  g->npts_gs_local = 0;
  g->gspace.g_arrays_materialized = false;
  // Match the historical local-grid defaults: zero cell metrics, orthorhombic.
  g->cell_info.orthorhombic = true;

  int dims[2] = {1, 1};
  int periodic[2] = {1, 1};
  g->proc_grid[0] = 1;
  g->proc_grid[1] = 1;
  g->comm = cp_mpi_cart_create(comm, 2, dims, periodic, false);
  cp_mpi_cart_get(g->comm, 2, g->proc_grid, periodic, g->dist.proc_coords);
  g->sub_comm[0] = cp_mpi_cart_sub(g->comm, (const int[2]){1, 0});
  g->sub_comm[1] = cp_mpi_cart_sub(g->comm, (const int[2]){0, 1});

  *fft_grid = g;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid create extended copy.
 ******************************************************************************/
void grid_create_extended_copy(fft_grid_layout **fft_grid,
                               const fft_grid_layout *fft_grid_ref) {
  const int fft_timer_handle = fft_timer_start("grid_create_extended_copy");

  cp_assert(fft_grid != NULL && fft_grid_ref != NULL);
  fft_grid_layout *g = calloc(1, sizeof(fft_grid_layout));
  cp_assert(g != NULL);
  g->ref_counter = 1;
  g->ray_distribution = false;
  g->use_halfspace = fft_grid_ref->use_halfspace;
  g->props.fft_usage = fft_grid_ref->props.fft_usage;
  g->props.z0_halfplane = fft_grid_ref->props.z0_halfplane;
  g->spherical = false;
  g->cutoff = fft_grid_ref->cutoff;
  for (int d = 0; d < 3; d++)
    g->npts_global[d] = fft_grid_ref->npts_global[d] + 1;

  g->proc_grid[0] = fft_grid_ref->proc_grid[0];
  g->proc_grid[1] = fft_grid_ref->proc_grid[1];
  int periodic[2] = {1, 1};
  g->comm =
      cp_mpi_cart_create(fft_grid_ref->comm, 2, g->proc_grid, periodic, false);
  cp_mpi_cart_get(g->comm, 2, g->proc_grid, periodic, g->dist.proc_coords);
  g->sub_comm[0] = cp_mpi_cart_sub(g->comm, (const int[2]){1, 0});
  g->sub_comm[1] = cp_mpi_cart_sub(g->comm, (const int[2]){0, 1});

  // Reuse the reference process mapping so that saved ownership maps (e.g.
  // pos_of_x) stay consistent with the reference grid's communicator, then
  // extend the range that owns the previous upper x boundary by one point.
  const int np = cp_mpi_comm_size(g->comm);
  g->proc2local_rs = malloc((size_t)6 * np * sizeof(int));
  g->proc2local_ms = malloc((size_t)6 * np * sizeof(int));
  g->proc2local_gs = malloc((size_t)6 * np * sizeof(int));
  cp_assert(g->proc2local_rs != NULL && g->proc2local_ms != NULL &&
            g->proc2local_gs != NULL);
  memcpy(g->proc2local_rs, fft_grid_ref->proc2local_rs,
         (size_t)6 * np * sizeof(int));
  memcpy(g->proc2local_ms, fft_grid_ref->proc2local_ms,
         (size_t)6 * np * sizeof(int));
  memcpy(g->proc2local_gs, fft_grid_ref->proc2local_gs,
         (size_t)6 * np * sizeof(int));
  for (int p = 0; p < np; p++) {
    for (int d = 0; d < 3; d++) {
      if (g->proc2local_rs[p][d][0] + g->proc2local_rs[p][d][1] ==
          fft_grid_ref->npts_global[d])
        g->proc2local_rs[p][d][1] += 1;
    }
  }

  // Copy cell metrics (verbatim, except volume which scales with point count).
  g->cell_info = fft_grid_ref->cell_info;
  int64_t np_in = (int64_t)fft_grid_ref->npts_global[0] *
                  (int64_t)fft_grid_ref->npts_global[1] *
                  (int64_t)fft_grid_ref->npts_global[2];
  int64_t np_out = (int64_t)g->npts_global[0] * (int64_t)g->npts_global[1] *
                   (int64_t)g->npts_global[2];
  g->cell_info.volume =
      fft_grid_ref->cell_info.volume * ((double)np_out / (double)np_in);

  g->npts_gs_local = 0;
  g->gspace.g_arrays_materialized = false;

  *fft_grid = g;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid create fft grid layout internal.
 ******************************************************************************/
static void grid_create_fft_grid_layout_internal(
    fft_grid_layout **fft_grid, const cp_mpi_comm_t comm,
    const int npts_global[3], const double hmat[3][3], const bool use_halfspace,
    const bool spherical, const double cutoff, const int *pgrid_guess,
    const int *external_local_bounds, const int blocked_policy,
    const bool decide_ray, const bool use_ray_distribution,
    const bool fft_usage) {
  const int handle = fft_timer_start("create_grid_layout");
  fft_grid_layout *my_fft_grid = NULL;
  if (*fft_grid != NULL) {
    my_fft_grid = *fft_grid;
    grid_free_fft_grid_layout(*fft_grid);
  }
  my_fft_grid = calloc(1, sizeof(fft_grid_layout));

  const int number_of_processes = cp_mpi_comm_size(comm);
  const int my_process = cp_mpi_comm_rank(comm);

  my_fft_grid->ref_counter = 1;
  my_fft_grid->ray_distribution = false;

  my_fft_grid->use_halfspace = use_halfspace;
  my_fft_grid->props.fft_usage = fft_usage;
  memcpy(my_fft_grid->npts_global, npts_global, 3 * sizeof(int));
  // The Fortran interface passes the inverse cell matrix (dh_inv).
  for (int dir = 0; dir < 3; dir++)
    for (int dir2 = 0; dir2 < 3; dir2++)
      my_fft_grid->cell_info.dhmat[dir][dir2] = hmat[dir][dir2];
  compute_cell_info(&my_fft_grid->cell_info, npts_global);
  my_fft_grid->cutoff = cutoff;

  int periodic[2] = {1, 1};

  if (external_local_bounds != NULL) {
    // Check whether the externally provided bounds are valid
    // First, collect the bounds
    int *all_bounds = malloc(6 * number_of_processes * sizeof(int));
    cp_mpi_allgather_int(external_local_bounds, 6, all_bounds, 6, comm);
    // Align the lower bound to 0
    int lower_bound[3] = {0, 0, 0};
    for (int dir = 0; dir < 3; dir++)
      lower_bound[dir] = all_bounds[2 * dir];
    for (int process = 0; process < number_of_processes; process++) {
      for (int dir = 0; dir < 3; dir++)
        lower_bound[dir] =
            imin(lower_bound[dir], all_bounds[6 * process + 2 * dir]);
    }
    // Shift the bounds by the lowest element in each direction
    // and ensure the size of each chunk to be at least 0
    // Check whether the bounds lay within of the global bounds and the
    // x-coordinate is local Check whether we cover the whole space
    long int total_number_of_elements = 0;
    for (int process = 0; process < number_of_processes; process++) {
      for (int dir = 0; dir < 3; dir++) {
        all_bounds[6 * process + 2 * dir] -= lower_bound[dir];
        all_bounds[6 * process + 2 * dir + 1] -= lower_bound[dir];
        if (all_bounds[6 * process + 2 * dir] >
            all_bounds[6 * process + 2 * dir + 1])
          all_bounds[6 * process + 2 * dir + 1] =
              all_bounds[6 * process + 2 * dir] - 1;
        cp_assert(
            all_bounds[6 * process + 2 * dir + 1] < npts_global[dir] &&
            "Some externally provided bounds do not lay within the actual "
            "range");
      }
      cp_assert(all_bounds[6 * process] == 0 &&
                all_bounds[6 * process + 1] == npts_global[0] - 1 &&
                "The most outer index needs to be local!");
      total_number_of_elements += ((long int)all_bounds[6 * process + 1] -
                                   all_bounds[6 * process] + 1) *
                                  ((long int)all_bounds[6 * process + 3] -
                                   all_bounds[6 * process + 2] + 1) *
                                  ((long int)all_bounds[6 * process + 5] -
                                   all_bounds[6 * process + 4] + 1);
    }
    cp_assert(total_number_of_elements ==
                  (long int)npts_global[0] * npts_global[1] * npts_global[2] &&
              "In real-space, we must cover the whole 3D space");
    // Check whether the bounds of two processes either overlap or are different
    // in each direction
    for (int process1 = 0; process1 < number_of_processes; process1++) {
      for (int process2 = process1 + 1; process2 < number_of_processes;
           process2++) {
        for (int dir = 0; dir < 3; dir++) {
          cp_assert((all_bounds[6 * process1 + 2 * dir] >
                         all_bounds[6 * process2 + 2 * dir + 1] ||
                     all_bounds[6 * process1 + 2 * dir + 1] <
                         all_bounds[6 * process2 + 2 * dir] ||
                     (all_bounds[6 * process1 + 2 * dir] ==
                          all_bounds[6 * process2 + 2 * dir] &&
                      all_bounds[6 * process1 + 2 * dir + 1] ==
                          all_bounds[6 * process2 + 2 * dir + 1])) &&
                    "Bounds between two processes in each direction need to be "
                    "non-overlapping or identical!");
        }
        // Ensure bounds of different processes do not match or else the length
        // in at least one direction is zero
        cp_assert(
            (memcmp(all_bounds + 6 * process1, all_bounds + 6 * process2,
                    6 * sizeof(int)) != 0 ||
             all_bounds[6 * process1] > all_bounds[6 * process1 + 1] ||
             all_bounds[6 * process1 + 2] > all_bounds[6 * process1 + 3] ||
             all_bounds[6 * process1 + 4] > all_bounds[6 * process1 + 5]) &&
            "Two different processes need to have different bounds and not "
            "carry any data!");
      }
    }
    // Determine the underlying process grid
    // We loop over all processes and find the ranges of each process row
    int *starts_first_dimension = malloc(number_of_processes * sizeof(int));
    int size_of_first_dimension = 0;
    int current_first_position = 0;
    while (current_first_position < npts_global[2]) {
      for (int process = 0; process < number_of_processes; process++) {
        if (current_first_position == all_bounds[6 * process + 4]) {
          cp_assert(size_of_first_dimension < number_of_processes);
          starts_first_dimension[size_of_first_dimension] =
              current_first_position;
          size_of_first_dimension++;
          current_first_position = all_bounds[6 * process + 5] + 1;
        }
      }
    }
    // Next, for the other direction
    int *starts_second_dimension = malloc(number_of_processes * sizeof(int));
    int size_of_second_dimension = 0;
    int current_second_position = 0;
    while (current_second_position < npts_global[1]) {
      for (int process = 0; process < number_of_processes; process++) {
        if (current_second_position == all_bounds[6 * process + 2]) {
          cp_assert(size_of_second_dimension < number_of_processes);
          starts_second_dimension[size_of_second_dimension] =
              current_second_position;
          size_of_second_dimension++;
          current_second_position = all_bounds[6 * process + 3] + 1;
        }
      }
    }
    cp_assert(size_of_first_dimension * size_of_second_dimension ==
                  number_of_processes &&
              "Incorrectly determined process grid! This should not happen!");
    my_fft_grid->proc_grid[0] = size_of_first_dimension;
    my_fft_grid->proc_grid[1] = size_of_second_dimension;

    // Attempt a trivial mapping
    int proc_coord_1 = -1;
    int proc_coord_2 = -1;
    for (int proc_coord = 0; proc_coord < size_of_first_dimension;
         proc_coord++) {
      if (all_bounds[6 * my_process + 4] ==
          starts_first_dimension[proc_coord]) {
        proc_coord_1 = proc_coord;
        break;
      }
    }
    cp_assert(proc_coord_1 >= 0 && "Lower bound in z-direction not found");
    for (int proc_coord = 0; proc_coord < size_of_second_dimension;
         proc_coord++) {
      if (all_bounds[6 * my_process + 2] ==
          starts_second_dimension[proc_coord]) {
        proc_coord_2 = proc_coord;
        break;
      }
    }
    cp_assert(proc_coord_2 >= 0 && "Lower bound in y-direction not found");
    // The trivial mapping is currently required.
    cp_assert(all_bounds[6 * my_process + 4] ==
                  starts_first_dimension[proc_coord_1] &&
              all_bounds[6 * my_process + 2] ==
                  starts_second_dimension[proc_coord_2] &&
              "Nontrivial mapping NYI");
    my_fft_grid->comm =
        cp_mpi_cart_create(comm, 2, my_fft_grid->proc_grid, periodic, true);

    free(starts_first_dimension);
    free(starts_second_dimension);

    cp_mpi_cart_get(my_fft_grid->comm, 2, my_fft_grid->proc_grid, periodic,
                    my_fft_grid->dist.proc_coords);

    my_fft_grid->sub_comm[0] =
        cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){1, 0});
    my_fft_grid->sub_comm[1] =
        cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){0, 1});
    cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[0]) ==
              my_fft_grid->proc_grid[0]);
    cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[1]) ==
              my_fft_grid->proc_grid[1]);

    setup_proc2local(my_fft_grid, all_bounds);
    free(all_bounds);
  } else {
    fft_choose_proc_grid(number_of_processes, npts_global, pgrid_guess,
                         my_fft_grid->proc_grid);
    cp_assert(my_fft_grid->proc_grid[0] > 0 && my_fft_grid->proc_grid[1] > 0 &&
              my_fft_grid->proc_grid[0] * my_fft_grid->proc_grid[1] ==
                  number_of_processes);

    my_fft_grid->comm =
        cp_mpi_cart_create(comm, 2, my_fft_grid->proc_grid, periodic, true);

    cp_mpi_cart_get(my_fft_grid->comm, 2, my_fft_grid->proc_grid, periodic,
                    my_fft_grid->dist.proc_coords);

    my_fft_grid->sub_comm[0] =
        cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){1, 0});
    my_fft_grid->sub_comm[1] =
        cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){0, 1});
    cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[0]) ==
              my_fft_grid->proc_grid[0]);
    cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[1]) ==
              my_fft_grid->proc_grid[1]);

    setup_proc2local(my_fft_grid, NULL);
  }

  // Decide on the ray format only after the process grid is finalized.
  if (decide_ray)
    my_fft_grid->ray_distribution = grid_use_ray_distribution(
        number_of_processes, my_fft_grid->proc_grid[0],
        my_fft_grid->proc_grid[1], spherical, use_halfspace, blocked_policy);
  else
    my_fft_grid->ray_distribution = use_ray_distribution;

  // For distributed ray grids the g-space is (re)generated later by
  // grid_distribute_g_space, so skip the provisional generation/sort here.
  const bool defer_gspace =
      decide_ray && number_of_processes > 1 && my_fft_grid->ray_distribution;
  if (!defer_gspace) {
    int (*bounds_gs)[2] = my_fft_grid->proc2local_gs[my_process];

    const size_t positive_gs_points =
        (size_t)bounds_gs[0][1] * (size_t)bounds_gs[1][1] *
        (size_t)bounds_gs[2][1];
    size_t negative_gs_points = 0;
    if (use_halfspace) {
      // If this process carries data from the first element or independently
      // the half index in x-direction, we need to subtract the number of
      // related elements
      int number_of_x_elements = bounds_gs[0][1];
      if (bounds_gs[0][1] > 0) {
        if (bounds_gs[0][0] == 0)
          number_of_x_elements--;
        if (npts_global[0] % 2 == 0 &&
            bounds_gs[0][0] + bounds_gs[0][1] - 1 == npts_global[0] / 2)
          number_of_x_elements--;
      }
      negative_gs_points = (size_t)number_of_x_elements *
                           (size_t)bounds_gs[1][1] *
                           (size_t)bounds_gs[2][1];
    }
    const int number_of_positive_gs_points =
        fft_grid_layout_checked_int(positive_gs_points);
    const int number_of_negative_gs_points =
        fft_grid_layout_checked_int(negative_gs_points);
    my_fft_grid->gspace.number_of_positive_gs_points =
        number_of_positive_gs_points;
    my_fft_grid->gspace.number_of_negative_gs_points =
        number_of_negative_gs_points;

    const size_t local_gs_points = positive_gs_points + negative_gs_points;
    my_fft_grid->npts_gs_local =
        fft_grid_layout_checked_int(local_gs_points);
    my_fft_grid->buffer_size =
        max_size_t(my_fft_grid->buffer_size, local_gs_points);

    my_fft_grid->xy_to_process = NULL;
    my_fft_grid->dist.ray_to_xy = NULL;
    my_fft_grid->dist.xy_to_ray = NULL;
    // Even for blocked g-space distributions provide the number of yz rays per
    // process (y length * z length), so the counts can always be fetched.
    my_fft_grid->rays_per_process = calloc(number_of_processes, sizeof(int));
    for (int process = 0; process < number_of_processes; process++)
      my_fft_grid->rays_per_process[process] = fft_grid_layout_checked_int(
          (size_t)my_fft_grid->proc2local_gs[process][0][1] *
          (size_t)my_fft_grid->proc2local_gs[process][1][1]);
    my_fft_grid->gspace.index_to_g =
        calloc(my_fft_grid->npts_gs_local, sizeof(int[3]));
    if (use_halfspace) {
      my_fft_grid->gspace.index_to_cart = NULL;
      my_fft_grid->gspace.index_to_cart_pos = fft_lib_allocate_int_zeroed(
          (size_t)(number_of_positive_gs_points) * (sizeof(int[2])));
      my_fft_grid->gspace.index_to_cart_neg = fft_lib_allocate_int_zeroed(
          (size_t)(number_of_negative_gs_points) * (sizeof(int[2])));
      my_fft_grid->gspace.index_to_ray = NULL;
      my_fft_grid->gspace.index_to_ray_pos =
          calloc(number_of_positive_gs_points, sizeof(int[2]));
      my_fft_grid->gspace.index_to_ray_neg =
          calloc(number_of_negative_gs_points, sizeof(int[2]));
    } else {
      my_fft_grid->gspace.index_to_cart = fft_lib_allocate_int_zeroed(
          (size_t)(number_of_positive_gs_points) * (sizeof(int)));
      my_fft_grid->gspace.index_to_cart_pos = NULL;
      my_fft_grid->gspace.index_to_cart_neg = NULL;
      my_fft_grid->gspace.index_to_ray =
          calloc(number_of_positive_gs_points, sizeof(int));
      my_fft_grid->gspace.index_to_ray_pos = NULL;
      my_fft_grid->gspace.index_to_ray_neg = NULL;
    }
    my_fft_grid->gspace.index_to_ray = NULL;
    my_fft_grid->gspace.index_to_ray_neg = NULL;
    my_fft_grid->gspace.index_to_ray_pos = NULL;
    const int local_size_y = bounds_gs[1][1];
    const int local_size_z = bounds_gs[2][1];
#pragma omp parallel for default(none)                                         \
    shared(my_fft_grid, bounds_gs, local_size_y, local_size_z,                 \
               number_of_positive_gs_points)
    for (int index = 0; index < number_of_positive_gs_points; index++) {
      my_fft_grid->gspace.index_to_g[index][0] =
          bounds_gs[0][0] + index / local_size_y / local_size_z;
      cp_assert(my_fft_grid->gspace.index_to_g[index][0] <
                    GRID_NPTS_GSPACE(my_fft_grid)[0] &&
                my_fft_grid->gspace.index_to_g[index][0] >= 0);
      my_fft_grid->gspace.index_to_g[index][1] =
          bounds_gs[1][0] + (index / local_size_z) % local_size_y;
      my_fft_grid->gspace.index_to_g[index][2] =
          bounds_gs[2][0] + index % local_size_z;
    }
    if (use_halfspace) {
      int negative_index = number_of_positive_gs_points;
      for (int index = 0; index < number_of_positive_gs_points; index++) {
        const int index_x = my_fft_grid->gspace.index_to_g[index][0];
        if (index_x == 0 ||
            (npts_global[0] % 2 == 0 && index_x == npts_global[0] / 2))
          continue;
        my_fft_grid->gspace.index_to_g[negative_index][0] =
            npts_global[0] - index_x;
        my_fft_grid->gspace.index_to_g[negative_index][1] =
            (npts_global[1] - my_fft_grid->gspace.index_to_g[index][1]) %
            npts_global[1];
        my_fft_grid->gspace.index_to_g[negative_index][2] =
            (npts_global[2] - my_fft_grid->gspace.index_to_g[index][2]) %
            npts_global[2];
        negative_index++;
      }
      cp_assert(negative_index == my_fft_grid->npts_gs_local);
    }
    // Ensure that my_fft_grid->npts_gs_local is nonnegative to prevent compiler
    // warnings
    my_fft_grid->npts_gs_local =
        my_fft_grid->npts_gs_local >= 0 ? my_fft_grid->npts_gs_local : 0;
    my_fft_grid->gspace.local_index_to_ref_grid =
        calloc((size_t)my_fft_grid->npts_gs_local, sizeof(int));
    for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
      my_fft_grid->gspace.local_index_to_ref_grid[index] = index;
    }

    my_fft_grid->index_to_gsquared =
        calloc((size_t)my_fft_grid->npts_gs_local, sizeof(double));
    sort_g_vectors(my_fft_grid);

    if (use_halfspace) {
      int positive_index = 0;
      int negative_index = 0;
      if (my_fft_grid->props.use_mpi_backend && my_fft_grid->proc_grid[0] > 1 &&
          my_fft_grid->proc_grid[1] == 1) {
        for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
          int *index_g = my_fft_grid->gspace.index_to_g[index];
          if (index_g[0] < GRID_NPTS_GSPACE(my_fft_grid)[0]) {
            my_fft_grid->gspace.index_to_cart_pos[positive_index][0] = index;
            const size_t cart =
                ((size_t)(index_g[1] - bounds_gs[1][0]) *
                     (size_t)bounds_gs[2][1] +
                 (size_t)(index_g[2] - bounds_gs[2][0])) *
                    (size_t)bounds_gs[0][1] +
                (size_t)(index_g[0] - bounds_gs[0][0]);
            my_fft_grid->gspace.index_to_cart_pos[positive_index][1] =
                fft_grid_layout_checked_int(cart);
            positive_index++;
          } else {
            my_fft_grid->gspace.index_to_cart_neg[negative_index][0] = index;
            const size_t cart =
                ((size_t)((npts_global[1] - index_g[1]) % npts_global[1] -
                          bounds_gs[1][0]) *
                     (size_t)bounds_gs[2][1] +
                 (size_t)((npts_global[2] - index_g[2]) % npts_global[2] -
                          bounds_gs[2][0])) *
                    (size_t)bounds_gs[0][1] +
                (size_t)((npts_global[0] - index_g[0]) % npts_global[0] -
                         bounds_gs[0][0]);
            my_fft_grid->gspace.index_to_cart_neg[negative_index][1] =
                fft_grid_layout_checked_int(cart);
            negative_index++;
          }
        }
      } else {
        for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
          int *index_g = my_fft_grid->gspace.index_to_g[index];
          if (index_g[0] < GRID_NPTS_GSPACE(my_fft_grid)[0]) {
            my_fft_grid->gspace.index_to_cart_pos[positive_index][0] = index;
            const size_t cart =
                ((size_t)(index_g[0] - bounds_gs[0][0]) *
                     (size_t)bounds_gs[1][1] +
                 (size_t)(index_g[1] - bounds_gs[1][0])) *
                    (size_t)bounds_gs[2][1] +
                (size_t)(index_g[2] - bounds_gs[2][0]);
            my_fft_grid->gspace.index_to_cart_pos[positive_index][1] =
                fft_grid_layout_checked_int(cart);
            positive_index++;
          } else {
            my_fft_grid->gspace.index_to_cart_neg[negative_index][0] = index;
            const size_t cart =
                ((size_t)((npts_global[0] - index_g[0]) % npts_global[0] -
                          bounds_gs[0][0]) *
                     (size_t)bounds_gs[1][1] +
                 (size_t)((npts_global[1] - index_g[1]) % npts_global[1] -
                          bounds_gs[1][0])) *
                    (size_t)bounds_gs[2][1] +
                (size_t)((npts_global[2] - index_g[2]) % npts_global[2] -
                         bounds_gs[2][0]);
            my_fft_grid->gspace.index_to_cart_neg[negative_index][1] =
                fft_grid_layout_checked_int(cart);
            negative_index++;
          }
        }
      }
      cp_assert(positive_index ==
                my_fft_grid->gspace.number_of_positive_gs_points);
      cp_assert(negative_index ==
                my_fft_grid->gspace.number_of_negative_gs_points);
    } else {
      if (my_fft_grid->props.use_mpi_backend && my_fft_grid->proc_grid[0] > 1 &&
          my_fft_grid->proc_grid[1] == 1) {
        for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
          int *index_g = my_fft_grid->gspace.index_to_g[index];
          const size_t cart =
              ((size_t)(index_g[1] - bounds_gs[1][0]) *
                   (size_t)bounds_gs[2][1] +
               (size_t)(index_g[2] - bounds_gs[2][0])) *
                  (size_t)bounds_gs[0][1] +
              (size_t)(index_g[0] - bounds_gs[0][0]);
          my_fft_grid->gspace.index_to_cart[index] =
              fft_grid_layout_checked_int(cart);
        }
      } else {
        for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
          int *index_g = my_fft_grid->gspace.index_to_g[index];
          const size_t cart =
              ((size_t)(index_g[0] - bounds_gs[0][0]) *
                   (size_t)bounds_gs[1][1] +
               (size_t)(index_g[1] - bounds_gs[1][0])) *
                  (size_t)bounds_gs[2][1] +
              (size_t)(index_g[2] - bounds_gs[2][0]);
          my_fft_grid->gspace.index_to_cart[index] =
              fft_grid_layout_checked_int(cart);
        }
      }
    }

    my_fft_grid->redistribution = calloc(1, sizeof(fft_redistribution_t));
    prepare_redistribution(
        my_fft_grid->redistribution, GRID_NPTS_GSPACE(my_fft_grid),
        my_fft_grid->proc2local_ms, my_fft_grid->proc2local_x_gs,
        my_fft_grid->proc2local_y_rs, my_fft_grid->proc2local_y_gs,
        my_fft_grid->proc2local_z_rs, my_fft_grid->rays_per_process,
        my_fft_grid->dist.ray_to_xy, my_fft_grid->comm, my_fft_grid->sub_comm);
    update_buffer_size_from_redistribution(my_fft_grid);

    fft_register_3d(my_fft_grid);
    my_fft_grid->fft.fft_ready = true;

    if (my_fft_grid->ray_distribution) {
      const int n0 = GRID_NPTS_GSPACE(my_fft_grid)[0];
      const int n1 = my_fft_grid->npts_global[1];
      const size_t map_size = (size_t)n0 * (size_t)n1;
      int *xy_to_process = malloc(map_size * sizeof(int));
      for (int c0 = 0; c0 < n0; c0++)
        for (int c1 = 0; c1 < n1; c1++)
          xy_to_process[(size_t)c0 * n1 + c1] =
              (int)(((size_t)c0 * n1 + c1) % (size_t)number_of_processes);

      int nlocal = 0;
      for (int c0 = 0; c0 < n0; c0++) {
        for (int c1 = 0; c1 < n1; c1++) {
          if (xy_to_process[(size_t)c0 * n1 + c1] != my_process)
            continue;
          for (int c2 = 0; c2 < my_fft_grid->npts_global[2]; c2++) {
            const int shifted[3] = {convert_c_index_to_shifted_index(
                                        c0, my_fft_grid->npts_global[0]),
                                    convert_c_index_to_shifted_index(
                                        c1, my_fft_grid->npts_global[1]),
                                    convert_c_index_to_shifted_index(
                                        c2, my_fft_grid->npts_global[2])};
            if (my_fft_grid->use_halfspace && shifted[0] == 0 &&
                ((shifted[1] == 0 && shifted[2] > 0) || shifted[1] > 0))
              continue;
            if (cutoff > 0.0) {
              const double gsq = squared_length_of_g_vector(
                  (const int[3]){shifted[0], shifted[1], shifted[2]},
                  my_fft_grid->cell_info.dhmat);
              if (0.5 * gsq > cutoff)
                continue;
            }
            nlocal++;
          }
        }
      }
      int (*index_to_g)[3] = malloc((size_t)nlocal * sizeof(int[3]));
      double *gsquared = malloc((size_t)nlocal * sizeof(double));
      int index = 0;
      for (int c0 = 0; c0 < n0; c0++) {
        for (int c1 = 0; c1 < n1; c1++) {
          if (xy_to_process[(size_t)c0 * n1 + c1] != my_process)
            continue;
          for (int c2 = 0; c2 < my_fft_grid->npts_global[2]; c2++) {
            const int shifted[3] = {convert_c_index_to_shifted_index(
                                        c0, my_fft_grid->npts_global[0]),
                                    convert_c_index_to_shifted_index(
                                        c1, my_fft_grid->npts_global[1]),
                                    convert_c_index_to_shifted_index(
                                        c2, my_fft_grid->npts_global[2])};
            if (my_fft_grid->use_halfspace && shifted[0] == 0 &&
                ((shifted[1] == 0 && shifted[2] > 0) || shifted[1] > 0))
              continue;
            double gsq = 0.0;
            if (cutoff > 0.0) {
              gsq = squared_length_of_g_vector(
                  (const int[3]){shifted[0], shifted[1], shifted[2]},
                  my_fft_grid->cell_info.dhmat);
              if (0.5 * gsq > cutoff)
                continue;
            }
            index_to_g[index][0] = c0;
            index_to_g[index][1] = c1;
            index_to_g[index][2] = c2;
            gsquared[index] =
                cutoff > 0.0
                    ? gsq
                    : squared_length_of_g_vector(
                          (const int[3]){shifted[0], shifted[1], shifted[2]},
                          my_fft_grid->cell_info.dhmat);
            index++;
          }
        }
      }
      cp_assert(index == nlocal);
      grid_enable_ray_distribution_internal(my_fft_grid, xy_to_process, nlocal,
                                            index_to_g, gsquared, true, false);
      free(xy_to_process);
      free(index_to_g);
      free(gsquared);
    }

    build_z0_mirror_maps(my_fft_grid);
  }

  *fft_grid = my_fft_grid;

  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Grid create fft grid layout.
 ******************************************************************************/
void grid_create_fft_grid_layout(
    fft_grid_layout **fft_grid, const cp_mpi_comm_t comm,
    const int npts_global[3], const double hmat[3][3], const bool use_halfspace,
    const double cutoff, const int *pgrid_guess,
    const int *external_local_bounds, const bool use_ray_distribution) {
  const int fft_timer_handle = fft_timer_start("grid_create_fft_grid_layout");

  grid_create_fft_grid_layout_internal(
      fft_grid, comm, npts_global, hmat, use_halfspace, false, cutoff,
      pgrid_guess, external_local_bounds, 0, false, use_ray_distribution, true);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid create fft grid layout ex.
 ******************************************************************************/
void grid_create_fft_grid_layout_ex(
    fft_grid_layout **fft_grid, const cp_mpi_comm_t comm,
    const int npts_global[3], const double dh_inv[3][3],
    const double hmat[3][3], const double cell_deth, const bool use_halfspace,
    const bool spherical, const double cutoff, const int rs_dims[2],
    const int *external_local_bounds, const int blocked_policy,
    const fft_grid_layout *ref, const bool fft_usage) {
  const int fft_timer_handle =
      fft_timer_start("grid_create_fft_grid_layout_ex");

  const int number_of_processes = cp_mpi_comm_size(comm);

  grid_create_fft_grid_layout_internal(
      fft_grid, comm, npts_global,
      (const double[3][3]){{dh_inv[2][2], dh_inv[2][1], dh_inv[2][0]},
                           {dh_inv[1][2], dh_inv[1][1], dh_inv[1][0]},
                           {dh_inv[0][2], dh_inv[0][1], dh_inv[0][0]}},
      use_halfspace, spherical, cutoff, rs_dims, external_local_bounds,
      blocked_policy, true, false, fft_usage);

  memcpy((*fft_grid)->fft.h_inv_fortran, dh_inv, 9 * sizeof(double));
  (*fft_grid)->fft.h_inv_fortran_set = true;

  grid_set_spherical(*fft_grid, spherical);

  if ((*fft_grid)->ray_distribution)
    grid_prepare_ray_mapping(*fft_grid, ref);

  const bool is_local_mode = (number_of_processes == 1);
  grid_distribute_g_space(*fft_grid, is_local_mode);
  if (!is_local_mode && (*fft_grid)->ray_distribution) {
    // The g-space was generated by grid_distribute_g_space above, so the FFT
    // plans are registered only now.
    fft_register_3d(*fft_grid);
    (*fft_grid)->fft.fft_ready = true;
  }
  grid_update_cell_info(*fft_grid, dh_inv);
  grid_set_cell_info_from_hmat(*fft_grid, hmat, dh_inv, cell_deth);
  grid_materialize_g_arrays(*fft_grid);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Grid create fft grid layout from reference.
 ******************************************************************************/
void grid_create_fft_grid_layout_from_reference(
    fft_grid_layout **fft_grid, const int npts_global[3], const double cutoff,
    const int *external_local_bounds, const fft_grid_layout *fft_grid_ref,
    const bool use_ray_distribution) {
  const int handle = fft_timer_start("create_grid_layout_from_ref");
  cp_assert(
      fft_grid_ref != NULL &&
      "Grid creation from reference grid requires a valid reference grid!");
  // We will use the reference grid to collect the data from other grids. To
  // prevent loss of accuracy, we require the new grid to be coarser than or as
  // coarse as the reference grid.
  cp_assert(
      npts_global[0] <= fft_grid_ref->npts_global[0] &&
      npts_global[1] <= fft_grid_ref->npts_global[1] &&
      npts_global[2] <= fft_grid_ref->npts_global[2] &&
      "The new grid cannot have more grid points in any direction than the "
      "reference grid!");

  const int number_of_processes = cp_mpi_comm_size(fft_grid_ref->comm);

  fft_grid_layout *my_fft_grid = NULL;
  if (*fft_grid != NULL) {
    my_fft_grid = *fft_grid;
    grid_free_fft_grid_layout(*fft_grid);
  }
  my_fft_grid = calloc(1, sizeof(fft_grid_layout));

  my_fft_grid->ref_counter = 1;

  my_fft_grid->ray_distribution = use_ray_distribution;

  if (npts_global[2] < number_of_processes) {
    // We only distribute in two directions if necessary to reduce communication
    my_fft_grid->proc_grid[0] = 0;
    my_fft_grid->proc_grid[1] = 0;
    cp_mpi_dims_create(number_of_processes, 2, my_fft_grid->proc_grid);
    // Swap dimension if the large process dimension is not on the large global
    // dimension
    if ((npts_global[2] - npts_global[1]) *
                (my_fft_grid->proc_grid[0] - my_fft_grid->proc_grid[1]) <
            0 &&
        my_fft_grid->proc_grid[1] > 1) {
      const int proc_grid_0 = my_fft_grid->proc_grid[0];
      my_fft_grid->proc_grid[0] = my_fft_grid->proc_grid[1];
      my_fft_grid->proc_grid[1] = proc_grid_0;
    }
  } else {
    my_fft_grid->proc_grid[0] = number_of_processes;
    my_fft_grid->proc_grid[1] = 1;
  }

  my_fft_grid->use_halfspace = fft_grid_ref->use_halfspace;
  my_fft_grid->props.fft_usage = fft_grid_ref->props.fft_usage;
  // Only direct g-space-sum-only grids use the legacy half z=0 plane; all
  // FFT grids (ray or blocked) keep the complete z=0 plane.
  my_fft_grid->props.z0_halfplane =
      my_fft_grid->use_halfspace && !my_fft_grid->props.fft_usage;
  memcpy(my_fft_grid->npts_global, npts_global, 3 * sizeof(int));
  for (int dir = 0; dir < 3; dir++) {
    for (int dir2 = 0; dir2 < 3; dir2++) {
      my_fft_grid->cell_info.dhmat[dir][dir2] =
          fft_grid_ref->cell_info.dhmat[dir][dir2] *
          ((double)fft_grid_ref->npts_global[dir2]) /
          ((double)npts_global[dir2]);
    }
  }
  my_fft_grid->cutoff = cutoff ? cutoff : fft_grid_ref->cutoff;

  int periodic[2] = {1, 1};
  my_fft_grid->comm = cp_mpi_cart_create(
      fft_grid_ref->comm, 2, my_fft_grid->proc_grid, periodic, false);

  cp_mpi_cart_get(my_fft_grid->comm, 2, my_fft_grid->proc_grid, periodic,
                  my_fft_grid->dist.proc_coords);

  my_fft_grid->sub_comm[0] =
      cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){1, 0});
  my_fft_grid->sub_comm[1] =
      cp_mpi_cart_sub(my_fft_grid->comm, (const int[2]){0, 1});
  cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[0]) ==
            my_fft_grid->proc_grid[0]);
  cp_assert(cp_mpi_comm_size(my_fft_grid->sub_comm[1]) ==
            my_fft_grid->proc_grid[1]);

  setup_proc2local(my_fft_grid, external_local_bounds);

  // Assign the (xy)-rays of the reference grid which are also on the current
  // grid to each process
  const size_t xy_map_size =
      (size_t)GRID_NPTS_GSPACE(my_fft_grid)[0] *
      (size_t)GRID_NPTS_GSPACE(my_fft_grid)[1];
  my_fft_grid->xy_to_process = malloc(xy_map_size * sizeof(int));
  cp_assert(my_fft_grid->xy_to_process != NULL);
  memset(my_fft_grid->xy_to_process, -1, xy_map_size * sizeof(int));
  // Count the number of rays on each process
  my_fft_grid->rays_per_process = calloc(number_of_processes, sizeof(int));
  size_t total_number_of_rays = 0;
#pragma omp parallel for default(none)                                         \
    shared(my_fft_grid, fft_grid_ref, npts_global, number_of_processes)        \
    reduction(+ : total_number_of_rays)
  for (int process = 0; process < number_of_processes; process++) {
    for (int index_x = fft_grid_ref->proc2local_gs[process][0][0];
         index_x <= fft_grid_ref->proc2local_gs[process][0][0] +
                        fft_grid_ref->proc2local_gs[process][0][1] - 1;
         index_x++) {
      // The right half of the indices is shifted
      const int index_x_shifted = convert_c_index_to_shifted_index(
          index_x, fft_grid_ref->npts_global[0]);
      // Compare the shifted index with the allowed subset of shifted indices of
      // the new grid The allowed set is given by -(n-1)//2...n//2 (these are
      // always n elements)
      if (!is_on_grid(index_x_shifted, npts_global[0]))
        continue;
      const int index_x_new =
          convert_shifted_index_to_c_index(index_x_shifted, npts_global[0]);
      for (int index_y = fft_grid_ref->proc2local_gs[process][1][0];
           index_y <= fft_grid_ref->proc2local_gs[process][1][0] +
                          fft_grid_ref->proc2local_gs[process][1][1] - 1;
           index_y++) {
        // The right half of the indices is shifted
        const int index_y_shifted = convert_c_index_to_shifted_index(
            index_y, fft_grid_ref->npts_global[1]);
        // Same check for z-coordinate
        if (!is_on_grid(index_y_shifted, npts_global[1]))
          continue;
        const int index_y_new =
            convert_shifted_index_to_c_index(index_y_shifted, npts_global[1]);
        const size_t xy_index =
            (size_t)index_x_new * (size_t)GRID_NPTS_GSPACE(my_fft_grid)[1] +
            (size_t)index_y_new;
        cp_assert(my_fft_grid->xy_to_process[xy_index] < 0);
        my_fft_grid->xy_to_process[xy_index] = process;
        cp_assert(my_fft_grid->rays_per_process[process] < INT_MAX);
        my_fft_grid->rays_per_process[process]++;
        total_number_of_rays++;
      }
    }
  }
  // Make the ray distribution mirror-closed in y so that the mirrored (+kz)
  // buffer indices used by the legacy half z=0 plane stay process-local.
  if (my_fft_grid->props.z0_halfplane) {
    const int n0 = GRID_NPTS_GSPACE(my_fft_grid)[0];
    const int n1 = my_fft_grid->npts_global[1];
    for (int c0 = 0; c0 < n0; c0++) {
      for (int c1 = 0; c1 < n1; c1++) {
        const int c1p = (n1 - c1) % n1;
        if (c1 >= c1p)
          continue;
        const size_t a = (size_t)c0 * n1 + c1;
        const size_t b = (size_t)c0 * n1 + c1p;
        if (my_fft_grid->xy_to_process[a] >= 0)
          my_fft_grid->xy_to_process[b] = my_fft_grid->xy_to_process[a];
      }
    }
    memset(my_fft_grid->rays_per_process, 0,
           (size_t)number_of_processes * sizeof(int));
    const size_t map_size = (size_t)n0 * (size_t)n1;
    for (size_t idx = 0; idx < map_size; idx++)
      if (my_fft_grid->xy_to_process[idx] >= 0)
        my_fft_grid->rays_per_process[my_fft_grid->xy_to_process[idx]]++;
  }
  int own_index = 0;
  for (int ref_index = 0; ref_index < fft_grid_ref->npts_gs_local;
       ref_index++) {
    const int shifted_indices[3] = {
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][0],
            fft_grid_ref->npts_global[0]),
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][1],
            fft_grid_ref->npts_global[1]),
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][2],
            fft_grid_ref->npts_global[2])};
    if (is_on_grid(shifted_indices[0], my_fft_grid->npts_global[0]) &&
        is_on_grid(shifted_indices[1], my_fft_grid->npts_global[1]) &&
        is_on_grid(shifted_indices[2], my_fft_grid->npts_global[2])) {
      const int c0 = convert_shifted_index_to_c_index(
          shifted_indices[0], my_fft_grid->npts_global[0]);
      my_fft_grid->npts_gs_local++;
      my_fft_grid->gspace.number_of_positive_gs_points +=
          c0 < GRID_NPTS_GSPACE(my_fft_grid)[0];
      my_fft_grid->gspace.number_of_negative_gs_points +=
          c0 >= GRID_NPTS_GSPACE(my_fft_grid)[0];
    }
  }
  cp_assert(my_fft_grid->npts_gs_local ==
            my_fft_grid->gspace.number_of_positive_gs_points +
                my_fft_grid->gspace.number_of_negative_gs_points);
  my_fft_grid->buffer_size = max_size_t(
      my_fft_grid->buffer_size,
      my_fft_grid->npts_gs_local > 0 ? (size_t)my_fft_grid->npts_gs_local
                                     : (size_t)0);

  size_t *ray_offsets = calloc(number_of_processes, sizeof(size_t));
  int *ray_index_per_process = calloc(number_of_processes, sizeof(int));
  for (int process = 1; process < number_of_processes; process++) {
    ray_offsets[process] =
        ray_offsets[process - 1] +
        (size_t)my_fft_grid->rays_per_process[process - 1];
  }
  cp_assert(ray_offsets[number_of_processes - 1] +
                (size_t)my_fft_grid->rays_per_process[number_of_processes - 1] ==
            total_number_of_rays);

  // Create the map of yz index to the yz coordinates and the x-values required
  // for the mixed space
  my_fft_grid->dist.ray_to_xy = malloc(total_number_of_rays * sizeof(int[2]));
  my_fft_grid->dist.xy_to_ray =
      malloc((size_t)GRID_NPTS_GSPACE(my_fft_grid)[0] *
             (size_t)GRID_NPTS_GSPACE(my_fft_grid)[1] * sizeof(int[2]));
  memset(my_fft_grid->dist.ray_to_xy, -1,
         total_number_of_rays * sizeof(int[2]));
  for (int index_x = 0; index_x < GRID_NPTS_GSPACE(fft_grid_ref)[0];
       index_x++) {
    const int index_x_shifted =
        convert_c_index_to_shifted_index(index_x, fft_grid_ref->npts_global[0]);
    if (!is_on_grid(index_x_shifted, npts_global[0]))
      continue;
    const int index_x_new =
        convert_shifted_index_to_c_index(index_x_shifted, npts_global[0]);
    for (int index_y = 0; index_y < GRID_NPTS_GSPACE(fft_grid_ref)[1];
         index_y++) {
      const int index_y_shifted = convert_c_index_to_shifted_index(
          index_y, fft_grid_ref->npts_global[1]);
      // Same check for y-coordinate
      if (!is_on_grid(index_y_shifted, npts_global[1]))
        continue;
      const int index_y_new =
          convert_shifted_index_to_c_index(index_y_shifted, npts_global[1]);
      const size_t xy_index =
          (size_t)index_x_new * (size_t)GRID_NPTS_GSPACE(my_fft_grid)[1] +
          (size_t)index_y_new;
      const int current_process = my_fft_grid->xy_to_process[xy_index];
      const int current_ray_index = ray_index_per_process[current_process];
      cp_assert(current_ray_index < INT_MAX);
      const size_t current_ray_offset = ray_offsets[current_process];
      my_fft_grid->dist.ray_to_xy[current_ray_offset +
                                   (size_t)current_ray_index][0] = index_x_new;
      my_fft_grid->dist.ray_to_xy[current_ray_offset +
                                   (size_t)current_ray_index][1] = index_y_new;
      my_fft_grid->dist.xy_to_ray[xy_index] = current_ray_index;
      ray_index_per_process[current_process]++;
    }
  }
  for (int process = 0; process < number_of_processes; process++) {
    cp_assert(ray_index_per_process[process] ==
                  my_fft_grid->rays_per_process[process] &&
              "The number of rays does not match the expected number of rays!");
    const size_t current_ray_offset = ray_offsets[process];
    for (int ray_index = 0; ray_index < my_fft_grid->rays_per_process[process];
         ray_index++) {
      const size_t ray = current_ray_offset + (size_t)ray_index;
      cp_assert(my_fft_grid->dist.ray_to_xy[ray][0] >= 0 &&
                my_fft_grid->dist.ray_to_xy[ray][1] >= 0 &&
                "The ray has to be assigned to a valid yz index!");
      cp_assert(my_fft_grid->dist.ray_to_xy[ray][0] <
                    GRID_NPTS_GSPACE(my_fft_grid)[0] &&
                my_fft_grid->dist.ray_to_xy[ray][1] <
                    GRID_NPTS_GSPACE(my_fft_grid)[1] &&
                "The ray has to be assigned to a valid yz index!");
    }
  }

  free(ray_offsets);
  free(ray_index_per_process);

  my_fft_grid->gspace.index_to_g =
      calloc(my_fft_grid->npts_gs_local, sizeof(int[3]));
  // This grid is smaller in all directions such that all points of the new grid
  // should be available on the reference grid
  my_fft_grid->gspace.local_index_to_ref_grid =
      calloc(my_fft_grid->npts_gs_local, sizeof(int));

  own_index = 0;
  for (int ref_index = 0; ref_index < fft_grid_ref->npts_gs_local;
       ref_index++) {
    const int shifted_indices[3] = {
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][0],
            fft_grid_ref->npts_global[0]),
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][1],
            fft_grid_ref->npts_global[1]),
        convert_c_index_to_shifted_index(
            fft_grid_ref->gspace.index_to_g[ref_index][2],
            fft_grid_ref->npts_global[2])};
    if (is_on_grid(shifted_indices[0], my_fft_grid->npts_global[0]) &&
        is_on_grid(shifted_indices[1], my_fft_grid->npts_global[1]) &&
        is_on_grid(shifted_indices[2], my_fft_grid->npts_global[2])) {
      for (int dir = 0; dir < 3; dir++) {
        my_fft_grid->gspace.index_to_g[own_index][dir] =
            convert_shifted_index_to_c_index(shifted_indices[dir],
                                             my_fft_grid->npts_global[dir]);
        my_fft_grid->gspace.local_index_to_ref_grid[own_index] = ref_index;
      }
      own_index++;
    }
  }
  cp_assert(own_index == my_fft_grid->npts_gs_local);

  if (my_fft_grid->use_halfspace) {
    my_fft_grid->gspace.index_to_ray = NULL;
    my_fft_grid->gspace.index_to_ray_pos = calloc(
        my_fft_grid->gspace.number_of_positive_gs_points, sizeof(int[2]));
    my_fft_grid->gspace.index_to_ray_neg = calloc(
        my_fft_grid->gspace.number_of_negative_gs_points, sizeof(int[2]));
  } else {
    my_fft_grid->gspace.index_to_ray =
        calloc(my_fft_grid->npts_gs_local, sizeof(int));
    my_fft_grid->gspace.index_to_ray_pos = NULL;
    my_fft_grid->gspace.index_to_ray_neg = NULL;
  }
  my_fft_grid->gspace.index_to_cart = NULL;
  my_fft_grid->gspace.index_to_cart_neg = NULL;
  my_fft_grid->gspace.index_to_cart_pos = NULL;
  my_fft_grid->gspace.number_of_ray_pos_conj = 0;
  if (my_fft_grid->use_halfspace) {
    const int npos = my_fft_grid->gspace.number_of_positive_gs_points;
    int positive_index = 0;
    int conj_index = 0;
    int direct_index = 0;
    int negative_index = 0;
    for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
      int *index_g = my_fft_grid->gspace.index_to_g[index];
      if (index_g[0] < GRID_NPTS_GSPACE(my_fft_grid)[0]) {
        int slot;
        if (!my_fft_grid->props.z0_halfplane) {
          slot = positive_index++;
        } else if (index_g[0] != 0) {
          slot = conj_index++;
        } else {
          slot = npos - 1 - direct_index++;
        }
        int bc1 = index_g[1];
        int bc2 = index_g[2];
        if (my_fft_grid->props.z0_halfplane && index_g[0] != 0) {
          bc1 = (npts_global[1] - bc1) % npts_global[1];
          bc2 = (npts_global[2] - bc2) % npts_global[2];
        }
        my_fft_grid->gspace.index_to_ray_pos[slot][0] = index;
        const size_t xy_index =
            (size_t)index_g[0] * (size_t)npts_global[1] + (size_t)bc1;
        const size_t ray =
            (size_t)my_fft_grid->dist.xy_to_ray[xy_index] *
                (size_t)npts_global[2] +
            (size_t)bc2;
        my_fft_grid->gspace.index_to_ray_pos[slot][1] =
            fft_grid_layout_checked_int(ray);
      } else {
        my_fft_grid->gspace.index_to_ray_neg[negative_index][0] = index;
        const size_t xy_index =
            (size_t)(npts_global[0] - index_g[0]) *
                (size_t)npts_global[1] +
            (size_t)((npts_global[1] - index_g[1]) % npts_global[1]);
        const size_t ray =
            (size_t)my_fft_grid->dist.xy_to_ray[xy_index] *
                (size_t)npts_global[2] +
            (size_t)((npts_global[2] - index_g[2]) % npts_global[2]);
        my_fft_grid->gspace.index_to_ray_neg[negative_index][1] =
            fft_grid_layout_checked_int(ray);
        negative_index++;
      }
    }
    if (my_fft_grid->props.z0_halfplane) {
      cp_assert(conj_index + direct_index == npos);
      my_fft_grid->gspace.number_of_ray_pos_conj = conj_index;
    } else {
      cp_assert(positive_index == npos);
    }
    cp_assert(negative_index ==
              my_fft_grid->gspace.number_of_negative_gs_points);
  } else {
    for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
      int *index_g = my_fft_grid->gspace.index_to_g[index];
      const size_t xy_index =
          (size_t)index_g[0] * (size_t)npts_global[1] + (size_t)index_g[1];
      const size_t ray =
          (size_t)my_fft_grid->dist.xy_to_ray[xy_index] *
              (size_t)npts_global[2] +
          (size_t)index_g[2];
      my_fft_grid->gspace.index_to_ray[index] =
          fft_grid_layout_checked_int(ray);
    }
  }

  my_fft_grid->index_to_gsquared =
      calloc(my_fft_grid->npts_gs_local, sizeof(double));
#pragma omp parallel for default(none) shared(my_fft_grid)
  for (int index = 0; index < my_fft_grid->npts_gs_local; index++) {
    my_fft_grid->index_to_gsquared[index] = squared_length_of_g_vector(
        (const int[3]){
            shifted_index_from_c_index(
                my_fft_grid, my_fft_grid->gspace.index_to_g[index][0], 0),
            shifted_index_from_c_index(
                my_fft_grid, my_fft_grid->gspace.index_to_g[index][1], 1),
            shifted_index_from_c_index(
                my_fft_grid, my_fft_grid->gspace.index_to_g[index][2], 2)},
        my_fft_grid->cell_info.dhmat);
  }

  my_fft_grid->redistribution = calloc(1, sizeof(fft_redistribution_t));
  prepare_redistribution(
      my_fft_grid->redistribution, GRID_NPTS_GSPACE(my_fft_grid),
      my_fft_grid->proc2local_ms, my_fft_grid->proc2local_x_gs,
      my_fft_grid->proc2local_y_rs, my_fft_grid->proc2local_y_gs,
      my_fft_grid->proc2local_z_rs, my_fft_grid->rays_per_process,
      my_fft_grid->dist.ray_to_xy, my_fft_grid->comm, my_fft_grid->sub_comm);
  update_buffer_size_from_redistribution(my_fft_grid);

  fft_register_3d(my_fft_grid);
  my_fft_grid->fft.fft_ready = true;

  build_z0_mirror_maps(my_fft_grid);

  *fft_grid = my_fft_grid;
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Update the cell metrics from the Fortran inverse cell matrix.
 ******************************************************************************/
void grid_update_cell_info(fft_grid_layout *fft_grid,
                           const double dh_inv[3][3]) {
  const int fft_timer_handle = fft_timer_start("grid_update_cell_info");

  cp_assert(fft_grid != NULL);
  for (int dir = 0; dir < 3; dir++)
    for (int dir2 = 0; dir2 < 3; dir2++)
      fft_grid->cell_info.dhmat[dir][dir2] = dh_inv[2 - dir][2 - dir2];
  compute_cell_info(&fft_grid->cell_info, fft_grid->npts_global);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Set the Fortran-convention cell metrics directly from the cell matrix
 *        and its inverse (legacy cell2grid arithmetic, bit-compatible).
 ******************************************************************************/
void grid_set_cell_info_from_hmat(fft_grid_layout *fft_grid,
                                  const double hmat[3][3],
                                  const double h_inv[3][3], double cell_deth) {
  const int fft_timer_handle = fft_timer_start("grid_set_cell_info_from_hmat");

  cp_assert(fft_grid != NULL);
  fft_cell_info *ci = &fft_grid->cell_info;
  // C reads the Fortran (column-major) buffers transposed; undo that here.
  double Hf[3][3], If[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      Hf[i][j] = hmat[j][i];
      If[i][j] = h_inv[j][i];
    }
  const int npts_f[3] = {fft_grid->npts_global[2], fft_grid->npts_global[1],
                         fft_grid->npts_global[0]};
  ci->volume = fabs(cell_deth);
  double ngpts = (double)npts_f[0];
  ngpts *= (double)npts_f[1];
  ngpts *= (double)npts_f[2];
  ci->dvolume = ci->volume / ngpts;
  for (int i = 0; i < 3; i++) {
    double sq = Hf[0][i] * Hf[0][i];
    sq += Hf[1][i] * Hf[1][i];
    sq += Hf[2][i] * Hf[2][i];
    ci->dr[i] = sqrt(sq) / (double)npts_f[i];
    for (int j = 0; j < 3; j++) {
      ci->dh[j][i] = Hf[j][i] / (double)npts_f[i];
      ci->dh_inv[i][j] = If[i][j] * (double)npts_f[i];
    }
  }
  ci->orthorhombic = true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      if (i != j && Hf[i][j] != 0.0)
        ci->orthorhombic = false;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Read cell metrics in Fortran (column-major) convention.
 ******************************************************************************/
void grid_get_cell_info(const fft_grid_layout *fft_grid, double *volume,
                        double *dvolume, double *dr, double *dh, double *dh_inv,
                        bool *orthorhombic) {
  const int fft_timer_handle = fft_timer_start("grid_get_cell_info");

  cp_assert(fft_grid != NULL);
  const fft_cell_info *ci = &fft_grid->cell_info;
  *volume = ci->volume;
  *dvolume = ci->dvolume;
  for (int i = 0; i < 3; i++)
    dr[i] = ci->dr[i];
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      dh[j + i * 3] = ci->dh[j][i];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      dh_inv[i + j * 3] = ci->dh_inv[i][j];
  *orthorhombic = ci->orthorhombic;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Read the global bookkeeping of a grid layout in one go.
 ******************************************************************************/
void grid_get_info(const fft_grid_layout *fft_grid, int npts[3],
                   int npts_gspace[3], bool *use_halfspace, bool *spherical,
                   double *cutoff, int proc_grid[2], bool *ray_distribution,
                   int *npts_gs_local, bool *have_g0, int *first_gne0) {
  const int fft_timer_handle = fft_timer_start("grid_get_info");

  cp_assert(fft_grid != NULL);
  for (int dir = 0; dir < 3; dir++) {
    npts[dir] = fft_grid->npts_global[2 - dir];
    npts_gspace[dir] = GRID_NPTS_GSPACE(fft_grid)[2 - dir];
  }
  *use_halfspace = fft_grid->use_halfspace;
  *spherical = fft_grid->spherical;
  *cutoff = fft_grid->cutoff;
  proc_grid[0] = fft_grid->proc_grid[0];
  proc_grid[1] = fft_grid->proc_grid[1];
  *ray_distribution = fft_grid->ray_distribution;
  *npts_gs_local = fft_grid->npts_gs_local;
  int hg = 0, fg = 1;
  grid_get_g0_info(fft_grid, &hg, &fg);
  *have_g0 = (hg != 0);
  *first_gne0 = fg;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Allocate and fill the C-owned g-space arrays.
 ******************************************************************************/
void grid_materialize_g_arrays(fft_grid_layout *fft_grid) {
  const int fft_timer_handle = fft_timer_start("grid_materialize_g_arrays");

  cp_assert(fft_grid != NULL);
  cp_assert(fft_grid->props.z0_halfplane ==
            (fft_grid->use_halfspace && !fft_grid->props.fft_usage));
  const int ng = fft_grid->npts_gs_local;
  if (!fft_grid->gspace.g_arrays_materialized) {
    free(fft_grid->gspace.g_flat);
    free(fft_grid->gspace.g_hat_flat);
    fft_grid->gspace.g_flat = malloc((size_t)fmax(ng, 1) * 3 * sizeof(double));
    fft_grid->gspace.g_hat_flat = malloc((size_t)fmax(ng, 1) * 3 * sizeof(int));
    cp_assert(fft_grid->gspace.g_flat != NULL &&
              fft_grid->gspace.g_hat_flat != NULL);
  }
  grid_get_g_hat(fft_grid, fft_grid->gspace.g_hat_flat);
  if (ng > 0) {
    cp_assert(fft_grid->fft.h_inv_fortran_set);
    cp_assert(fft_grid->index_to_gsquared != NULL);
    grid_compute_g_vectors(fft_grid->gspace.g_hat_flat, ng,
                           fft_grid->fft.h_inv_fortran, fft_grid->gspace.g_flat,
                           fft_grid->index_to_gsquared);
  }
  fft_grid->gspace.g_arrays_materialized = true;
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Update the cell and recompute the C-owned g-space arrays in place.
 ******************************************************************************/
void grid_change_cell(fft_grid_layout *fft_grid, const double dh_inv[3][3]) {
  const int fft_timer_handle = fft_timer_start("grid_change_cell");

  cp_assert(fft_grid != NULL);
  memcpy(fft_grid->fft.h_inv_fortran, dh_inv, 9 * sizeof(double));
  fft_grid->fft.h_inv_fortran_set = true;
  grid_update_cell_info(fft_grid, dh_inv);
  grid_materialize_g_arrays(fft_grid);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Return pointers to the C-owned g-space arrays.
 ******************************************************************************/
void grid_get_g_arrays(fft_grid_layout *fft_grid, double **g, double **gsq,
                       int **g_hat, int *ng) {
  cp_assert(fft_grid != NULL && fft_grid->gspace.g_arrays_materialized);
  *g = fft_grid->gspace.g_flat;
  *gsq = fft_grid->index_to_gsquared;
  *g_hat = fft_grid->gspace.g_hat_flat;
  *ng = fft_grid->npts_gs_local;
}

/*******************************************************************************
 * \brief Print some information on a grid.
 * \author Frederick Stein
 ******************************************************************************/
void grid_materialize_ghatmap(fft_grid_layout *fft_grid, const int npts[3]) {
  const int fft_timer_handle = fft_timer_start("grid_materialize_ghatmap");

  cp_assert(fft_grid != NULL);
  if (!fft_grid->gspace.g_arrays_materialized)
    grid_materialize_g_arrays(fft_grid);
  const int nmaps = fft_grid->use_halfspace ? 2 : 1;
  const int ng = fft_grid->npts_gs_local;
  free(fft_grid->gspace.ghatmap);
  fft_grid->gspace.ghatmap =
      malloc((size_t)imax(ng, 1) * (size_t)nmaps * sizeof(int));
  cp_assert(fft_grid->gspace.ghatmap != NULL);
  if (ng > 0)
    grid_get_ghatmap(fft_grid, fft_grid->gspace.g_hat_flat, npts, nmaps,
                     fft_grid->gspace.ghatmap);
  fft_stop_timer(fft_timer_handle);
}
/*******************************************************************************
 * \brief Grid get ghatmap arrays.
 ******************************************************************************/
void grid_get_ghatmap_arrays(fft_grid_layout *fft_grid, int **ghatmap, int *ng,
                             int *nmaps) {
  cp_assert(fft_grid != NULL && fft_grid->gspace.ghatmap != NULL);
  *ghatmap = fft_grid->gspace.ghatmap;
  *ng = fft_grid->npts_gs_local;
  *nmaps = fft_grid->use_halfspace ? 2 : 1;
}

/*******************************************************************************
 * \brief Grid get num pe.
 * \return Return value.
 ******************************************************************************/
int grid_get_num_pe(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return cp_mpi_comm_size(fft_grid->comm);
}

/*******************************************************************************
 * \brief Grid has z0 halfplane.
 * \return Return value.
 ******************************************************************************/
bool grid_has_z0_halfplane(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return fft_grid->props.z0_halfplane;
}

/*******************************************************************************
 * \brief Grid is ray distributed.
 * \return Return value.
 ******************************************************************************/
bool grid_is_ray_distributed(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return fft_grid->ray_distribution;
}

/*******************************************************************************
 * \brief Grid get npts gs global.
 * \return Return value.
 ******************************************************************************/
int64_t grid_get_npts_gs_global(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return fft_grid->props.npts_gs_global;
}

/*******************************************************************************
 * \brief Grid get npts local.
 * \return Return value.
 ******************************************************************************/
int64_t grid_get_npts_local(const fft_grid_layout *fft_grid) {
  cp_assert(fft_grid != NULL);
  return fft_grid->npts_local;
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT to the sorted format.
 * \param grid_rs complex-valued data in real space.
 * \param grid_gs complex data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_with_layout(const double complex *restrict grid_rs,
                           double complex *restrict grid_gs,
                           const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_fw_with_layout");

  cp_assert(grid_rs != NULL);
  cp_assert(grid_gs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->ray_distribution) {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_fw_ray(
          grid_rs, true, grid_gs, grid_layout->npts_gs_local,
          grid_layout->npts_global, grid_layout->gspace.index_to_ray,
          grid_layout->proc2local_rs, grid_layout->proc2local_ms,
          grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    } else {
      fft_3d_fw_ray(grid_rs, true, grid_gs, grid_layout->npts_gs_local,
                    grid_layout->npts_global, grid_layout->gspace.index_to_ray,
                    grid_layout->proc2local_rs, grid_layout->proc2local_ms,
                    grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
                    grid_layout->redistribution, grid_layout->comm,
                    grid_layout->sub_comm);
    }
  } else {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_fw_blocked(
          grid_rs, true, grid_gs, grid_layout->gspace.index_to_cart,
          grid_layout->npts_gs_local, grid_layout->npts_global,
          grid_layout->proc2local_rs, grid_layout->proc2local_ms,
          grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
          grid_layout->proc2local_y_gs, grid_layout->redistribution,
          grid_layout->comm, grid_layout->sub_comm);
    } else {
      fft_3d_fw_blocked(
          grid_rs, true, grid_gs, grid_layout->gspace.index_to_cart,
          grid_layout->npts_gs_local, grid_layout->npts_global,
          grid_layout->proc2local_rs, grid_layout->proc2local_ms,
          grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
          grid_layout->proc2local_y_gs, grid_layout->redistribution,
          grid_layout->comm, grid_layout->sub_comm);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT to the blocked format.
 * \param grid_rs complex-valued data in real space.
 * \param grid_gs complex data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_with_layout_to_cart(const double complex *restrict grid_rs,
                                   double complex *restrict grid_gs,
                                   const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_fw_with_layout_to_cart");

  cp_assert(grid_rs != NULL);
  cp_assert(grid_gs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (fft_lib_use_gpu_driver()) {
    fft_3d_gpu_fw_blocked(
        grid_rs, true, grid_gs, NULL, 0, grid_layout->npts_global,
        grid_layout->proc2local_rs, grid_layout->proc2local_ms,
        grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
        grid_layout->proc2local_y_gs, grid_layout->redistribution,
        grid_layout->comm, grid_layout->sub_comm);
  } else {
    fft_3d_fw_blocked(grid_rs, true, grid_gs, NULL, 0, grid_layout->npts_global,
                      grid_layout->proc2local_rs, grid_layout->proc2local_ms,
                      grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
                      grid_layout->proc2local_y_gs, grid_layout->redistribution,
                      grid_layout->comm, grid_layout->sub_comm);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT to the sorted format.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_with_layout_to_cart(const double *restrict grid_rs,
                                       double complex *restrict grid_gs,
                                       const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_fw_r2c_with_layout_to_cart");

  cp_assert(grid_rs != NULL);
  cp_assert(grid_gs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->use_halfspace) {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_fw_r2c_blocked(
          grid_rs, grid_gs, NULL, NULL, 0, 0, grid_layout->npts_global,
          GRID_NPTS_GSPACE(grid_layout), grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    } else {
      fft_3d_fw_r2c_blocked(
          grid_rs, grid_gs, NULL, NULL, 0, 0, grid_layout->npts_global,
          GRID_NPTS_GSPACE(grid_layout), grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    }
  } else {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_fw_blocked(
          (const double complex *)grid_rs, false, grid_gs, NULL, 0,
          grid_layout->npts_global, grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    } else {
      fft_3d_fw_blocked((const double complex *)grid_rs, false, grid_gs, NULL,
                        0, grid_layout->npts_global, grid_layout->proc2local_rs,
                        grid_layout->proc2local_ms, grid_layout->proc2local_gs,
                        grid_layout->proc2local_x_gs,
                        grid_layout->proc2local_y_gs,
                        grid_layout->redistribution, grid_layout->comm,
                        grid_layout->sub_comm);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT to the sorted format.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_with_layout(const double *restrict grid_rs,
                               double complex *restrict grid_gs,
                               const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_fw_r2c_with_layout");

  cp_assert(grid_rs != NULL);
  cp_assert(grid_gs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->use_halfspace) {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_fw_r2c_ray(
            grid_rs, grid_gs, grid_layout->gspace.index_to_ray_pos,
            grid_layout->gspace.index_to_ray_neg,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_ray_pos_conj,
            grid_layout->gspace.number_of_negative_gs_points,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_3d_fw_r2c_ray(
            grid_rs, grid_gs, grid_layout->gspace.index_to_ray_pos,
            grid_layout->gspace.index_to_ray_neg,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_ray_pos_conj,
            grid_layout->gspace.number_of_negative_gs_points,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_fw_r2c_blocked(
            grid_rs, grid_gs, grid_layout->gspace.index_to_cart_pos,
            grid_layout->gspace.index_to_cart_neg,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_negative_gs_points,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
            grid_layout->proc2local_y_gs, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_3d_fw_r2c_blocked(
            grid_rs, grid_gs, grid_layout->gspace.index_to_cart_pos,
            grid_layout->gspace.index_to_cart_neg,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_negative_gs_points,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
            grid_layout->proc2local_y_gs, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      }
    }
  } else {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_fw_ray(
            (const double complex *)grid_rs, false, grid_gs,
            grid_layout->npts_gs_local, grid_layout->npts_global,
            grid_layout->gspace.index_to_ray, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
            grid_layout->rays_per_process, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_3d_fw_ray(
            (const double complex *)grid_rs, false, grid_gs,
            grid_layout->npts_gs_local, grid_layout->npts_global,
            grid_layout->gspace.index_to_ray, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
            grid_layout->rays_per_process, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_fw_blocked(
            (const double complex *)grid_rs, false, grid_gs,
            grid_layout->gspace.index_to_cart, grid_layout->npts_gs_local,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_3d_fw_blocked(
            (const double complex *)grid_rs, false, grid_gs,
            grid_layout->gspace.index_to_cart, grid_layout->npts_gs_local,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      }
    }
  }
  cp_assert(grid_rs != NULL);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param grid_layout FFT grid layout object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs complex-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_with_layout(const double complex *restrict grid_gs,
                           double complex *restrict grid_rs,
                           const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_bw_with_layout");

  cp_assert(grid_gs != NULL);
  cp_assert(grid_rs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->ray_distribution) {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_bw_ray(
          grid_gs, grid_layout->gspace.index_to_ray, grid_layout->npts_gs_local,
          grid_rs, true, grid_layout->npts_global, grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
          grid_layout->rays_per_process, grid_layout->redistribution,
          grid_layout->comm, grid_layout->sub_comm);
    } else {
      fft_3d_bw_ray(grid_gs, grid_layout->gspace.index_to_ray,
                    grid_layout->npts_gs_local, grid_rs, true,
                    grid_layout->npts_global, grid_layout->proc2local_rs,
                    grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
                    grid_layout->rays_per_process, grid_layout->redistribution,
                    grid_layout->comm, grid_layout->sub_comm);
    }
  } else {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_bw_blocked(
          grid_gs, grid_layout->gspace.index_to_cart,
          grid_layout->npts_gs_local, grid_rs, true, grid_layout->npts_global,
          grid_layout->proc2local_rs, grid_layout->proc2local_ms,
          grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
          grid_layout->proc2local_y_gs, grid_layout->redistribution,
          grid_layout->comm, grid_layout->sub_comm);
    } else {
      fft_3d_bw_blocked(
          grid_gs, grid_layout->gspace.index_to_cart,
          grid_layout->npts_gs_local, grid_rs, true, grid_layout->npts_global,
          grid_layout->proc2local_rs, grid_layout->proc2local_ms,
          grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
          grid_layout->proc2local_y_gs, grid_layout->redistribution,
          grid_layout->comm, grid_layout->sub_comm);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param grid_layout FFT grid layout object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs complex-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_with_layout_from_cart(const double complex *restrict grid_gs,
                                     double complex *restrict grid_rs,
                                     const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_bw_with_layout_from_cart");

  cp_assert(grid_gs != NULL);
  cp_assert(grid_rs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (fft_lib_use_gpu_driver()) {
    fft_3d_gpu_bw_blocked(
        grid_gs, NULL, 0, grid_rs, true, grid_layout->npts_global,
        grid_layout->proc2local_rs, grid_layout->proc2local_ms,
        grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
        grid_layout->proc2local_y_gs, grid_layout->redistribution,
        grid_layout->comm, grid_layout->sub_comm);
  } else {
    fft_3d_bw_blocked(grid_gs, NULL, 0, grid_rs, true, grid_layout->npts_global,
                      grid_layout->proc2local_rs, grid_layout->proc2local_ms,
                      grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
                      grid_layout->proc2local_y_gs, grid_layout->redistribution,
                      grid_layout->comm, grid_layout->sub_comm);
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param grid_layout FFT grid layout object.
 * \param grid_gs complex data in reciprocal space.
 * \param grid_rs real-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_with_layout(const double complex *restrict grid_gs,
                               double *restrict grid_rs,
                               const fft_grid_layout *grid_layout) {
  const int fft_timer_handle = fft_timer_start("3d_bw_c2r_with_layout");

  cp_assert(grid_gs != NULL);
  cp_assert(grid_rs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->use_halfspace) {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_bw_c2r_ray(
            grid_gs, grid_layout->gspace.index_to_ray_pos,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_ray_pos_conj,
            grid_layout->gspace.index_to_ray_z0,
            grid_layout->gspace.number_of_ray_z0_points, grid_rs,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_3d_bw_c2r_ray(
            grid_gs, grid_layout->gspace.index_to_ray_pos,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.number_of_ray_pos_conj,
            grid_layout->gspace.index_to_ray_z0,
            grid_layout->gspace.number_of_ray_z0_points, grid_rs,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_x_gs, grid_layout->rays_per_process,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver() &&
          grid_layout->gspace.number_of_z0_gs_points == 0) {
        fft_3d_gpu_bw_c2r_blocked(
            grid_gs, grid_layout->gspace.index_to_cart_pos,
            grid_layout->gspace.number_of_positive_gs_points, grid_rs,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
            grid_layout->proc2local_y_gs, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_3d_bw_c2r_blocked(
            grid_gs, grid_layout->gspace.index_to_cart_pos,
            grid_layout->gspace.number_of_positive_gs_points,
            grid_layout->gspace.index_to_cart_z0,
            grid_layout->gspace.number_of_z0_gs_points, grid_rs,
            grid_layout->npts_global, GRID_NPTS_GSPACE(grid_layout),
            grid_layout->proc2local_rs, grid_layout->proc2local_ms,
            grid_layout->proc2local_gs, grid_layout->proc2local_x_gs,
            grid_layout->proc2local_y_gs, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      }
    }
  } else {
    if (grid_layout->ray_distribution) {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_bw_ray(
            grid_gs, grid_layout->gspace.index_to_ray,
            grid_layout->npts_gs_local, (double complex *)grid_rs, false,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
            grid_layout->rays_per_process, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      } else {
        fft_3d_bw_ray(
            grid_gs, grid_layout->gspace.index_to_ray,
            grid_layout->npts_gs_local, (double complex *)grid_rs, false,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_x_gs,
            grid_layout->rays_per_process, grid_layout->redistribution,
            grid_layout->comm, grid_layout->sub_comm);
      }
    } else {
      if (fft_lib_use_gpu_driver()) {
        fft_3d_gpu_bw_blocked(
            grid_gs, grid_layout->gspace.index_to_cart,
            grid_layout->npts_gs_local, (double complex *)grid_rs, false,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      } else {
        fft_3d_bw_blocked(
            grid_gs, grid_layout->gspace.index_to_cart,
            grid_layout->npts_gs_local, (double complex *)grid_rs, false,
            grid_layout->npts_global, grid_layout->proc2local_rs,
            grid_layout->proc2local_ms, grid_layout->proc2local_gs,
            grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
            grid_layout->redistribution, grid_layout->comm,
            grid_layout->sub_comm);
      }
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param grid_layout FFT grid layout object.
 * \param grid_gs complex data in reciprocal space.
 * \param grid_rs real-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_with_layout_from_cart(const double complex *restrict grid_gs,
                                         double *restrict grid_rs,
                                         const fft_grid_layout *grid_layout) {
  const int fft_timer_handle =
      fft_timer_start("3d_bw_c2r_with_layout_from_cart");

  cp_assert(grid_gs != NULL);
  cp_assert(grid_rs != NULL);
  cp_assert(grid_layout != NULL);
  cp_assert(grid_layout->ref_counter > 0);
  cp_assert(grid_layout->fft.fft_ready && "FFT grid was not set up for FFTs");

  ensure_buffer_size(grid_layout->buffer_size);

  if (grid_layout->use_halfspace) {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_bw_c2r_blocked(
          grid_gs, NULL, 0, grid_rs, grid_layout->npts_global,
          GRID_NPTS_GSPACE(grid_layout), grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    } else {
      fft_3d_bw_c2r_blocked(
          grid_gs, NULL, 0, NULL, 0, grid_rs, grid_layout->npts_global,
          GRID_NPTS_GSPACE(grid_layout), grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    }
  } else {
    if (fft_lib_use_gpu_driver()) {
      fft_3d_gpu_bw_blocked(
          grid_gs, NULL, 0, (double complex *)grid_rs, false,
          grid_layout->npts_global, grid_layout->proc2local_rs,
          grid_layout->proc2local_ms, grid_layout->proc2local_gs,
          grid_layout->proc2local_x_gs, grid_layout->proc2local_y_gs,
          grid_layout->redistribution, grid_layout->comm,
          grid_layout->sub_comm);
    } else {
      fft_3d_bw_blocked(grid_gs, NULL, 0, (double complex *)grid_rs, false,
                        grid_layout->npts_global, grid_layout->proc2local_rs,
                        grid_layout->proc2local_ms, grid_layout->proc2local_gs,
                        grid_layout->proc2local_x_gs,
                        grid_layout->proc2local_y_gs,
                        grid_layout->redistribution, grid_layout->comm,
                        grid_layout->sub_comm);
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief FFT-friendly grid dimension selection.
 *
 * Faithful port of the former Fortran implementation in pw_grid_info.F.
 * All "hmat"/"h_inv" pointers are Fortran (3,3) arrays in column-major order,
 * i.e. element (i,j) is accessed as p[i + 3*j] with 0-based i,j.
 * \author Frederick Stein
 ******************************************************************************/

#define FFT_NUMBER_OF_SMALL_RADICES 81
#define FFT_MAX_COMPUTED_LENGTHS 1024
#define FFT_COMPUTED_LENGTHS_SCRATCH 2048

static const int fft_small_radices[FFT_NUMBER_OF_SMALL_RADICES] = {
    2,   4,   6,   8,   9,   12,  15,  16,  18,  20,   24,  25,  27,  30,
    32,  36,  40,  45,  48,  54,  60,  64,  72,  75,   80,  81,  90,  96,
    100, 108, 120, 125, 128, 135, 144, 150, 160, 162,  180, 192, 200, 216,
    225, 240, 243, 256, 270, 288, 300, 320, 324, 360,  375, 384, 400, 405,
    432, 450, 480, 486, 500, 512, 540, 576, 600, 625,  640, 648, 675, 720,
    729, 750, 768, 800, 810, 864, 900, 960, 972, 1000, 1024};

static int fft_computed_lengths[FFT_MAX_COMPUTED_LENGTHS];
static int fft_computed_nlengths = -1;

/*******************************************************************************
 * \brief Compare int asc.
 * \return Return value.
 ******************************************************************************/
static int compare_int_asc(const void *a, const void *b) {
  const int x = *(const int *)a;
  const int y = *(const int *)b;
  return (x > y) - (x < y);
}

/*******************************************************************************
 * \brief Compute base raised to the power exp.
 * \return Return value.
 ******************************************************************************/
static int fft_int_pow(int base, int exp) {
  int result = 1;
  for (int i = 0; i < exp; i++)
    result *= base;
  return result;
}

/*******************************************************************************
 * \brief Build the table of computed FFT lengths.
 ******************************************************************************/
static void fft_build_computed_lengths(void) {
  if (fft_computed_nlengths >= 0)
    return;
  // The prime-exponent limits follow FFTW's performant radix set.  The
  // resulting lengths are bounded so the list covers the full signed 4-byte
  // integer range without overflow.
  const int maxn_twos = 15, maxn_threes = 3, maxn_fives = 2, maxn_sevens = 1,
            maxn_elevens = 1, maxn = 37748736;
  int tmp[FFT_COMPUTED_LENGTHS_SCRATCH];
  int count = 0;
  for (int h = 0; h <= maxn_twos; h++) {
    const int nmax = 2147483647 / (1 << h); // HUGE(0) / 2**h
    for (int i = 0; i <= maxn_threes; i++) {
      for (int j = 0; j <= maxn_fives; j++) {
        for (int k = 0; k <= maxn_sevens; k++) {
          for (int m = 0; m <= maxn_elevens; m++) {
            long number = (long)fft_int_pow(3, i) * fft_int_pow(5, j) *
                          fft_int_pow(7, k) * fft_int_pow(11, m);
            if (number > nmax)
              continue;
            number = number * (1 << h);
            if (number >= maxn)
              continue;
            if (count < (int)(sizeof(tmp) / sizeof(tmp[0])))
              tmp[count++] = (int)number;
          }
        }
      }
    }
  }
  qsort(tmp, (size_t)count, sizeof(int), compare_int_asc);
  const int take =
      count < FFT_MAX_COMPUTED_LENGTHS ? count : FFT_MAX_COMPUTED_LENGTHS;
  for (int i = 0; i < take; i++)
    fft_computed_lengths[i] = tmp[i];
  fft_computed_nlengths = take;
}

/*******************************************************************************
 * \brief Compute the next supported FFT length.
 * \return Return value.
 ******************************************************************************/
static int fft_radix_next(const int in) {
  for (int i = 0; i < FFT_NUMBER_OF_SMALL_RADICES; i++)
    if (fft_small_radices[i] >= in)
      return fft_small_radices[i];
  fft_build_computed_lengths();
  for (int i = 0; i < fft_computed_nlengths; i++)
    if (fft_computed_lengths[i] >= in)
      return fft_computed_lengths[i];
  cp_assert(0 && "No suitable FFT length found");
  return in;
}

/*******************************************************************************
 * \brief Compute the next supported odd FFT length.
 * \return Return value.
 ******************************************************************************/
static int fft_radix_next_odd(const int in) {
  for (int i = 0; i < FFT_NUMBER_OF_SMALL_RADICES; i++) {
    const int v = fft_small_radices[i];
    if (v >= in && (v % 2 == 1))
      return v;
  }
  fft_build_computed_lengths();
  for (int i = 0; i < fft_computed_nlengths; i++) {
    const int v = fft_computed_lengths[i];
    if (v >= in && (v % 2 == 1))
      return v;
  }
  return in + 1 - (in % 2);
}

/*******************************************************************************
 * \brief Compute the closest supported FFT length.
 * \return Return value.
 ******************************************************************************/
static int fft_radix_closest(const int in) {
  int lower = -1;
  int upper = -1;
  for (int i = 0; i < FFT_NUMBER_OF_SMALL_RADICES; i++) {
    const int v = fft_small_radices[i];
    if (v >= in) {
      upper = v;
      if (i > 0)
        lower = fft_small_radices[i - 1];
      break;
    }
  }
  if (upper < 0) {
    fft_build_computed_lengths();
    for (int i = 0; i < fft_computed_nlengths; i++) {
      const int v = fft_computed_lengths[i];
      if (v >= in) {
        upper = v;
        if (i > 0)
          lower = fft_computed_lengths[i - 1];
        break;
      }
      lower = v;
    }
  }
  if (lower == in)
    return in;
  if (lower < 0)
    return upper;
  if (upper < 0)
    return lower;
  return (in - lower <= upper - in) ? lower : upper;
}

/*******************************************************************************
 * \brief Grid dim radix.
 * \return Return value.
 ******************************************************************************/
int grid_dim_radix(const int in, const int operation) {
  switch (operation) {
  case FFT_RADIX_CLOSEST:
    return fft_radix_closest(in);
  case FFT_RADIX_NEXT:
    return fft_radix_next(in);
  case FFT_RADIX_NEXT_ODD:
    return fft_radix_next_odd(in);
  default:
    cp_assert(0 && "Unknown radix operation.");
    return in;
  }
}

/*******************************************************************************
 * \brief Grid dim n for fft.
 ******************************************************************************/
void grid_dim_n_for_fft(const int n[3], const bool odd, int out[3]) {
  for (int i = 0; i < 3; i++)
    out[i] = odd ? fft_radix_next_odd(n[i]) : fft_radix_next(n[i]);
}

/*******************************************************************************
 * \brief Grid dim n from cutoff.
 ******************************************************************************/
static void grid_dim_n_from_cutoff(const double *hmat, const double cutoff,
                                   int n[3]) {
  const double twopi = 2.0 * acos(-1.0);
  for (int i = 0; i < 3; i++) {
    double alat = 0.0;
    for (int j = 0; j < 3; j++) {
      const double v = hmat[j + 3 * i];
      alat += v * v;
    }
    cp_assert(alat != 0.0);
    n[i] = 2 * (int)floor(sqrt(2.0 * cutoff * alat) / twopi) + 1;
  }
}

/*******************************************************************************
 * \brief Grid dim bounds from n.
 ******************************************************************************/
void grid_dim_bounds_from_n(const int npts[3], int *bounds) {
  // "bounds" is a Fortran INTEGER(2,3) array in column-major order:
  // element (row,col) -> bounds[row + 2*col].
  for (int i = 0; i < 3; i++) {
    const int lo = -(npts[i] / 2);
    bounds[0 + 2 * i] = lo;
    bounds[1 + 2 * i] = lo + npts[i] - 1;
  }
}

#define FFT_CUTOFF_EPSILON 1.0e-8

/*******************************************************************************
 * \brief Grid dim find cutoff.
 * \return Return value.
 ******************************************************************************/
double grid_dim_find_cutoff(const int npts[3], const double *h_inv) {
  const double twopi = 2.0 * acos(-1.0);
  double gcut = 1.0e300;
  for (int row = 0; row < 3; row++) {
    // (npts-1)/2 is an integer division in the Fortran original.
    const double half = (double)((npts[row] - 1) / 2);
    double length2 = 0.0;
    for (int j = 0; j < 3; j++) {
      const double g = twopi * h_inv[row + 3 * j] * half;
      length2 += g * g;
    }
    const double length = sqrt(length2);
    if (length < gcut)
      gcut = length;
  }
  // Retained legacy safety margin from pw_find_cutoff: keep the boundary
  // shell out despite round-off.
  return gcut - FFT_CUTOFF_EPSILON;
}

/*******************************************************************************
 * \brief Grid dim init setup.
 ******************************************************************************/
void grid_dim_init_setup(const double *hmat, const double cutoff,
                         const bool spherical, const bool odd,
                         const bool fft_usage, const int ncommensurate,
                         const int icommensurate, const int *ref_npts,
                         const int *n_orig, int n[3]) {
  const int my_icommensurate = (ncommensurate > 0) ? icommensurate : 0;

  if (my_icommensurate > 1) {
    cp_assert(ref_npts != NULL);
    const int factor = 1 << (my_icommensurate - 1);
    for (int i = 0; i < 3; i++) {
      cp_assert(ref_npts[i] % factor == 0);
      n[i] = ref_npts[i] / factor;
    }
    return;
  }

  // --- pw_grid_find_n ---
  if (n_orig != NULL) {
    for (int i = 0; i < 3; i++)
      n[i] = n_orig[i];
  } else {
    cp_assert(cutoff > 0.0);
    grid_dim_n_from_cutoff(hmat, cutoff, n);
  }

  if (fft_usage) {
    grid_dim_n_for_fft(n, odd, n);

    if (!spherical) {
      int ntest[3] = {n[0], n[1], n[2]};
      if (ncommensurate > 0) {
        for (int idir = 0; idir < 3; idir++) {
          for (;;) {
            n[idir] = fft_radix_next(ntest[idir]);
            bool subgrid_is_ok = true;
            for (int t = 1; t <= ncommensurate - 1; t++) {
              const int factor = 1 << (ncommensurate - t);
              const int nsubgrid = n[idir] / factor;
              const int nsubgrid_new = fft_radix_next(nsubgrid);
              subgrid_is_ok =
                  (nsubgrid == nsubgrid_new) && (n[idir] % factor == 0);
              if (!subgrid_is_ok)
                break;
            }
            if (subgrid_is_ok)
              break;
            ntest[idir] = n[idir] + 1;
          }
        }
      }
    }
  } else {
    if (odd)
      for (int i = 0; i < 3; i++)
        n[i] = n[i] + ((n[i] + 1) % 2);
  }
}

/*******************************************************************************
 * \brief Decide the distributed g-space layout policy (port of the former
 *        Fortran logic in pw_grids.F: blocked_local_for_ray / use_ray).
 *
 * blocked_policy: 0 = do_pw_grid_blocked_false, 1 = ..._true, 2 = ..._free.
 * \author Frederick Stein
 ******************************************************************************/
static bool grid_use_ray_distribution(const int num_pe, const int pgrid0,
                                      const int pgrid1, const bool spherical,
                                      const bool halfspace,
                                      const int blocked_policy) {
  bool blocked;
  if (blocked_policy == 0) { // do_pw_grid_blocked_false
    blocked = false;
  } else if (blocked_policy == 1) { // do_pw_grid_blocked_true
    blocked = true;
  } else { // do_pw_grid_blocked_free
    // blocked_local_for_ray: .NOT.(pgrid(1)==pgrid(1)*pgrid(2) .AND.
    // pgrid(2)==1)
    blocked = !((pgrid0 == pgrid0 * pgrid1) && (pgrid1 == 1));
  }
  bool use_ray = spherical || halfspace || !blocked;
  if (num_pe <= 1) // pw_grid%para%mode /= PW_MODE_DISTRIBUTED
    use_ray = false;
  return use_ray;
}

/*******************************************************************************
 * \brief Generate the g-space distribution and the associated bookkeeping
 *        (port of the orchestration in pw_grid_distribute).
 *
 * Chooses the local or distributed g-space generation, then reports the local
 * and global number of g-vectors and the "ngpts_local" count.
 * \author Frederick Stein
 ******************************************************************************/
static void grid_distribute_g_space(fft_grid_layout *g,
                                    const bool is_local_mode) {
  const int fft_timer_handle = fft_timer_start("grid_distr_g_space");

  cp_assert(g != NULL);
  if (is_local_mode) {
    grid_generate_local_g_space(g);
    g->props.npts_gs_global = (int64_t)g->npts_gs_local;
    g->npts_local = (int64_t)g->npts_global[0] * (int64_t)g->npts_global[1] *
                    (int64_t)g->npts_global[2];
  } else {
    grid_generate_g_space(g);
    g->props.npts_gs_global = (int64_t)g->npts_gs_local;
    cp_mpi_sum_int64(&g->props.npts_gs_global, 1, g->comm);
    if (g->ray_distribution) {
      const int me = cp_mpi_comm_rank(g->comm);
      g->npts_local = (int64_t)g->proc2local_rs[me][0][1] *
                      (int64_t)g->proc2local_rs[me][1][1] *
                      (int64_t)g->proc2local_rs[me][2][1];
    } else {
      g->npts_local = (int64_t)g->npts_gs_local;
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Fill the real-space x-plane ownership map (port of the pos_of_x
 *        bookkeeping formerly done in pw_grid_distribute).
 * \author Frederick Stein
 ******************************************************************************/
void grid_get_pos_of_x(const fft_grid_layout *g, const int num_x,
                       int *pos_of_x) {
  const int fft_timer_handle = fft_timer_start("grid_get_pos_of_x");

  cp_assert(g != NULL && pos_of_x != NULL && num_x >= 0);
  const int np = cp_mpi_comm_size(g->comm);
  for (int i = 0; i < num_x; i++)
    pos_of_x[i] = 0;
  if (g->proc2local_rs == NULL) {
    fft_stop_timer(fft_timer_handle);
    return;
  }
  // proc2local_rs is stored in (z, y, x) order, so the x component is index 2.
  // Its ranges may be expressed relative to the grid's global x origin (which
  // can be negative for centered grids), so shift them to a 0-based index.
  int origin = g->proc2local_rs[0][2][0];
  for (int p = 1; p < np; p++)
    if (g->proc2local_rs[p][2][0] < origin)
      origin = g->proc2local_rs[p][2][0];
  for (int p = 0; p < np; p++) {
    const int start = g->proc2local_rs[p][2][0];
    const int len = g->proc2local_rs[p][2][1];
    for (int i = 0; i < len; i++) {
      const int idx = start + i - origin;
      if (idx >= 0 && idx < num_x)
        pos_of_x[idx] = p;
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Report whether the local g-space contains G=0 and the index of the
 *        first non-zero g-vector (port of the scan in pw_grid_assign).
 * \author Frederick Stein
 ******************************************************************************/
void grid_get_g0_info(const fft_grid_layout *g, int *have_g0, int *first_gne0) {
  const int fft_timer_handle = fft_timer_start("grid_get_g0_info");

  cp_assert(g != NULL && have_g0 != NULL && first_gne0 != NULL);
  *have_g0 = 0;
  *first_gne0 = 1;
  for (int i = 0; i < g->npts_gs_local; i++) {
    if (g->gspace.index_to_g[i][0] == 0 && g->gspace.index_to_g[i][1] == 0 &&
        g->gspace.index_to_g[i][2] == 0) {
      *have_g0 = 1;
      *first_gne0 = 2;
      break;
    }
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Fill the PW grid-map (g_hatmap) from the shifted indices, choosing
 *        the local or the distributed mapping (port of pw_grid_create_ghatmap).
 * \author Frederick Stein
 ******************************************************************************/
void grid_get_ghatmap(const fft_grid_layout *g, const int *g_hat,
                      const int npts[3], const int nmaps, int *ghatmap) {
  const int fft_timer_handle = fft_timer_start("grid_get_ghatmap");

  cp_assert(g != NULL && g_hat != NULL && ghatmap != NULL);
  const int ng = g->npts_gs_local;
  if (cp_mpi_comm_size(g->comm) == 1) {
    grid_get_local_ghatmap(g_hat, ng, nmaps, npts, ghatmap);
  } else {
    int *tmp = malloc((size_t)2 * (size_t)imax(ng, 1) * sizeof(int));
    cp_assert(tmp != NULL);
    grid_get_index_to_fft(g, g_hat, tmp);
    for (int i = 0; i < ng; i++) {
      ghatmap[i] = tmp[2 * i];
      if (nmaps > 1)
        ghatmap[ng + i] = tmp[2 * i + 1];
    }
    free(tmp);
  }
  fft_stop_timer(fft_timer_handle);
}

// EOF
