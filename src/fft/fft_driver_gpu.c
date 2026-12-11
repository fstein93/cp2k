/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_driver.h"
#include "fft_driver_gpu.h"
#include "../offload/offload_runtime.h"
#include "fft_lib.h"
#include "fft_lib_cufftmp_mpi.h"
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
#define FFT_H2D(dst, src, size)                                                \
  offloadMemcpyAsyncHtoD((dst), (src), (size), FFT_STREAM)
#define FFT_D2H(dst, src, size)                                                \
  do {                                                                         \
    offloadMemcpyAsyncDtoH((dst), (src), (size), FFT_STREAM);                  \
    offloadStreamSynchronize(FFT_STREAM);                                      \
  } while (0)

static inline void reorder_gather_index(const double complex *src,
                                        double complex *dst, const int *idx,
                                        const int n, const double scale,
                                        const bool conj, void *fft_stream) {
  int *map = fft_gpu_get_device_map(idx, n, FFT_STREAM);
  fft_gpu_launch_gather_index((const double *)src, (double *)dst, map, n, scale,
                              conj, FFT_STREAM);
}

static inline void reorder_scatter_pairs(const double complex *src,
                                         double complex *dst,
                                         const int (*idx)[2], const int n,
                                         const double scale, const bool conj,
                                         void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, FFT_STREAM);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n,
                               scale, conj, false, FFT_STREAM);
}

static inline void reorder_scatter_index(const double complex *src,
                                         double complex *dst, const int *idx,
                                         const int n, const double scale,
                                         const bool conj, void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map(idx, n, FFT_STREAM);
  fft_gpu_launch_scatter_index((const double *)src, (double *)dst, map, n,
                               scale, conj, FFT_STREAM);
}

static inline void reorder_scatter_pairs_reverse(
    const double complex *src, double complex *dst, const int (*idx)[2],
    const int n, const double scale, const bool conj, void *fft_stream) {
  (void)fft_stream;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, FFT_STREAM);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n,
                               scale, conj, true, FFT_STREAM);
}

// Fused scatter of up to three index-pair sections in one kernel launch.
static inline void reorder_scatter_pairs_multi(
    const double complex *src, double complex *dst, const int (*idx0)[2],
    const int n0, const bool conj0, const int (*idx1)[2], const int n1,
    const bool conj1, const int (*idx2)[2], const int n2, const bool conj2,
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
static inline int gpu_index_pairs_source_extent(const int (*idx)[2],
                                                const int n) {
  int extent = 0;
  for (int i = 0; i < n; i++)
    if (idx[i][0] + 1 > extent)
      extent = idx[i][0] + 1;
  return extent;
}

/* Device-to-device helper variants. Grid operands are GPU pointers and all
 * work is enqueued on the caller-supplied stream. Index maps stay host-side and
 * are resolved through the internal device-map cache. The matching *_host
 * helpers below remain as H2D -> device -> D2H staging wrappers. */

static inline void gpu_transpose_2d_device(
    const void *src, void *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const int element_doubles,
    void *stream) {
  fft_gpu_launch_transpose_2d(
      (const double *)src, (double *)dst, number_of_columns, number_of_rows,
      leading_dimension_src, leading_dimension_dst, element_doubles,
      (offloadStream_t)stream);
}

static inline void gpu_transpose_2d_block_device(
    const void *src, void *dst, const int number_of_columns,
    const int number_of_rows, const int block_size,
    const long long total_columns_src, const long long total_block_src,
    const long long total_columns_dst, const long long total_block_dst,
    const int element_doubles, void *stream) {
  fft_gpu_launch_transpose_2d_block(
      (const double *)src, (double *)dst, number_of_columns, number_of_rows,
      block_size, total_columns_src, total_block_src, total_columns_dst,
      total_block_dst, element_doubles, (offloadStream_t)stream);
}

static inline void gpu_transpose_xyz2zyx_device(
    const void *src, void *dst, const int npts_0, const int npts_1,
    const int npts_2, const long long local_dim_1, const long long local_dim_2,
    const long long local_dim_transposed_0,
    const long long local_dim_transposed_2, const int element_doubles,
    void *stream) {
  fft_gpu_launch_transpose_xyz2zyx(
      (const double *)src, (double *)dst, npts_0, npts_1, npts_2, local_dim_1,
      local_dim_2, local_dim_transposed_0, local_dim_transposed_2,
      element_doubles, (offloadStream_t)stream);
}

static inline void gpu_transpose_local_complex_device(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int total_number_of_columns_grid,
    const int total_number_of_columns_out, void *stream) {
  gpu_transpose_2d_device(grid, grid_out, number_of_columns_grid,
                          number_of_rows_grid, total_number_of_columns_grid,
                          total_number_of_columns_out, 2, stream);
}

static inline void gpu_transpose_local_double_device(
    const double *restrict grid, double *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int total_number_of_columns_grid,
    const int total_number_of_columns_out, void *stream) {
  gpu_transpose_2d_device(grid, grid_out, number_of_columns_grid,
                          number_of_rows_grid, total_number_of_columns_grid,
                          total_number_of_columns_out, 1, stream);
}

static inline void gpu_transpose_local_complex_block_device(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int block_size, const int total_number_of_columns_grid,
    const int total_block_size_grid,
    const int total_number_of_columns_out, const int total_block_size_out,
    void *stream) {
  if (block_size == 1) {
    gpu_transpose_local_complex_device(
        grid, grid_out, number_of_columns_grid, number_of_rows_grid,
        number_of_columns_grid, number_of_rows_grid, stream);
    return;
  }
  gpu_transpose_2d_block_device(
      grid, grid_out, number_of_columns_grid, number_of_rows_grid, block_size,
      total_number_of_columns_grid, total_block_size_grid,
      total_number_of_columns_out, total_block_size_out, 2, stream);
}

static inline void gpu_transpose_local_double_block_device(
    const double *restrict grid, double *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int block_size, const int total_number_of_columns_grid,
    const int total_block_size_grid,
    const int total_number_of_columns_out, const int total_block_size_out,
    void *stream) {
  if (block_size == 1) {
    gpu_transpose_local_double_device(
        grid, grid_out, number_of_columns_grid, number_of_rows_grid,
        total_number_of_columns_grid, total_number_of_columns_out, stream);
    return;
  }
  gpu_transpose_2d_block_device(
      grid, grid_out, number_of_columns_grid, number_of_rows_grid, block_size,
      total_number_of_columns_grid, total_block_size_grid,
      total_number_of_columns_out, total_block_size_out, 1, stream);
}

static inline void gpu_transpose_xyz2zyx_complex_device(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int npts_0, const int npts_1, const int npts_2,
    const int local_dim_1, const int local_dim_2,
    const int local_dim_transposed_0, const int local_dim_transposed_2,
    void *stream) {
  gpu_transpose_xyz2zyx_device(grid, grid_out, npts_0, npts_1, npts_2,
                               local_dim_1, local_dim_2,
                               local_dim_transposed_0,
                               local_dim_transposed_2, 2, stream);
}

static inline void gpu_transpose_xyz2zyx_double_device(
    const double *restrict grid, double *restrict grid_out, const int npts_0,
    const int npts_1, const int npts_2, const int local_dim_1,
    const int local_dim_2, const int local_dim_transposed_0,
    const int local_dim_transposed_2, void *stream) {
  gpu_transpose_xyz2zyx_device(grid, grid_out, npts_0, npts_1, npts_2,
                               local_dim_1, local_dim_2,
                               local_dim_transposed_0,
                               local_dim_transposed_2, 1, stream);
}

static inline void gpu_reorder_gather_device(const double complex *src,
                                             const int *idx,
                                             double complex *dst, const int n,
                                             const double scale,
                                             void *stream) {
  int *map = fft_gpu_get_device_map(idx, n, stream);
  fft_gpu_launch_gather_index((const double *)src, (double *)dst, map, n, scale,
                              false, (offloadStream_t)stream);
}

static inline void gpu_copy_scale_device(const double complex *src,
                                         double complex *dst, const int n,
                                         const double scale, void *stream) {
  if (dst != src)
    offloadMemcpyAsyncDtoD((void *)dst, (const void *)src,
                           (size_t)n * sizeof(double complex),
                           (offloadStream_t)stream);
  fft_gpu_launch_scale((double *)dst, scale, n, (offloadStream_t)stream);
}

static inline void gpu_scatter_index_device(const double complex *src,
                                            const int *idx,
                                            double complex *dst, const int n,
                                            void *stream) {
  if (n <= 0)
    return;
  int *map = fft_gpu_get_device_map(idx, n, stream);
  fft_gpu_launch_scatter_index((const double *)src, (double *)dst, map, n, 1.0,
                               false, (offloadStream_t)stream);
}

static inline void gpu_scatter_index_pairs_input_device(
    const double complex *src, const int (*idx)[2], double complex *dst,
    const int n, const bool conj, void *stream) {
  if (n <= 0)
    return;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, stream);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n, 1.0,
                               conj, true, (offloadStream_t)stream);
}

static inline void gpu_scatter_index_pairs_device(
    const double complex *src, const int (*idx)[2], double complex *dst,
    const int n, const double scale, const bool conj, void *stream) {
  if (n <= 0)
    return;
  int *map = fft_gpu_get_device_map((const int *)idx, 2 * n, stream);
  fft_gpu_launch_scatter_pairs((const double *)src, (double *)dst, map, n,
                               scale, conj, false, (offloadStream_t)stream);
}

static inline void gpu_scale_device(double complex *data, const int n,
                                    const double scale, void *stream) {
  fft_gpu_launch_scale((double *)data, scale, n, (offloadStream_t)stream);
}

static inline void gpu_real_to_complex_device(const double *src,
                                              double complex *dst, const int n,
                                              void *stream) {
  fft_gpu_launch_real_to_complex(src, (double *)dst, n,
                                 (offloadStream_t)stream);
}

static inline void gpu_complex_to_real_device(const double complex *src,
                                              double *dst, const int n,
                                              void *stream) {
  fft_gpu_launch_complex_to_real((const double *)src, dst, n,
                                 (offloadStream_t)stream);
}


static inline void gpu_transpose_2d_host(
    const void *src, void *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const int element_doubles) {
  void *fft_stream = fft_gpu_get_stream();
  const long long src_extent =
      (long long)(number_of_rows - 1) * leading_dimension_src +
      number_of_columns;
  const long long dst_extent =
      (long long)(number_of_columns - 1) * leading_dimension_dst +
      number_of_rows;
  const long long extent = src_extent > dst_extent ? src_extent : dst_extent;
  fft_gpu_ensure_buffer_size(
      element_doubles == 2 ? (int)extent : (int)((extent + 1) / 2));
  double *d1 = (double *)fft_gpu_get_buffer_1();
  double *d2 = (double *)fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, src_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
  gpu_transpose_2d_device(d1, d2, number_of_columns, number_of_rows,
                          leading_dimension_src, leading_dimension_dst,
                          element_doubles, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, dst_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
}

static inline void gpu_transpose_2d_block_host(
    const void *src, void *dst, const int number_of_columns,
    const int number_of_rows, const int block_size,
    const long long total_columns_src, const long long total_block_src,
    const long long total_columns_dst, const long long total_block_dst,
    const int element_doubles) {
  void *fft_stream = fft_gpu_get_stream();
  const long long src_extent =
      ((long long)(number_of_rows - 1) * total_columns_src +
       (number_of_columns - 1)) *
          total_block_src +
      block_size;
  const long long dst_extent =
      ((long long)(number_of_columns - 1) * total_columns_dst +
       (number_of_rows - 1)) *
          total_block_dst +
      block_size;
  const long long extent = src_extent > dst_extent ? src_extent : dst_extent;
  fft_gpu_ensure_buffer_size(
      element_doubles == 2 ? (int)extent : (int)((extent + 1) / 2));
  double *d1 = (double *)fft_gpu_get_buffer_1();
  double *d2 = (double *)fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, src_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
  gpu_transpose_2d_block_device(
      d1, d2, number_of_columns, number_of_rows, block_size, total_columns_src,
      total_block_src, total_columns_dst, total_block_dst, element_doubles,
      fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, dst_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
}

static inline void gpu_transpose_xyz2zyx_host(
    const void *src, void *dst, const int npts_0, const int npts_1,
    const int npts_2, const long long local_dim_1, const long long local_dim_2,
    const long long local_dim_transposed_0,
    const long long local_dim_transposed_2, const int element_doubles) {
  void *fft_stream = fft_gpu_get_stream();
  const long long src_extent =
      (long long)(npts_1 - 1) * local_dim_2 +
      (long long)(npts_0 - 1) * local_dim_1 * local_dim_2 + npts_2;
  const long long dst_extent =
      (long long)(npts_1 - 1) * local_dim_transposed_2 +
      (long long)(npts_2 - 1) * local_dim_transposed_0 *
          local_dim_transposed_2 +
      npts_0;
  const long long extent = src_extent > dst_extent ? src_extent : dst_extent;
  fft_gpu_ensure_buffer_size(
      element_doubles == 2 ? (int)extent : (int)((extent + 1) / 2));
  double *d1 = (double *)fft_gpu_get_buffer_1();
  double *d2 = (double *)fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, src_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
  gpu_transpose_xyz2zyx_device(
      d1, d2, npts_0, npts_1, npts_2, local_dim_1, local_dim_2,
      local_dim_transposed_0, local_dim_transposed_2, element_doubles,
      fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, dst_extent * element_doubles * sizeof(double),
                         FFT_STREAM);
}

static inline void gpu_transpose_local_complex_host(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int total_number_of_columns_grid,
    const int total_number_of_columns_out) {
  gpu_transpose_2d_host(grid, grid_out, number_of_columns_grid,
                        number_of_rows_grid, total_number_of_columns_grid,
                        total_number_of_columns_out, 2);
}

static inline void gpu_transpose_local_double_host(
    const double *restrict grid, double *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int total_number_of_columns_grid,
    const int total_number_of_columns_out) {
  gpu_transpose_2d_host(grid, grid_out, number_of_columns_grid,
                        number_of_rows_grid, total_number_of_columns_grid,
                        total_number_of_columns_out, 1);
}

static inline void gpu_transpose_local_complex_block_host(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int block_size, const int total_number_of_columns_grid,
    const int total_block_size_grid,
    const int total_number_of_columns_out, const int total_block_size_out) {
  if (block_size == 1) {
    gpu_transpose_local_complex_host(grid, grid_out, number_of_columns_grid,
                                     number_of_rows_grid,
                                     number_of_columns_grid, number_of_rows_grid);
    return;
  }
  gpu_transpose_2d_block_host(
      grid, grid_out, number_of_columns_grid, number_of_rows_grid, block_size,
      total_number_of_columns_grid, total_block_size_grid,
      total_number_of_columns_out, total_block_size_out, 2);
}

static inline void gpu_transpose_local_double_block_host(
    const double *restrict grid, double *restrict grid_out,
    const int number_of_columns_grid, const int number_of_rows_grid,
    const int block_size, const int total_number_of_columns_grid,
    const int total_block_size_grid,
    const int total_number_of_columns_out,
    const int total_block_size_out) {
  if (block_size == 1) {
    gpu_transpose_local_double_host(grid, grid_out, number_of_columns_grid,
                                    number_of_rows_grid,
                                    total_number_of_columns_grid,
                                    total_number_of_columns_out);
    return;
  }
  gpu_transpose_2d_block_host(
      grid, grid_out, number_of_columns_grid, number_of_rows_grid, block_size,
      total_number_of_columns_grid, total_block_size_grid,
      total_number_of_columns_out, total_block_size_out, 1);
}

static inline void gpu_transpose_xyz2zyx_complex_host(
    const double complex *restrict grid, double complex *restrict grid_out,
    const int npts_0, const int npts_1, const int npts_2,
    const int local_dim_1, const int local_dim_2,
    const int local_dim_transposed_0, const int local_dim_transposed_2) {
  gpu_transpose_xyz2zyx_host(grid, grid_out, npts_0, npts_1, npts_2,
                             local_dim_1, local_dim_2,
                             local_dim_transposed_0,
                             local_dim_transposed_2, 2);
}

static inline void gpu_transpose_xyz2zyx_double_host(
    const double *restrict grid, double *restrict grid_out, const int npts_0,
    const int npts_1, const int npts_2, const int local_dim_1,
    const int local_dim_2, const int local_dim_transposed_0,
    const int local_dim_transposed_2) {
  gpu_transpose_xyz2zyx_host(grid, grid_out, npts_0, npts_1, npts_2,
                             local_dim_1, local_dim_2,
                             local_dim_transposed_0,
                             local_dim_transposed_2, 1);
}

static inline void gpu_reorder_gather_host(const double complex *src,
                                           const int *idx,
                                           double complex *dst, const int n,
                                           const double scale) {
  void *fft_stream = fft_gpu_get_stream();
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
  gpu_reorder_gather_device(d1, idx, d2, n, scale, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_copy_scale_host(const double complex *src,
                                        double complex *dst, const int n,
                                        const double scale) {
  void *fft_stream = fft_gpu_get_stream();
  fft_gpu_ensure_buffer_size(n);
  double complex *d1 = fft_gpu_get_buffer_1();
  offloadMemcpyAsyncHtoD(d1, src, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
  gpu_copy_scale_device(d1, d1, n, scale, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d1, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_scatter_index_host(const double complex *src,
                                           const int *idx, double complex *dst,
                                           const int n) {
  if (n <= 0)
    return;
  void *fft_stream = fft_gpu_get_stream();
  long long dst_extent = 0;
  for (int i = 0; i < n; i++) {
    if ((long long)idx[i] + 1 > dst_extent)
      dst_extent = (long long)idx[i] + 1;
  }
  fft_gpu_ensure_buffer_size((int)dst_extent);
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
  offloadMemcpyAsyncHtoD(d2, dst,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
  gpu_scatter_index_device(d1, idx, d2, n, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_scatter_index_pairs_input_host(
    const double complex *src, const int (*idx)[2], double complex *dst,
    const int n, const bool conj) {
  if (n <= 0)
    return;
  long long src_extent = 0, dst_extent = 0;
  for (int i = 0; i < n; i++) {
    const int si = idx[i][0];
    const int di = idx[i][1];
    if ((long long)si + 1 > src_extent)
      src_extent = (long long)si + 1;
    if ((long long)di + 1 > dst_extent)
      dst_extent = (long long)di + 1;
  }
  const long long extent = src_extent > dst_extent ? src_extent : dst_extent;
  void *fft_stream = fft_gpu_get_stream();
  fft_gpu_ensure_buffer_size((int)extent);
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src,
                         (size_t)src_extent * sizeof(double complex),
                         FFT_STREAM);
  offloadMemcpyAsyncHtoD(d2, dst,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
  gpu_scatter_index_pairs_input_device(d1, idx, d2, n, conj, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_scatter_index_pairs_host(const double complex *src,
                                                const int (*idx)[2],
                                                double complex *dst,
                                                const int n, const double scale,
                                                const bool conj) {
  if (n <= 0)
    return;
  long long src_extent = 0, dst_extent = 0;
  for (int i = 0; i < n; i++) {
    const int di = idx[i][0];
    const int si = idx[i][1];
    if ((long long)si + 1 > src_extent)
      src_extent = (long long)si + 1;
    if ((long long)di + 1 > dst_extent)
      dst_extent = (long long)di + 1;
  }
  const long long extent = src_extent > dst_extent ? src_extent : dst_extent;
  void *fft_stream = fft_gpu_get_stream();
  fft_gpu_ensure_buffer_size((int)extent);
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src,
                         (size_t)src_extent * sizeof(double complex),
                         FFT_STREAM);
  offloadMemcpyAsyncHtoD(d2, dst,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
  gpu_scatter_index_pairs_device(d1, idx, d2, n, scale, conj, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2,
                         (size_t)dst_extent * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_scale_host(double complex *data, const int n,
                                  const double scale) {
  void *fft_stream = fft_gpu_get_stream();
  double complex *d1 = fft_gpu_get_buffer_1();
  offloadMemcpyAsyncHtoD(d1, data, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
  gpu_scale_device(d1, n, scale, fft_stream);
  offloadMemcpyAsyncDtoH(data, d1, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_real_to_complex_host(const double *src,
                                            double complex *dst, const int n) {
  void *fft_stream = fft_gpu_get_stream();
  fft_gpu_ensure_buffer_size((n + 1) / 2);
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, (size_t)n * sizeof(double), FFT_STREAM);
  gpu_real_to_complex_device((const double *)d1, d2, n, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
}

static inline void gpu_complex_to_real_host(const double complex *src,
                                             double *dst, const int n) {
  void *fft_stream = fft_gpu_get_stream();
  fft_gpu_ensure_buffer_size(n);
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  offloadMemcpyAsyncHtoD(d1, src, (size_t)n * sizeof(double complex),
                         FFT_STREAM);
  gpu_complex_to_real_device(d1, (double *)d2, n, fft_stream);
  offloadMemcpyAsyncDtoH(dst, d2, (size_t)n * sizeof(double), FFT_STREAM);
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
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_gpu_blocked");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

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
          true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0], grid_buffer_dev_1,
          grid_buffer_dev_2);
      fft_gpu_register_1d_local(
          false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_1,
          grid_buffer_dev_2);

      // Perform the second FFT
      fft_gpu_register_1d_local(
          true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
          fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1], grid_buffer_dev_2,
          grid_buffer_dev_1);
      fft_gpu_register_1d_local(
          false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
          npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_dev_2,
          grid_buffer_dev_1);
    }

    fft_gpu_register_1d_local(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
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
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      fft_gpu_register_1d_local(
          true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0], grid_buffer_dev_1,
          grid_buffer_dev_2);
      fft_gpu_register_1d_local(
          false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_dev_2,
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
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_gpu_r2c_blocked");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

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
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2);
      fft_gpu_register_1d_c2r_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_1, (double *)grid_buffer_dev_2);

      // Perform the second FFT
      fft_gpu_register_1d_local(
          true, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
          fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1], grid_buffer_dev_2,
          grid_buffer_dev_1);
      fft_gpu_register_1d_local(
          false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
          npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_dev_2,
          grid_buffer_dev_1);
    }
    fft_gpu_register_1d_local(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    // Perform the first FFT
    fft_gpu_register_1d_r2c_local(
        npts_global[0], npts_global[1] * fft_sizes_rs[2], true, false,
        npts_global[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
    fft_gpu_register_1d_local(
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_rs[2], true,
        false, npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
        grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    fft_gpu_register_1d_local(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                              npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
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
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2);
      fft_gpu_register_1d_c2r_local(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    }
  } else {

    // first FFT (x,y,z) -> (x,y,z)
    fft_gpu_register_1d_r2c_local(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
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
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_gpu_ray");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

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
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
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
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_local(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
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
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "fft_register_3d_gpu_r2c_ray");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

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
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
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
        npts_global[0], npts_global[1] * fft_sizes_ms[2], true, false,
        npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], npts_global[1] * fft_sizes_ms[2], false, true,
        npts_global[0] / 2 + 1, npts_global[1] * fft_sizes_ms[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_register_1d_local(
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], true,
        false, npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
        grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(
        false, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], false,
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2],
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
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_register_1d_local(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_local(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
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
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
        (double *)grid_buffer_dev_1, grid_buffer_dev_2);
    fft_gpu_register_1d_c2r_local(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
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
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
static void ray_fw_c2c_2d_device(const double complex *grid_rs,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out);
static void ray_fw_r2c_2d_device(const double *grid_rs,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out);
static void ray_bw_c2c_2d_device(const double complex *grid_in,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_rs);
static void ray_bw_c2r_2d_device(const double complex *grid_in,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double *grid_rs);

/* Device-resident (cuFFTMp) variants used by the blocked R2C/C2R branches. */
static void ray_fw_r2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm);
static void ray_bw_c2r_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm);

/* Device-to-device versions used by the blocked pencil branches. */
static double complex *ray_fw_c2c_2d_device_d2d(
    const double complex *grid_rs, bool is_complex, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    void *fft_stream) {
  const int rs_vol = (int)product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  fft_gpu_ensure_buffer_size(imax(rs_vol, req));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  double complex *din, *dout;
  if (is_complex) {
    if (fft_sizes_rs[2] == 1)
      fft_gpu_launch_transpose_2d((const double *)grid_rs, (double *)d2,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[1], fft_sizes_rs[0], 2,
                                  FFT_STREAM);
    else
      fft_gpu_launch_transpose_2d_block(
          (const double *)grid_rs, (double *)d2, fft_sizes_rs[1],
          fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
          fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2, FFT_STREAM);
    din = d2;
    dout = d1;
  } else {
    fft_gpu_launch_real_to_complex((const double *)grid_rs, (double *)d2, rs_vol,
                                   FFT_STREAM);
    if (fft_sizes_rs[2] == 1)
      fft_gpu_launch_transpose_2d((const double *)d2, (double *)d1,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[1], fft_sizes_rs[0], 2,
                                  FFT_STREAM);
    else
      fft_gpu_launch_transpose_2d_block(
          (const double *)d2, (double *)d1, fft_sizes_rs[1],
          fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
          fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2, FFT_STREAM);
    din = d1;
    dout = d2;
  }
  fft_cufftmp_mpi_2d_distributed_device(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, din, dout, fft_stream);
  return dout;
}

static void ray_bw_c2c_2d_device_d2d(
    const double complex *dev_in, bool is_complex, const int fft_sizes_rs[3],
    const int npts_global[3], int number_of_ffts, const cp_mpi_comm_t sub_comm,
    double complex *grid_rs, void *fft_stream) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_bw_c2c_2d_device_d2d");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  const int rs_vol = (int)product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  fft_gpu_ensure_buffer_size(imax(rs_vol, req));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  double complex *dout = (dev_in == d1) ? d2 : d1;
  fft_cufftmp_mpi_2d_distributed_device(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_in, dout, fft_stream);
  double complex *dtmp = (dout == d1) ? d2 : d1;
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)dout, (double *)dtmp,
                                fft_sizes_rs[0], fft_sizes_rs[1],
                                fft_sizes_rs[0], fft_sizes_rs[1], 2,
                                FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)dout, (double *)dtmp, fft_sizes_rs[0],
        fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
        fft_sizes_rs[1], fft_sizes_rs[2], 2, FFT_STREAM);
  if (is_complex) {
    offloadMemcpyAsyncDtoD(grid_rs, dtmp,
                           (size_t)rs_vol * sizeof(double complex),
                           (offloadStream_t)fft_stream);
  } else {
    fft_gpu_launch_complex_to_real((const double *)dtmp, (double *)dout, rs_vol,
                                   FFT_STREAM);
    offloadMemcpyAsyncDtoD(grid_rs, dout, (size_t)rs_vol * sizeof(double),
                           (offloadStream_t)fft_stream);
  }
  fft_stop_timer(fft_timer_handle);
}

void fft_3d_gpu_fw_blocked_device(const double complex *grid_rs,
                           bool is_complex, double complex *grid_gs,
                           int *index_to_cart, const int npts_gs_local,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm,
                           const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input) {
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    void *fft_stream = stream;
    const int rs_vol = (int)product3(fft_sizes_rs);
    int gs_vol = (int)product3(fft_sizes_gs);
    if (npts_gs_local > gs_vol)
      gs_vol = npts_gs_local;
    fft_gpu_ensure_buffer_size(imax(rs_vol, gs_vol));
    double complex *d1 = fft_gpu_get_buffer_1();
    double complex *d2 = fft_gpu_get_buffer_2();

    double complex *dout = d1;
    if (fft_sizes_rs[2] > 0) {
      dout = ray_fw_c2c_2d_device_d2d(grid_rs, is_complex, fft_sizes_rs,
                                      npts_global, fft_sizes_rs[2], sub_comm[1],
                                      fft_stream);
    }
    double complex *dpk = (dout == d1) ? d2 : d1;
    collect_z_and_distribute_y_blocked_transpose_pack_device(
        dout, dpk, redistribution, proc2local_y_gs, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);

    double complex *dc = (dpk == d1) ? d2 : d1;
    collect_z_and_distribute_y_blocked_comm_device(dpk, dc, redistribution,
                                                   sub_comm[0]);

    double complex *dfft = (dc == d1) ? d2 : d1;
    fft_gpu_1d_local_device(true, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                            fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                            dc, dfft, stream);

    if (index_to_cart != NULL) {
      double complex *dg = (dfft == d1) ? d2 : d1;
      reorder_gather_index(dfft, dg, index_to_cart, npts_gs_local,
                           scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( dg), ( (size_t)npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_scale((double *)dfft, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( dfft), (
              (size_t)number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_uses_cufftmp()) {
#if defined(__CUFFTMP)
      {
        void *fft_stream = stream;
        const int rs_vol = (int)product3(fft_sizes_rs);
        int gs_vol = (int)product3(fft_sizes_gs);
        if (npts_gs_local > gs_vol)
          gs_vol = npts_gs_local;
        fft_gpu_ensure_buffer_size(imax(rs_vol, gs_vol));
        double complex *d1 = fft_gpu_get_buffer_1();
        double complex *d2 = fft_gpu_get_buffer_2();
        double complex *din, *dt, *dout, *dfin;
        if (is_complex) {
          if (reuse_input)
      (d1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_rs), (( (size_t)rs_vol * sizeof(double complex))), ((offloadStream_t)stream));
          din = d1;
          dt = d2;
        } else {
          if (reuse_input)
      (d1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_rs), (( (size_t)rs_vol * sizeof(double))), ((offloadStream_t)stream));
          fft_gpu_launch_real_to_complex((const double *)d1, (double *)d2,
                                         rs_vol, FFT_STREAM);
          din = d2;
          dt = d1;
        }
        fft_gpu_launch_transpose_xyz2zyx(
            (double *)din, (double *)dt, fft_sizes_rs[0], fft_sizes_rs[1],
            fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
            fft_sizes_rs[1], fft_sizes_rs[0], 2, FFT_STREAM);
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        dout = (dt == d1) ? d2 : d1;
        fft_cufftmp_mpi_3d_distributed_device(
            true, (const int[3]){npts_global[2], npts_global[1],
                                 npts_global[0]},
            sub_comm[0], dt, dout, stream);
        dfin = (dout == d1) ? d2 : d1;
        if (index_to_cart != NULL) {
          reorder_gather_index(dout, dfin, index_to_cart, npts_gs_local,
                               scaling_factor, false, fft_stream);
          offloadMemcpyAsyncDtoD((grid_gs), ( dfin), (
                  (size_t)npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
        } else {
          fft_gpu_launch_transpose_2d_scale(
              (const double *)dout, (double *)dfin, fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], 2, scaling_factor, FFT_STREAM);
          offloadMemcpyAsyncDtoD((grid_gs), ( dfin), (
                  (size_t)number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
        }
        goto fft_done;
      }
#endif
      // Perform the distributed 3D FFT in one shot
      // First, we need to change to the correct layout (x,y,z_d) -> (z_d,y,x)
      if (is_complex) {
        gpu_transpose_xyz2zyx_complex_host(grid_rs, grid_buffer_2, fft_sizes_rs[0],
                          fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[1],
                          fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[0]);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_real_to_complex_host((const double *)grid_rs, grid_buffer_1, product3(fft_sizes_rs));
        gpu_transpose_xyz2zyx_complex_host(grid_buffer_1, grid_buffer_2, fft_sizes_rs[0],
                          fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[1],
                          fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[0]);
        offloadStreamSynchronize((offloadStream_t)stream);
      }
      // 3D FFT (z_D,y,x) -> (y_D,z,x)
      fft_cufftmp_mpi_3d_distributed(
          true, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
      // Transpose the data (y_D,z,x) -> (x,y_D,z)
      if (index_to_cart != NULL) {
        gpu_reorder_gather_host(grid_buffer_1, index_to_cart, grid_gs, npts_gs_local, scaling_factor);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_transpose_local_complex_host(grid_buffer_1, grid_gs, fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2],
                                fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2]);
        gpu_scale_host(grid_gs, number_of_points_to_scale, scaling_factor);
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    } else {
      if (is_complex) {
        memcpy(grid_buffer_2, grid_rs,
               product3(fft_sizes_rs) * sizeof(double complex));
      } else {
        gpu_real_to_complex_host((const double *)grid_rs, grid_buffer_2, product3(fft_sizes_rs));
        offloadStreamSynchronize((offloadStream_t)stream);
      }

      fft_gpu_2d_local(true, (const int[2]){npts_global[0], npts_global[1]},
                   fft_sizes_rs[2], true, false, grid_buffer_2, grid_buffer_1);

      // Perform second transpose
      collect_z_and_distribute_y_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_y_gs);
      collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);

      // Perform the third FFT
      if (index_to_cart != NULL) {
        fft_gpu_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_buffer_2);

        gpu_reorder_gather_host(grid_buffer_2, index_to_cart, grid_gs, npts_gs_local, scaling_factor);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        fft_gpu_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_gs);
        gpu_scale_host(grid_gs, number_of_points_to_scale, scaling_factor);
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    }
  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_uses_cufftmp()) {
#if defined(__CUFFTMP)
        {
          void *fft_stream = stream;
          const int rs_vol = (int)product3(fft_sizes_rs);
          int gs_vol = (int)product3(fft_sizes_gs);
          if (npts_gs_local > gs_vol)
            gs_vol = npts_gs_local;
          int l0, l0s, l1, l1s;
          const int req = fft_cufftmp_mpi_3d_distributed_sizes(
              (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
              sub_comm[1], &l0, &l0s, &l1, &l1s);
          fft_gpu_ensure_buffer_size(imax(imax(rs_vol, gs_vol), req));
          double complex *d1 = fft_gpu_get_buffer_1();
          double complex *d2 = fft_gpu_get_buffer_2();
          double complex *din, *dout, *dfin;
          if (is_complex) {
            if (reuse_input)
      (d1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_rs), (( (size_t)rs_vol * sizeof(double complex))), ((offloadStream_t)stream));
            if (fft_sizes_rs[2] == 1)
              fft_gpu_launch_transpose_2d(
                  (const double *)d1, (double *)d2, fft_sizes_rs[1],
                  fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[0], 2,
                  FFT_STREAM);
            else
              fft_gpu_launch_transpose_2d_block(
                  (const double *)d1, (double *)d2, fft_sizes_rs[1],
                  fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
                  fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2,
                  FFT_STREAM);
            din = d2;
          } else {
            if (reuse_input)
      (d1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_rs), (( (size_t)rs_vol * sizeof(double))), ((offloadStream_t)stream));
            fft_gpu_launch_real_to_complex((const double *)d1, (double *)d2,
                                           rs_vol, FFT_STREAM);
            if (fft_sizes_rs[2] == 1)
              fft_gpu_launch_transpose_2d(
                  (const double *)d2, (double *)d1, fft_sizes_rs[1],
                  fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[0], 2,
                  FFT_STREAM);
            else
              fft_gpu_launch_transpose_2d_block(
                  (const double *)d2, (double *)d1, fft_sizes_rs[1],
                  fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
                  fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2,
                  FFT_STREAM);
            din = d1;
          }
          offloadStreamSynchronize((offloadStream_t)fft_stream);
          dout = (din == d1) ? d2 : d1;
          fft_cufftmp_mpi_3d_distributed_device(
              true,
              (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
              sub_comm[1], din, dout, stream);
          dfin = (dout == d1) ? d2 : d1;
          if (index_to_cart != NULL) {
            reorder_gather_index(dout, dfin, index_to_cart, npts_gs_local,
                                 scaling_factor, false, fft_stream);
            offloadMemcpyAsyncDtoD((grid_gs), ( dfin), (
                    (size_t)npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
          } else {
            fft_gpu_launch_scale((double *)dout, scaling_factor,
                                 number_of_points_to_scale, FFT_STREAM);
            offloadMemcpyAsyncDtoD((grid_gs), ( dout), (
                    (size_t)number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
          }
          goto fft_done;
        }
#endif
        if (is_complex) {
          gpu_transpose_local_complex_block_host(grid_rs, grid_buffer_2, fft_sizes_rs[1],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2]);
          offloadStreamSynchronize((offloadStream_t)stream);
        } else {
          gpu_real_to_complex_host((const double *)grid_rs, grid_buffer_1, product3(fft_sizes_rs));
          gpu_transpose_local_complex_block_host(
              grid_buffer_1, grid_buffer_2, fft_sizes_rs[1], fft_sizes_rs[0],
              fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
              fft_sizes_rs[0], fft_sizes_rs[2]);
          offloadStreamSynchronize((offloadStream_t)stream);
        }

        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x,y_d,z_d) -> (y_d,x,z_d)
        // 2D FFT (y_d,x,z_d) -> (x_d,y,z_d)
        fft_cufftmp_mpi_3d_distributed(
            true,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_2, grid_buffer_1);
      } else {
        if (is_complex) {
          memcpy(grid_buffer_1, grid_rs,
                 product3(fft_sizes_rs) * sizeof(double complex));
        } else {
          gpu_real_to_complex_host((const double *)grid_rs, grid_buffer_1, product3(fft_sizes_rs));
          offloadStreamSynchronize((offloadStream_t)stream);
        }

        fft_gpu_1d_local(true, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     true, false, fft_sizes_rs[1] * fft_sizes_rs[2],
                     npts_global[0], grid_buffer_1, grid_buffer_2);

        // Pack buffers
        collect_y_and_distribute_x_blocked_pack(
            grid_buffer_2, grid_buffer_1, redistribution, proc2local_x_gs);

        // Communicate buffers
        collect_y_and_distribute_x_blocked_comm(grid_buffer_1, grid_buffer_2,
                                                redistribution, sub_comm[1]);

        // Perform the second FFT
        fft_gpu_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_ms[0], true, false, grid_buffer_2,
                     grid_buffer_1);
      }
    }

    // Perform the third FFT
    if (index_to_cart != NULL) {
      gpu_reorder_gather_host(grid_buffer_1, index_to_cart, grid_gs, npts_gs_local, scaling_factor);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      gpu_copy_scale_host(grid_buffer_1, grid_gs, number_of_points_to_scale, scaling_factor);
      offloadStreamSynchronize((offloadStream_t)stream);
    }
  } else {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;

    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    if (index_to_cart != NULL) {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  }

fft_done:
  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      if (is_complex) {
        if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
                product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
      } else {
        const int npts_real = product3(fft_sizes_rs);
        if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
        fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                       (double *)grid_buffer_dev_1, npts_real,
                                       FFT_STREAM);
      }

      fft_gpu_1d_local_device(true, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Pack buffers
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffers
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);

      // Perform the second FFT
      fft_gpu_1d_local_device(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Pack buffers
      collect_z_and_distribute_y_blocked_pack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
    }

    // Communicate buffers
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    fft_gpu_2d_local_device(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        true, false, grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Perform second transpose
    collect_z_and_distribute_y_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      if (is_complex) {
        if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
                product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
      } else {
        const int npts_real = product3(fft_sizes_rs);
        if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
        fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                       (double *)grid_buffer_dev_1, npts_real,
                                       FFT_STREAM);
      }

      fft_gpu_1d_local_device(true, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                              fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Pack buffers
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffers
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);

      // Perform the second FFT
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_ms[0],
          true, false, grid_buffer_dev_2, grid_buffer_dev_1, stream);
    }

    // Perform the third FFT
    if (index_to_cart != NULL) {
      reorder_gather_index(grid_buffer_dev_1, grid_buffer_dev_2, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_scale((double *)grid_buffer_dev_1, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  } else {
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    if (index_to_cart != NULL) {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                           npts_gs_local, scaling_factor, false, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_3d_local_device(true, npts_global, 1, false, false,
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Host-facing forward 3D-FFT wrapper (blocked). Stages the real-space
 *        grid onto the device, runs the device entry point, and stages the
 *        g-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_blocked(const double complex *grid_rs,
                           bool is_complex, double complex *grid_gs,
                           int *index_to_cart, const int npts_gs_local,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm,
                           const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_count = imax(npts_gs_local,
                            proc2local_gs[my_process][0][1] *
                                proc2local_gs[my_process][1][1] *
                                proc2local_gs[my_process][2][1]);
  fft_gpu_ensure_io_buffer_size(imax(rs_count, gs_count));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t rs_bytes =
      is_complex ? (size_t)rs_count * sizeof(double complex)
                 : (size_t)rs_count * sizeof(double);
  offloadMemcpyAsyncHtoD(dev_rs, grid_rs, rs_bytes, (offloadStream_t)stream);
  fft_3d_gpu_fw_blocked_device(
      dev_rs, is_complex, dev_gs, index_to_cart, npts_gs_local, npts_global,
      proc2local_rs, proc2local_ms, proc2local_gs, proc2local_x_gs,
      proc2local_y_gs, redistribution, comm, sub_comm, stream, reuse_input);
  offloadMemcpyAsyncDtoH(grid_gs, dev_gs,
                         (size_t)gs_count * sizeof(double complex),
                         (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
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
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    const int rs_vol = product3(fft_sizes_rs);
    const int gs_vol = product3(fft_sizes_gs);
    fft_gpu_ensure_buffer_size(imax(rs_vol, gs_vol));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    if (fft_sizes_rs[2] > 0) {
      offloadMemcpyAsyncDtoD((gb_dev_1), (grid_rs),
                             ((size_t)rs_vol * sizeof(double)),
                             (offloadStream_t)stream);
      ray_fw_r2c_2d_device_resident(
          gb_dev_1, gb_dev_2, fft_sizes_rs, npts_global, npts_global_gspace,
          fft_sizes_rs[2], sub_comm[1]);
      collect_z_and_distribute_y_blocked_transpose_pack_device(
          gb_dev_1, gb_dev_2, redistribution, proc2local_y_gs, stream);
    }
    offloadStreamSynchronize((offloadStream_t)stream);
    collect_z_and_distribute_y_blocked_comm_device(
        gb_dev_2, gb_dev_1, redistribution, sub_comm[0]);
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1],
                              npts_global[2], gb_dev_1, gb_dev_2, stream);
      offloadMemsetAsync(
          gb_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          (offloadStream_t)stream);
      reorder_scatter_pairs(gb_dev_2, gb_dev_1, index_to_cart_pos,
                            number_of_positive_points, scaling_factor, false,
                            stream);
      reorder_scatter_pairs(gb_dev_2, gb_dev_1, index_to_cart_neg,
                            number_of_negative_points, scaling_factor, true,
                            stream);
      offloadMemcpyAsyncDtoD(
          (grid_gs), (gb_dev_1),
          ((number_of_positive_points + number_of_negative_points) *
           sizeof(double complex)),
          (offloadStream_t)stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1],
                              npts_global[2], gb_dev_1, gb_dev_2, stream);
      fft_gpu_launch_scale((double *)gb_dev_2, scaling_factor,
                           number_of_points_to_scale, (offloadStream_t)stream);
      offloadMemcpyAsyncDtoD(
          (grid_gs), (gb_dev_2),
          ((size_t)number_of_points_to_scale * sizeof(double complex)),
          (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);
    if (fft_lib_uses_cufftmp()) {
#if defined(__CUFFTMP)
      {
        void *fft_stream = stream;
        const int rs_vol = (int)product3(fft_sizes_rs);
        const int gs_vol = (int)product3(fft_sizes_gs);
        int l0, l0s, l1, l1s;
        const int req_r2c = fft_cufftmp_mpi_3d_distributed_sizes_r2c(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], &l0, &l0s, &l1, &l1s);
        fft_gpu_ensure_buffer_size(
            imax(imax(gs_vol, req_r2c), (rs_vol + 1) / 2));
        double complex *d1 = fft_gpu_get_buffer_1();
        double complex *d2 = fft_gpu_get_buffer_2();
        offloadMemcpyAsyncDtoD((d1), ( grid_rs), ( (size_t)rs_vol * sizeof(double)), (offloadStream_t)stream);
        fft_cufftmp_mpi_3d_r2c_distributed_device(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], (const double *)d1, d2, stream);
        if (index_to_cart_pos != NULL && index_to_cart_neg != NULL) {
          const int npts_halfspace =
              number_of_positive_points + number_of_negative_points;
          if (number_of_positive_points > 0)
            reorder_scatter_pairs(d2, d1, (const int(*)[2])index_to_cart_pos,
                                  number_of_positive_points, scaling_factor,
                                  false, fft_stream);
          if (number_of_negative_points > 0)
            reorder_scatter_pairs(d2, d1, (const int(*)[2])index_to_cart_neg,
                                  number_of_negative_points, scaling_factor,
                                  true, fft_stream);
          offloadMemcpyAsyncDtoD((grid_gs), ( d1), (
                  (size_t)npts_halfspace * sizeof(double complex)), (offloadStream_t)stream);
        } else {
          fft_gpu_launch_transpose_2d(
              (const double *)d2, (double *)d1, fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], 2, FFT_STREAM);
          offloadMemcpyAsyncDtoD((grid_gs), ( d1), ( (size_t)gs_vol * sizeof(double complex)), (offloadStream_t)stream);
        }
        goto fw_r2c_done;
      }
#endif

      // We need to reorder the data because the data is padded for the
      // distributed case (x,y,z_d) -> (z_d,y,x)
      gpu_transpose_xyz2zyx_double_host(grid_rs, (double *)grid_buffer_2, npts_global[0],
                               npts_global[1], fft_sizes_rs[2], fft_sizes_rs[1],
                               fft_sizes_rs[2], fft_sizes_rs[1],
                               2 * npts_global_gspace[0]);
      offloadStreamSynchronize((offloadStream_t)stream);
      // Perform the distributed 3D FFT in one shot (z_d,y,x)->(y_D,z,x)
      // Returns transposed layout (z_d,y,x) -> (y_d,z,x)
      fft_cufftmp_mpi_3d_r2c_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], (double *)grid_buffer_2, grid_buffer_1);

      // Exchange the first two dimensions to arrive at the correct layout
      // Transpose the data (y_D,z,x) -> (x,y_D,z)
      if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
        gpu_scatter_index_pairs_host(grid_buffer_1, index_to_cart_pos, grid_gs, number_of_positive_points, scaling_factor, false);
        gpu_scatter_index_pairs_host(grid_buffer_1, index_to_cart_neg, grid_gs, number_of_negative_points, scaling_factor, true);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_transpose_local_complex_host(grid_buffer_1, grid_gs, fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2],
                                fft_sizes_gs[0],
                                fft_sizes_gs[1] * fft_sizes_gs[2]);
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    } else {
      memcpy((double *)grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      // Perform the first FFT
      fft_gpu_1d_r2c_local(npts_global[0], npts_global[1] * fft_sizes_rs[2], true,
                       false, npts_global[1] * fft_sizes_rs[2],
                       npts_global[0] / 2 + 1, (double *)grid_buffer_1,
                       grid_buffer_2);
      fft_gpu_1d_local(true, npts_global[1],
                   npts_global_gspace[0] * fft_sizes_rs[2], true, false,
                   npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
                   grid_buffer_2, grid_buffer_1);

      // Perform second transpose
      collect_z_and_distribute_y_blocked_pack(grid_buffer_1, grid_buffer_2,
                                              redistribution, proc2local_y_gs);
      collect_z_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);

      // Perform the third FFT
      if (index_to_cart_neg != NULL) {
        fft_gpu_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_buffer_2);

        gpu_scatter_index_pairs_host(grid_buffer_2, index_to_cart_pos, grid_gs, number_of_positive_points, scaling_factor, false);
        gpu_scatter_index_pairs_host(grid_buffer_2, index_to_cart_neg, grid_gs, number_of_negative_points, scaling_factor, true);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        fft_gpu_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     true, false, fft_sizes_gs[0] * fft_sizes_gs[1],
                     npts_global[2], grid_buffer_1, grid_gs);
        gpu_scale_host(grid_gs, number_of_points_to_scale, scaling_factor);
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    }
  } else if (proc_grid[1] > 1) {
    double complex *grid_result = NULL;
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      if (fft_lib_uses_cufftmp()) {
        // (x,y_d,z_d) -> (x_d,y,z_d) on device
        ray_fw_r2c_2d_device(grid_rs, fft_sizes_rs, npts_global,
                             npts_global_gspace, fft_sizes_rs[2], sub_comm[1],
                             grid_buffer_1);
        fft_gpu_1d_local(true, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     false, false, npts_global[2], npts_global[2],
                     grid_buffer_1, grid_buffer_2);
        grid_result = grid_buffer_2;
      } else {
        cp_assert(grid_rs != NULL);
        memcpy((double *)grid_buffer_1, grid_rs,
               product3(fft_sizes_rs) * sizeof(double));

        fft_gpu_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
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
        fft_gpu_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], true, false, grid_buffer_2,
                     grid_buffer_1);
        grid_result = grid_buffer_1;
      }
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      gpu_scatter_index_pairs_host(grid_result, index_to_cart_pos, grid_gs, number_of_positive_points, scaling_factor, false);
      gpu_scatter_index_pairs_host(grid_result, index_to_cart_neg, grid_gs, number_of_negative_points, scaling_factor, true);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      gpu_copy_scale_host(grid_result, grid_gs, number_of_points_to_scale, scaling_factor);
      offloadStreamSynchronize((offloadStream_t)stream);
    }
  } else {
    double complex *grid_result = NULL;
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      memcpy((double *)grid_buffer_1, grid_rs,
             product3(fft_sizes_rs) * sizeof(double));

      fft_gpu_1d_r2c_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                       true, true, fft_sizes_rs[1] * fft_sizes_rs[2],
                       fft_sizes_rs[1] * fft_sizes_rs[2],
                       (double *)grid_buffer_1, grid_buffer_2);

      // Perform the second FFT
      fft_gpu_2d_local(true, (const int[2]){npts_global[1], npts_global[2]},
                   fft_sizes_gs[0], false, false, grid_buffer_2,
                   grid_buffer_1);
      grid_result = grid_buffer_1;
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      gpu_scatter_index_pairs_host(grid_result, index_to_cart_pos, grid_gs, number_of_positive_points, scaling_factor, false);
      gpu_scatter_index_pairs_host(grid_result, index_to_cart_neg, grid_gs, number_of_negative_points, scaling_factor, true);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      gpu_copy_scale_host(grid_result, grid_gs, number_of_points_to_scale, scaling_factor);
      offloadStreamSynchronize((offloadStream_t)stream);
    }
  }

fw_r2c_done:
  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT
      offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_rs), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

      fft_gpu_1d_r2c_local_device(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Pack buffer
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffer
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);

      // Perform the second FFT
      fft_gpu_1d_local_device(true, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                              fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Pack the buffer
      collect_z_and_distribute_y_blocked_pack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);
    }

    // Exchange data
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      offloadMemsetAsync(
          grid_buffer_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_buffer_dev_1,
                            index_to_cart_pos, number_of_positive_points,
                            scaling_factor, false, fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_buffer_dev_1,
                            index_to_cart_neg, number_of_negative_points,
                            scaling_factor, true, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              (number_of_positive_points + number_of_negative_points) *
                  sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {
    cp_assert(fft_sizes_rs[1] == npts_global[1]);

    offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // Perform the first FFT
    fft_gpu_1d_r2c_local_device(
        npts_global[0], npts_global[1] * fft_sizes_rs[2], true, false,
        npts_global[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_1, grid_buffer_dev_2, stream);
    fft_gpu_1d_local_device(
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_rs[2], true,
        false, npts_global_gspace[0] * fft_sizes_rs[2], npts_global[1],
        grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Perform second transpose
    collect_z_and_distribute_y_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    // Perform the third FFT
    if (index_to_cart_neg != NULL) {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);

      offloadMemsetAsync(
          grid_buffer_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_buffer_dev_1,
                            index_to_cart_pos, number_of_positive_points,
                            scaling_factor, false, fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_2, grid_buffer_dev_1,
                            index_to_cart_neg, number_of_negative_points,
                            scaling_factor, true, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              (number_of_positive_points + number_of_negative_points) *
                  sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_1d_local_device(true, npts_global[2],
                              fft_sizes_gs[0] * fft_sizes_gs[1], true, false,
                              fft_sizes_gs[0] * fft_sizes_gs[1], npts_global[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      fft_gpu_launch_scale((double *)grid_buffer_dev_2, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }

  } else if (proc_grid[1] > 1) {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      cp_assert(grid_rs != NULL);
      offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_rs), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

      fft_gpu_1d_r2c_local_device(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
          fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
          (double *)grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Pack buffer
      collect_y_and_distribute_x_blocked_pack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Communicate buffer
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_y_and_distribute_x_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);

      // Perform the second FFT
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_gs[0],
          true, false, grid_buffer_dev_2, grid_buffer_dev_1, stream);
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      offloadMemsetAsync(grid_buffer_dev_2, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_buffer_dev_2,
                            index_to_cart_pos, number_of_positive_points,
                            scaling_factor, false, fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_buffer_dev_2,
                            index_to_cart_neg, number_of_negative_points,
                            scaling_factor, true, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_scale((double *)grid_buffer_dev_1, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  } else {
    if (fft_sizes_rs[2] > 0) {
      // Perform the first FFT

      offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_rs), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

      fft_gpu_1d_r2c_local_device(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, true,
          fft_sizes_rs[1] * fft_sizes_rs[2], fft_sizes_rs[1] * fft_sizes_rs[2],
          (double *)grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Perform the second FFT
      fft_gpu_2d_local_device(
          true, (const int[2]){npts_global[1], npts_global[2]}, fft_sizes_gs[0],
          false, false, grid_buffer_dev_2, grid_buffer_dev_1, stream);
    }

    // Perform the third FFT
    if (index_to_cart_neg != NULL && index_to_cart_pos != NULL) {
      offloadMemsetAsync(grid_buffer_dev_2, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_buffer_dev_2,
                            index_to_cart_pos, number_of_positive_points,
                            scaling_factor, false, fft_stream);
      reorder_scatter_pairs(grid_buffer_dev_1, grid_buffer_dev_2,
                            index_to_cart_neg, number_of_negative_points,
                            scaling_factor, true, fft_stream);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_scale((double *)grid_buffer_dev_1, scaling_factor,
                           number_of_points_to_scale, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
              number_of_points_to_scale * sizeof(double complex)), (offloadStream_t)stream);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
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
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_count = proc2local_gs[my_process][0][1] *
                       proc2local_gs[my_process][1][1] *
                       proc2local_gs[my_process][2][1];
  const int out_count =
      (index_to_cart_pos != NULL && index_to_cart_neg != NULL)
          ? number_of_positive_points + number_of_negative_points
          : gs_count;
  fft_gpu_ensure_io_buffer_size(imax(rs_count, imax(gs_count, out_count)));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  offloadMemcpyAsyncHtoD(dev_rs, grid_rs, (size_t)rs_count * sizeof(double),
                         (offloadStream_t)stream);
  fft_3d_gpu_fw_r2c_blocked_device(
      (const double *)dev_rs, dev_gs, index_to_cart_pos, index_to_cart_neg,
      number_of_positive_points, number_of_negative_points, npts_global,
      npts_global_gspace, proc2local_rs, proc2local_ms, proc2local_gs,
      proc2local_x_gs, proc2local_y_gs, redistribution, comm, sub_comm, stream);
  offloadMemcpyAsyncDtoH(grid_gs, dev_gs,
                         (size_t)out_count * sizeof(double complex),
                         (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
}

void fft_3d_gpu_bw_blocked_device(const double complex *grid_gs,
                           int *index_to_cart, int number_of_local_gpts,
                           double complex *grid_rs, bool is_complex,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm,
                           const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input) {
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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
    void *fft_stream = stream;
    const int rs_vol = (int)product3(fft_sizes_rs);
    int gs_vol = (int)product3(fft_sizes_gs);
    if (number_of_local_gpts > gs_vol)
      gs_vol = number_of_local_gpts;
    fft_gpu_ensure_buffer_size(imax(rs_vol, gs_vol));
    double complex *d1 = fft_gpu_get_buffer_1();
    double complex *d2 = fft_gpu_get_buffer_2();

    if (index_to_cart != NULL) {
      if (reuse_input)
      (d2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d2)), (grid_gs), ((
              (size_t)number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(d1, 0, (size_t)gs_vol * sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_index(d2, d1, index_to_cart, number_of_local_gpts, 1.0,
                            false, fft_stream);
    } else {
      if (reuse_input)
      (d1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_gs), (( (size_t)gs_vol * sizeof(double complex))), ((offloadStream_t)stream));
    }

    fft_gpu_1d_local_device(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            d1, d2, stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(d2, d1, redistribution,
                                                   sub_comm[0]);
    if (fft_sizes_rs[2] > 0) {
      collect_y_and_distribute_z_blocked_transpose_unpack_device(
          d1, d2, redistribution, proc2local_y_gs, fft_stream);
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      ray_bw_c2c_2d_device_d2d(d2, is_complex, fft_sizes_rs, npts_global,
                               fft_sizes_rs[2], sub_comm[1], grid_rs,
                               fft_stream);
    }
  } else if (proc_grid[0] > 1) {
    if (fft_lib_uses_cufftmp()) {
#if defined(__CUFFTMP)
      {
        void *fft_stream = stream;
        const int rs_vol = (int)product3(fft_sizes_rs);
        int gs_vol = (int)product3(fft_sizes_gs);
        if (number_of_local_gpts > gs_vol)
          gs_vol = number_of_local_gpts;
        fft_gpu_ensure_buffer_size(imax(rs_vol, gs_vol));
        double complex *d1 = fft_gpu_get_buffer_1();
        double complex *d2 = fft_gpu_get_buffer_2();
        double complex *din, *dout, *dtmp;
        if (index_to_cart != NULL) {
          if (reuse_input)
      (d2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d2)), (grid_gs), ((
                  (size_t)number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
          offloadMemsetAsync(d1, 0, (size_t)gs_vol * sizeof(double complex),
                             FFT_STREAM);
          reorder_scatter_index(d2, d1, index_to_cart, number_of_local_gpts, 1.0,
                                false, fft_stream);
          din = d1;
        } else {
          if (reuse_input)
      (d1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_gs), (( (size_t)gs_vol * sizeof(double complex))), ((offloadStream_t)stream));
          fft_gpu_launch_transpose_2d(
              (const double *)d1, (double *)d2,
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0], 2, FFT_STREAM);
          din = d2;
        }
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        dout = (din == d1) ? d2 : d1;
        fft_cufftmp_mpi_3d_distributed_device(
            false, (const int[3]){npts_global[2], npts_global[1],
                                  npts_global[0]},
            sub_comm[0], din, dout, stream);
        dtmp = (dout == d1) ? d2 : d1;
        fft_gpu_launch_transpose_xyz2zyx(
            (const double *)dout, (double *)dtmp, fft_sizes_rs[2],
            fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
            fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2], 2, FFT_STREAM);
        if (is_complex) {
          offloadMemcpyAsyncDtoD((grid_rs), ( dtmp), (
                  (size_t)rs_vol * sizeof(double complex)), (offloadStream_t)stream);
        } else {
          fft_gpu_launch_complex_to_real((const double *)dtmp, (double *)dout,
                                         rs_vol, FFT_STREAM);
          offloadMemcpyAsyncDtoD((grid_rs), ( dout), ( (size_t)rs_vol * sizeof(double)), (offloadStream_t)stream);
        }
        goto bw_done;
      }
#endif
      if (index_to_cart != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
        gpu_scatter_index_host(grid_gs, index_to_cart, grid_buffer_2, number_of_local_gpts);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_transpose_local_complex_host(
            grid_gs, grid_buffer_2, fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0], fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0]);
        offloadStreamSynchronize((offloadStream_t)stream);
      }

      // 3D FFT (y_d,z,x) -> (z_d,y,x)
      fft_cufftmp_mpi_3d_distributed(
          false, (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, grid_buffer_1);
      // Transpose back (z_d,y,x) -> (x,y,z_d)

      if (is_complex) {
        gpu_transpose_xyz2zyx_complex_host(grid_buffer_1, grid_rs, fft_sizes_rs[2],
                          fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
                          fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2]);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_transpose_xyz2zyx_complex_host(grid_buffer_1, grid_buffer_2, fft_sizes_rs[2],
                          fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1],
                          fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2]);
        gpu_complex_to_real_host(grid_buffer_2, (double *)grid_rs, product3(fft_sizes_rs));
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    } else {
      if (index_to_cart != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
        gpu_scatter_index_host(grid_gs, index_to_cart, grid_buffer_1, number_of_local_gpts);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        memcpy(grid_buffer_1, grid_gs,
               product3(fft_sizes_gs) * sizeof(double complex));
      }

      // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
      fft_gpu_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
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

      fft_gpu_2d_local(false, (const int[2]){npts_global[0], npts_global[1]},
                   fft_sizes_ms[2], false, true, grid_buffer_2,
                   is_complex ? grid_rs : grid_buffer_1);

      if (!is_complex) {
        gpu_complex_to_real_host(grid_buffer_1, (double *)grid_rs, product3(fft_sizes_rs));
        offloadStreamSynchronize((offloadStream_t)stream);
      }
    }
  } else if (proc_grid[1] > 1) {
#if defined(__CUFFTMP)
    {
      if (fft_sizes_rs[2] > 0) {
        void *fft_stream = stream;
        const int rs_vol = (int)product3(fft_sizes_rs);
        int gs_vol = (int)product3(fft_sizes_gs);
        if (number_of_local_gpts > gs_vol)
          gs_vol = number_of_local_gpts;
        int l0, l0s, l1, l1s;
        const int req = fft_cufftmp_mpi_3d_distributed_sizes(
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], &l0, &l0s, &l1, &l1s);
        fft_gpu_ensure_buffer_size(imax(imax(rs_vol, gs_vol), req));
        double complex *d1 = fft_gpu_get_buffer_1();
        double complex *d2 = fft_gpu_get_buffer_2();
        double complex *din, *dout, *dtmp;
        if (index_to_cart != NULL) {
          if (number_of_local_gpts > 0)
            if (reuse_input)
      (d2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d2)), (grid_gs), ((
                    (size_t)number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
          offloadMemsetAsync(d1, 0, (size_t)gs_vol * sizeof(double complex),
                             FFT_STREAM);
          if (number_of_local_gpts > 0)
            reorder_scatter_index(d2, d1, index_to_cart, number_of_local_gpts,
                                  1.0, false, fft_stream);
          din = d1;
        } else {
          if (reuse_input)
      (d1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((d1)), (grid_gs), (( (size_t)gs_vol * sizeof(double complex))), ((offloadStream_t)stream));
          din = d1;
        }
        offloadStreamSynchronize((offloadStream_t)fft_stream);
        dout = (din == d1) ? d2 : d1;
        fft_cufftmp_mpi_3d_distributed_device(
            false,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], din, dout, stream);
        dtmp = (dout == d1) ? d2 : d1;
        if (is_complex) {
          if (fft_sizes_rs[2] == 1)
            fft_gpu_launch_transpose_2d(
                (const double *)dout, (double *)dtmp, fft_sizes_rs[0],
                fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1], 2,
                FFT_STREAM);
          else
            fft_gpu_launch_transpose_2d_block(
                (const double *)dout, (double *)dtmp, fft_sizes_rs[0],
                fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0],
                fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2], 2,
                FFT_STREAM);
          offloadMemcpyAsyncDtoD((grid_rs), ( dtmp), ( (size_t)rs_vol * sizeof(double complex)), (offloadStream_t)stream);
        } else {
          if (fft_sizes_rs[2] == 1)
            fft_gpu_launch_transpose_2d(
                (const double *)dout, (double *)dtmp, fft_sizes_rs[0],
                fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1], 2,
                FFT_STREAM);
          else
            fft_gpu_launch_transpose_2d_block(
                (const double *)dout, (double *)dtmp, fft_sizes_rs[0],
                fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0],
                fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2], 2,
                FFT_STREAM);
          fft_gpu_launch_complex_to_real((const double *)dtmp, (double *)dout,
                                         rs_vol, FFT_STREAM);
          offloadMemcpyAsyncDtoD((grid_rs), ( dout), ( (size_t)rs_vol * sizeof(double)), (offloadStream_t)stream);
        }
      }
      goto bw_done;
    }
#endif
    if (index_to_cart != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
      gpu_scatter_index_host(grid_gs, index_to_cart, grid_buffer_1, number_of_local_gpts);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_uses_cufftmp()) {
        // Perform the first two FFTs in x- and y-direction
        // transpose the last two indices (is cheaper)
        // (x_d,y,z_d) -> (y_d,x,z_d)
        fft_cufftmp_mpi_3d_distributed(
            false,
            (const int[3]){npts_global[1], npts_global[0], npts_global[2]},
            sub_comm[1], grid_buffer_1, grid_buffer_2);
        if (is_complex) {
          gpu_transpose_local_complex_block_host(grid_buffer_2, grid_rs, fft_sizes_rs[0],
                                        fft_sizes_rs[1], fft_sizes_rs[2],
                                        fft_sizes_rs[0], fft_sizes_rs[2],
                                        fft_sizes_rs[1], fft_sizes_rs[2]);
          offloadStreamSynchronize((offloadStream_t)stream);
        } else {
          gpu_transpose_local_complex_block_host(
              grid_buffer_2, grid_buffer_1, fft_sizes_rs[0], fft_sizes_rs[1],
              fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
              fft_sizes_rs[1], fft_sizes_rs[2]);

          gpu_complex_to_real_host(grid_buffer_1, (double *)grid_rs, product3(fft_sizes_rs));
          offloadStreamSynchronize((offloadStream_t)stream);
        }
      } else {
        // Perform the first FFT in z-direction
        fft_gpu_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], false, true, grid_buffer_1,
                     grid_buffer_2);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                                redistribution, sub_comm[1]);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)

        fft_gpu_1d_local(false, npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                     false, true, npts_global[0],
                     fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                     is_complex ? grid_rs : grid_buffer_1);

        if (!is_complex) {
          gpu_complex_to_real_host(grid_buffer_1, (double *)grid_rs, product3(fft_sizes_rs));
          offloadStreamSynchronize((offloadStream_t)stream);
        }
      }
    }
  } else {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;

    if (index_to_cart != NULL) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
              number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(
          grid_buffer_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          FFT_STREAM);
      reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                            number_of_local_gpts, 1.0, false, fft_stream);
    } else {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
              product3(fft_sizes_gs) * sizeof(double complex))), ((offloadStream_t)stream));
    }

    fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }

    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }
  }

bw_done:
  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
              number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                            number_of_local_gpts, 1.0, false, fft_stream);
    } else {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
              product3(fft_sizes_gs) * sizeof(double complex))), ((offloadStream_t)stream));
    }

    // Perform the first FFT in z-direction
    fft_gpu_1d_local_device(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    if (fft_sizes_rs[2] > 0) {

      collect_y_and_distribute_z_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);

      // Perform the second FFT and one transposition (z_D,x_D,y)->(y,z_D,x_D)
      fft_gpu_1d_local_device(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);

      // Collect data in z-direction and distribute y-direction
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)
      fft_gpu_1d_local_device(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_1, grid_buffer_dev_2, stream);
      if (is_complex) {
        offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
                product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
      }

      if (!is_complex) {
        fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                       (double *)grid_buffer_dev_1,
                                       product3(fft_sizes_rs), FFT_STREAM);
        offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
                product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
      }
    }
  } else if (proc_grid[0] > 1) {

    if (index_to_cart != NULL) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
              number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                            number_of_local_gpts, 1.0, false, fft_stream);
    } else {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
              product3(fft_sizes_gs) * sizeof(double complex))), ((offloadStream_t)stream));
    }

    // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Collect data in y-direction and distribute x-direction
    // (z,x,y_d)->(z_d,x,y)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);
    collect_y_and_distribute_z_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);

    // Perform the second FFT and one transposition (z_d,x,y)->(x,y,z_d)

    fft_gpu_2d_local_device(
        false, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        false, true, grid_buffer_dev_2, grid_buffer_dev_1, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }

    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }

  } else if (proc_grid[1] > 1) {
    if (index_to_cart != NULL) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
              number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                            number_of_local_gpts, 1.0, false, fft_stream);
    } else {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
              product3(fft_sizes_gs) * sizeof(double complex))), ((offloadStream_t)stream));
    }

    if (fft_sizes_rs[2] > 0) {

      // Perform the first FFT in z-direction
      fft_gpu_2d_local_device(
          false, (const int[2]){npts_global[1], npts_global[2]},
          fft_sizes_gs[0], false, true, grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

      // Collect data in z-direction and distribute y-direction
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y_D,z_D,x)->(x,y_D,z_D)

      fft_gpu_1d_local_device(false, npts_global[0],
                              fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                              npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      if (is_complex) {
        offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
                product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
      }

      if (!is_complex) {
        fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                       (double *)grid_buffer_dev_2,
                                       product3(fft_sizes_rs), FFT_STREAM);
        offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
                product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
      }
    }
  } else {
    if (index_to_cart != NULL) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
              number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         (size_t)fft_gpu_get_buffer_size() *
                             sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart,
                            number_of_local_gpts, 1.0, false, fft_stream);
    } else {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
              product3(fft_sizes_gs) * sizeof(double complex))), ((offloadStream_t)stream));
    }

    fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }

    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Host-facing backward 3D-FFT wrapper (blocked). Stages the g-space
 *        grid onto the device, runs the device entry point, and stages the
 *        real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_blocked(const double complex *grid_gs,
                           int *index_to_cart, int number_of_local_gpts,
                           double complex *grid_rs, bool is_complex,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm,
                           const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_full = proc2local_gs[my_process][0][1] *
                      proc2local_gs[my_process][1][1] *
                      proc2local_gs[my_process][2][1];
  const int gs_in = index_to_cart != NULL ? number_of_local_gpts : gs_full;
  fft_gpu_ensure_io_buffer_size(imax(rs_count, gs_in));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  offloadMemcpyAsyncHtoD(dev_gs, grid_gs,
                         (size_t)gs_in * sizeof(double complex),
                         (offloadStream_t)stream);
  fft_3d_gpu_bw_blocked_device(
      dev_gs, index_to_cart, number_of_local_gpts, dev_rs, is_complex,
      npts_global, proc2local_rs, proc2local_ms, proc2local_gs,
      proc2local_x_gs, proc2local_y_gs, redistribution, comm, sub_comm, stream, reuse_input);
  const size_t rs_bytes =
      is_complex ? (size_t)rs_count * sizeof(double complex)
                 : (size_t)rs_count * sizeof(double);
  offloadMemcpyAsyncDtoH(grid_rs, dev_rs, rs_bytes, (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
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
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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

  {
    const int npos = number_of_positive_points;
    fft_gpu_ensure_buffer_size(imax(product3(fft_sizes_gs),
                                    product3(fft_sizes_rs)));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    if (index_to_cart_pos != NULL) {
      if (npos > 0)
        offloadMemcpyAsyncDtoD((gb_dev_2), (grid_gs),
                               ((size_t)npos * sizeof(double complex)),
                               (offloadStream_t)stream);
      offloadMemsetAsync(
          gb_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          (offloadStream_t)stream);
      if (npos > 0)
        reorder_scatter_pairs_reverse(gb_dev_2, gb_dev_1, index_to_cart_pos,
                                      npos, 1.0, false, stream);
    } else {
      offloadMemcpyAsyncDtoD(
          (gb_dev_1), (grid_gs),
          ((size_t)product3(fft_sizes_gs) * sizeof(double complex)),
          (offloadStream_t)stream);
    }
  }

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    const int rs_vol_w = product3(fft_sizes_rs);
    const int gs_vol_w = product3(fft_sizes_gs);
    const int npos = number_of_positive_points;
    fft_gpu_ensure_buffer_size(imax(gs_vol_w, rs_vol_w));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    if (index_to_cart_pos != NULL) {
      if (npos > 0)
        offloadMemcpyAsyncDtoD((gb_dev_2), (grid_gs),
                               ((size_t)npos * sizeof(double complex)),
                               (offloadStream_t)stream);
      offloadMemsetAsync(
          gb_dev_1, 0,
          (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
          (offloadStream_t)stream);
      if (npos > 0)
        reorder_scatter_pairs_reverse(gb_dev_2, gb_dev_1, index_to_cart_pos,
                                      npos, 1.0, false, stream);
    } else {
      offloadMemcpyAsyncDtoD(
          (gb_dev_1), (grid_gs),
          ((size_t)gs_vol_w * sizeof(double complex)),
          (offloadStream_t)stream);
    }

    // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
    fft_gpu_1d_local_device(
        false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
        npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1], gb_dev_1, gb_dev_2,
        stream);

    // Perform second redistribution and transpose (z,x_d,y_d)->(x_d,y,z_d)
    offloadStreamSynchronize((offloadStream_t)stream);
    collect_y_and_distribute_z_blocked_comm_device(
        gb_dev_2, gb_dev_1, redistribution, sub_comm[0]);

    if (fft_sizes_rs[2] > 0) {
      collect_y_and_distribute_z_blocked_transpose_unpack_device(
          gb_dev_1, gb_dev_2, redistribution, proc2local_y_gs, stream);
      ray_bw_c2r_2d_device_resident(
          gb_dev_2, gb_dev_1, fft_sizes_rs, npts_global, npts_global_gspace,
          fft_sizes_rs[2], sub_comm[1]);
    }
    offloadMemcpyAsyncDtoD((grid_rs), (gb_dev_2),
                           ((size_t)rs_vol_w * sizeof(double)),
                           (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {
    if (fft_lib_uses_cufftmp()) {
#if defined(__CUFFTMP)
      {
        void *fft_stream = stream;
        const int rs_vol = (int)product3(fft_sizes_rs);
        const int gs_vol = (int)product3(fft_sizes_gs);
        const int npos = number_of_positive_points;
        int l0, l0s, l1, l1s;
        const int req_c2r = fft_cufftmp_mpi_3d_distributed_sizes_r2c(
            (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
            sub_comm[0], &l0, &l0s, &l1, &l1s);
        fft_gpu_ensure_buffer_size(
            imax(imax(gs_vol, req_c2r), (rs_vol + 1) / 2));
        double complex *d1 = fft_gpu_get_buffer_1();
        double complex *d2 = fft_gpu_get_buffer_2();
        if (index_to_cart_pos != NULL) {
          if (npos > 0)
            offloadMemcpyAsyncDtoD((d2), ( grid_gs), ( (size_t)npos * sizeof(double complex)), (offloadStream_t)stream);
          offloadMemsetAsync(d1, 0, (size_t)gs_vol * sizeof(double complex),
                             FFT_STREAM);
          if (npos > 0)
            reorder_scatter_pairs_reverse(
                d2, d1, (const int(*)[2])index_to_cart_pos, npos, 1.0, false,
                fft_stream);
          fft_cufftmp_mpi_3d_c2r_distributed_device(
              (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
              sub_comm[0], d1, (double *)d2, stream);
          offloadMemcpyAsyncDtoD((grid_rs), ( d2), ( (size_t)rs_vol * sizeof(double)), (offloadStream_t)stream);
        } else {
          offloadMemcpyAsyncDtoD((d1), ( grid_gs), ( (size_t)gs_vol * sizeof(double complex)), (offloadStream_t)stream);
          fft_gpu_launch_transpose_2d(
              (const double *)d1, (double *)d2,
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0],
              fft_sizes_gs[1] * fft_sizes_gs[2], fft_sizes_gs[0], 2, FFT_STREAM);
          fft_cufftmp_mpi_3d_c2r_distributed_device(
              (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
              sub_comm[0], d2, (double *)d1, stream);
          offloadMemcpyAsyncDtoD((grid_rs), ( d1), ( (size_t)rs_vol * sizeof(double)), (offloadStream_t)stream);
        }
        goto bw_c2r_done;
      }
#endif
      // Exchange the first two dimensions (x,y_d,z) -> (y_d,z,x)
      if (index_to_cart_pos != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
        gpu_scatter_index_pairs_input_host(grid_gs, index_to_cart_pos, grid_buffer_2, number_of_positive_points, false);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        gpu_transpose_local_complex_host(
            grid_gs, grid_buffer_2, fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0], fft_sizes_gs[1] * fft_sizes_gs[2],
            fft_sizes_gs[0]);
        offloadStreamSynchronize((offloadStream_t)stream);
      }

      // Distributed FFT (y_d,z,x) -> (z_d,y,x)
      fft_cufftmp_mpi_3d_c2r_distributed(
          (const int[3]){npts_global[2], npts_global[1], npts_global[0]},
          sub_comm[0], grid_buffer_2, (double *)grid_buffer_1);
      // Swap indices back (z_d,y,x) -> (x,y,z_d)
      gpu_transpose_xyz2zyx_double_host((const double *)grid_buffer_1, grid_rs,
                               fft_sizes_rs[2], fft_sizes_rs[1], npts_global[0],
                               fft_sizes_rs[1], 2 * npts_global_gspace[0],
                               fft_sizes_rs[1], fft_sizes_rs[2]);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      if (index_to_cart_pos != NULL) {
        memset(grid_buffer_1, 0,
               product3(fft_sizes_gs) * sizeof(double complex));
        gpu_scatter_index_pairs_input_host(grid_gs, index_to_cart_pos, grid_buffer_1, number_of_positive_points, false);
        offloadStreamSynchronize((offloadStream_t)stream);
      } else {
        memcpy(grid_buffer_1, grid_gs,
               product3(fft_sizes_gs) * sizeof(double complex));
      }

      // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
      fft_gpu_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                   false, true, npts_global[2],
                   fft_sizes_gs[0] * fft_sizes_gs[1], grid_buffer_1,
                   grid_buffer_2);

      // Collect data in y-direction and distribute x-direction (z,x,y_d) ->
      // (z_d,x,y)
      collect_y_and_distribute_z_blocked_comm(grid_buffer_2, grid_buffer_1,
                                              redistribution, sub_comm[0]);
      collect_y_and_distribute_z_blocked_unpack(
          grid_buffer_1, grid_buffer_2, redistribution, proc2local_y_gs);

      // Perform the second FFT and one transposition (z_d,x,y)->(y,z_d,x)
      fft_gpu_1d_local(false, npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                   false, true, npts_global[1],
                   fft_sizes_ms[0] * fft_sizes_ms[2], grid_buffer_2,
                   grid_buffer_1);
      // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
      fft_gpu_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                       false, true, npts_global[0] / 2 + 1,
                       fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_1,
                       grid_rs);
    }
  } else if (proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
      gpu_scatter_index_pairs_input_host(grid_gs, index_to_cart_pos, grid_buffer_1, number_of_positive_points, false);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    if (fft_sizes_rs[2] > 0) {
      if (fft_lib_uses_cufftmp()) {
        // Perform the first FFT in z-direction (x_d,y,z)->(x_d,y,z)
        fft_gpu_1d_local(false, npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                     false, false, npts_global[2], npts_global[2],
                     grid_buffer_1, grid_buffer_2);

        // (x_d,y,z) -> (y_d,x,z) -> (x,y,z) on device
        ray_bw_c2r_2d_device(grid_buffer_2, fft_sizes_rs, npts_global,
                             npts_global_gspace, fft_sizes_rs[2], sub_comm[1],
                             grid_rs);
      } else {
        // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
        fft_gpu_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                     fft_sizes_gs[0], false, true, grid_buffer_1,
                     grid_buffer_2);

        // Collect data in z-direction and distribute y-direction
        collect_x_and_distribute_y_blocked_comm(grid_buffer_2, grid_buffer_1,
                                                redistribution, sub_comm[1]);
        collect_x_and_distribute_y_blocked_unpack(
            grid_buffer_1, grid_buffer_2, redistribution, proc2local_x_gs);

        // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
        fft_gpu_1d_c2r_local(npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                         false, true, npts_global[0] / 2 + 1,
                         fft_sizes_rs[1] * fft_sizes_rs[2], grid_buffer_2,
                         grid_rs);
      }
    }
  } else {
    if (index_to_cart_pos != NULL) {
      memset(grid_buffer_1, 0, product3(fft_sizes_gs) * sizeof(double complex));
      gpu_scatter_index_pairs_input_host(grid_gs, index_to_cart_pos, grid_buffer_1, number_of_positive_points, false);
      offloadStreamSynchronize((offloadStream_t)stream);
    } else {
      memcpy(grid_buffer_1, grid_gs,
             product3(fft_sizes_gs) * sizeof(double complex));
    }

    // Perform the first two FFTs
    fft_gpu_2d_local(false, (const int[2]){npts_global[1], npts_global[2]},
                 npts_global_gspace[0], false, false, grid_buffer_1,
                 grid_buffer_2);
    // And the R2C FFT separately to get rid of additional transposition steps
    fft_gpu_1d_c2r_local(npts_global[0], npts_global[1] * npts_global[2], true,
                     true, npts_global[1] * npts_global[2],
                     npts_global[1] * npts_global[2], grid_buffer_2, grid_rs);
  }

bw_c2r_done:
  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  const int gs_src_extent =
      index_to_cart_pos != NULL
          ? gpu_index_pairs_source_extent(index_to_cart_pos,
                                          number_of_positive_points)
          : (int)product3(fft_sizes_gs);

  if (index_to_cart_pos != NULL) {
    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
            (size_t)gs_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_1, 0,
                       product3(fft_sizes_gs) * sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_reverse(grid_buffer_dev_2, grid_buffer_dev_1,
                                  index_to_cart_pos, number_of_positive_points,
                                  1.0, false, fft_stream);
  }

  // We use different data distribution schemes depending on the availability of
  // a distributed FFT library because FFTW requires the data to the different
  // FFTs to be consecutively stored in memory. This is not possible without a
  // distributed FFT library because this would require the implementation of
  // the Guru interface which is not available with all implementations of the
  // FFTW interface
  if (proc_grid[0] > 1 && proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {
      offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
              (size_t)gs_src_extent * sizeof(double complex)), (offloadStream_t)stream);
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         product3(fft_sizes_gs) * sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs_reverse(
          grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution and transpose
    // (z,x_d,y_d) -> (x_d,y,z_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);

    if (fft_sizes_rs[2] > 0) {

      collect_y_and_distribute_z_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
          fft_stream);

      // Perform the second FFT and one transposition (x,z,y)->(y,x,z)
      fft_gpu_1d_local_device(false, npts_global[1],
                              fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                              npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, sub_comm[1]);
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
      fft_gpu_1d_c2r_local_device(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_1, (double *)grid_buffer_dev_2, stream);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              (size_t)npts_global[0] * fft_sizes_rs[1] * fft_sizes_rs[2] *
                  sizeof(double)), (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {

    if (index_to_cart_pos != NULL) {
      offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
              (size_t)gs_src_extent * sizeof(double complex)), (offloadStream_t)stream);
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         product3(fft_sizes_gs) * sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs_reverse(
          grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first FFT and one transposition (x,y_d,z)->(z,x,y_d)
    fft_gpu_1d_local_device(false, npts_global[2],
                            fft_sizes_gs[0] * fft_sizes_gs[1], false, true,
                            npts_global[2], fft_sizes_gs[0] * fft_sizes_gs[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Collect data in y-direction and distribute x-direction (z,x,y_d) ->
    // (z_d,x,y)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_z_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[0]);
    collect_y_and_distribute_z_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_y_gs,
        fft_stream);

    // Perform the second FFT and one transposition (z_d,x,y)->(y,z_d,x)
    fft_gpu_1d_local_device(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // Perform the second FFT and one transposition (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_1, (double *)grid_buffer_dev_2, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
            (size_t)npts_global[0] * fft_sizes_rs[1] * fft_sizes_rs[2] *
                sizeof(double)), (offloadStream_t)stream);

  } else if (proc_grid[1] > 1) {
    if (index_to_cart_pos != NULL) {
      offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
              (size_t)gs_src_extent * sizeof(double complex)), (offloadStream_t)stream);
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         product3(fft_sizes_gs) * sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs_reverse(
          grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    if (fft_sizes_rs[2] > 0) {

      // Perform the first FFT in z-direction (x_d,y_d,z)->(z,x_d,y_d)
      fft_gpu_2d_local_device(
          false, (const int[2]){npts_global[1], npts_global[2]},
          fft_sizes_gs[0], false, true, grid_buffer_dev_1, grid_buffer_dev_2, stream);

      // Collect data in z-direction and distribute y-direction
      offloadStreamSynchronize((offloadStream_t)fft_stream);
      collect_x_and_distribute_y_blocked_comm_device(
          grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);
      collect_x_and_distribute_y_blocked_unpack_device(
          grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
          fft_stream);

      // Perform the third FFT and one transposition (y,x,z)->(z,y,x)
      fft_gpu_1d_c2r_local_device(
          npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
          npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
          grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              (size_t)npts_global[0] * fft_sizes_rs[1] * fft_sizes_rs[2] *
                  sizeof(double)), (offloadStream_t)stream);
    }
  } else {
    if (index_to_cart_pos != NULL) {
      offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
              (size_t)gs_src_extent * sizeof(double complex)), (offloadStream_t)stream);
      offloadMemsetAsync(grid_buffer_dev_1, 0,
                         product3(fft_sizes_gs) * sizeof(double complex),
                         FFT_STREAM);
      reorder_scatter_pairs_reverse(
          grid_buffer_dev_2, grid_buffer_dev_1, index_to_cart_pos,
          number_of_positive_points, 1.0, false, fft_stream);
    }

    // Perform the first two FFTs
    fft_gpu_2d_local_device(false,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // And the R2C FFT separately to get rid of additional transposition steps
    fft_gpu_1d_c2r_local_device(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
            (size_t)npts_global[0] * npts_global[1] * npts_global[2] *
                sizeof(double)), (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
#if defined(__CUFFTMP)
/*******************************************************************************
 * \brief Device-resident replacement of the "local transpose + distributed 2D
 *        C2C FFT" step used by the ray execution mode (forward).
 ******************************************************************************/
static void ray_fw_c2c_2d_device(const double complex *grid_rs,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_fw_c2c_2d_device");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  void *fft_stream = fft_gpu_get_stream();
  const int rs_vol = (int)product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  fft_gpu_ensure_buffer_size(imax(rs_vol, req));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  double complex *din, *dout;
  if (is_complex) {
    FFT_H2D(d1, grid_rs, (size_t)rs_vol * sizeof(double complex));
    if (fft_sizes_rs[2] == 1)
      fft_gpu_launch_transpose_2d((const double *)d1, (double *)d2,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[1], fft_sizes_rs[0], 2,
                                  FFT_STREAM);
    else
      fft_gpu_launch_transpose_2d_block(
          (const double *)d1, (double *)d2, fft_sizes_rs[1],
          fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
          fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2, FFT_STREAM);
    din = d2;
    dout = d1;
  } else {
    FFT_H2D(d1, grid_rs, (size_t)rs_vol * sizeof(double));
    fft_gpu_launch_real_to_complex((const double *)d1, (double *)d2, rs_vol,
                                   FFT_STREAM);
    if (fft_sizes_rs[2] == 1)
      fft_gpu_launch_transpose_2d((const double *)d2, (double *)d1,
                                  fft_sizes_rs[1], fft_sizes_rs[0],
                                  fft_sizes_rs[1], fft_sizes_rs[0], 2,
                                  FFT_STREAM);
    else
      fft_gpu_launch_transpose_2d_block(
          (const double *)d2, (double *)d1, fft_sizes_rs[1],
          fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
          fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], 2, FFT_STREAM);
    din = d1;
    dout = d2;
  }
  fft_cufftmp_mpi_2d_distributed_device(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, din, dout, fft_stream);
  FFT_D2H(grid_out, dout, (size_t)req * sizeof(double complex));
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident replacement of the "local transpose + distributed 2D
 *        R2C FFT" step used by the ray execution mode (forward).
 ******************************************************************************/
static void ray_fw_r2c_2d_device(const double *grid_rs,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_fw_r2c_2d_device");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  void *fft_stream = fft_gpu_get_stream();
  const int rs_vol = (int)product3(fft_sizes_rs);
  const int gspace0 = npts_global_gspace[0];
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  long long dst_extent;
  if (fft_sizes_rs[2] == 1)
    dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 +
                 npts_global[0];
  else
    dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 *
                     fft_sizes_rs[2] +
                 (long long)npts_global[0] * fft_sizes_rs[2];
  fft_gpu_ensure_buffer_size(
      imax(imax(rs_vol, req), (int)((dst_extent + 1) / 2)));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  FFT_H2D(d1, grid_rs, (size_t)rs_vol * sizeof(double));
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)d1, (double *)d2,
                                fft_sizes_rs[1], npts_global[0],
                                fft_sizes_rs[1], 2 * gspace0, 1, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)d1, (double *)d2, fft_sizes_rs[1], npts_global[0],
        fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2], 2 * gspace0,
        fft_sizes_rs[2], 1, FFT_STREAM);
  fft_cufftmp_mpi_2d_r2c_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      d2, d1, fft_stream);
  FFT_D2H(grid_out, d1, (size_t)req * sizeof(double complex));
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident replacement of the "distributed 2D C2C FFT + local
 *        transpose" step used by the ray execution mode (backward).
 ******************************************************************************/
static void ray_bw_c2c_2d_device(const double complex *grid_in,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_rs) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_bw_c2c_2d_device");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  void *fft_stream = fft_gpu_get_stream();
  const int rs_vol = (int)product3(fft_sizes_rs);
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  fft_gpu_ensure_buffer_size(imax(rs_vol, req));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  const size_t in_elems =
      (size_t)number_of_ffts * (size_t)npts_global[1] * (size_t)l1;
  FFT_H2D(d1, grid_in, in_elems * sizeof(double complex));
  fft_cufftmp_mpi_2d_distributed_device(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, d1, d2, fft_stream);
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)d2, (double *)d1,
                                fft_sizes_rs[0], fft_sizes_rs[1],
                                fft_sizes_rs[0], fft_sizes_rs[1], 2,
                                FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)d2, (double *)d1, fft_sizes_rs[0], fft_sizes_rs[1],
        fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1],
        fft_sizes_rs[2], 2, FFT_STREAM);
  if (is_complex) {
    FFT_D2H(grid_rs, d1, (size_t)rs_vol * sizeof(double complex));
  } else {
    fft_gpu_launch_complex_to_real((const double *)d1, (double *)d2, rs_vol,
                                   FFT_STREAM);
    FFT_D2H(grid_rs, d2, (size_t)rs_vol * sizeof(double));
  }
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident replacement of the "distributed 2D C2R FFT + local
 *        transpose" step used by the ray execution mode (backward).
 ******************************************************************************/
static void ray_bw_c2r_2d_device(const double complex *grid_in,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double *grid_rs) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_bw_c2r_2d_device");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);

  void *fft_stream = fft_gpu_get_stream();
  const int rs_vol = (int)product3(fft_sizes_rs);
  const int gspace0 = npts_global_gspace[0];
  int l0, l0s, l1, l1s;
  const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      &l0, &l0s, &l1, &l1s);
  long long src_extent;
  if (fft_sizes_rs[2] == 1)
    src_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 +
                 npts_global[0];
  else
    src_extent = (long long)(npts_global[0] - 1) * 2 * gspace0 *
                     fft_sizes_rs[2] +
                 (long long)fft_sizes_rs[1] * fft_sizes_rs[2];
  fft_gpu_ensure_buffer_size(
      imax(imax(rs_vol, req), (int)((src_extent + 1) / 2)));
  double complex *d1 = fft_gpu_get_buffer_1();
  double complex *d2 = fft_gpu_get_buffer_2();
  const size_t in_elems =
      (size_t)number_of_ffts * (size_t)npts_global[1] * (size_t)l1;
  FFT_H2D(d1, grid_in, in_elems * sizeof(double complex));
  fft_cufftmp_mpi_2d_c2r_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      d1, d2, fft_stream);
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)d2, (double *)d1,
                                npts_global[0], fft_sizes_rs[1], 2 * gspace0,
                                fft_sizes_rs[1], 1, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)d2, (double *)d1, npts_global[0], fft_sizes_rs[1],
        fft_sizes_rs[2], 2 * gspace0, fft_sizes_rs[2], fft_sizes_rs[1],
        fft_sizes_rs[2], 1, FFT_STREAM);
  FFT_D2H(grid_rs, d1, (size_t)rs_vol * sizeof(double));
  fft_stop_timer(fft_timer_handle);
}
/*******************************************************************************
 * \brief Device-resident cuFFTMp 2D transform for the ray path (forward C2C).
 ******************************************************************************/
static void ray_fw_c2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_fw_c2c_2d_dev_res");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);
  void *fft_stream = fft_gpu_get_stream();

  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d(
        (const double *)dev_in, (double *)dev_other, fft_sizes_rs[1],
        fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[0], 2, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)dev_in, (double *)dev_other, fft_sizes_rs[1],
        fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
        fft_sizes_rs[0], fft_sizes_rs[2], 2, FFT_STREAM);
  fft_cufftmp_mpi_2d_distributed_device(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_other, dev_in, fft_gpu_get_stream());
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident cuFFTMp 2D transform for the ray path (forward R2C).
 ******************************************************************************/
static void ray_fw_r2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_fw_r2c_2d_dev_res");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);
  void *fft_stream = fft_gpu_get_stream();

  const int gspace0 = npts_global_gspace[0];
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)dev_in, (double *)dev_other,
                                fft_sizes_rs[1], npts_global[0],
                                fft_sizes_rs[1], 2 * gspace0, 1, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)dev_in, (double *)dev_other, fft_sizes_rs[1],
        npts_global[0], fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
        2 * gspace0, fft_sizes_rs[2], 1, FFT_STREAM);
  fft_cufftmp_mpi_2d_r2c_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      dev_other, dev_in, fft_gpu_get_stream());
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident cuFFTMp 2D transform for the ray path (backward C2C).
 ******************************************************************************/
static void ray_bw_c2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_bw_c2c_2d_dev_res");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);
  void *fft_stream = fft_gpu_get_stream();

  fft_cufftmp_mpi_2d_distributed_device(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, dev_in, dev_other, fft_gpu_get_stream());
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d(
        (const double *)dev_other, (double *)dev_in, fft_sizes_rs[0],
        fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[1], 2, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)dev_other, (double *)dev_in, fft_sizes_rs[0],
        fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2],
        fft_sizes_rs[1], fft_sizes_rs[2], 2, FFT_STREAM);
  fft_stop_timer(fft_timer_handle);
}

/*******************************************************************************
 * \brief Device-resident cuFFTMp 2D transform for the ray path (backward C2R).
 ******************************************************************************/
static void ray_bw_c2r_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  char fft_timer_name[FFT_MAX_STRING_LENGTH + 1];
  memset(fft_timer_name, 0, FFT_MAX_STRING_LENGTH + 1);
  snprintf(fft_timer_name, FFT_MAX_STRING_LENGTH, "ray_bw_c2r_2d_dev_res");
  const int fft_timer_handle = fft_start_timer(fft_timer_name);
  void *fft_stream = fft_gpu_get_stream();

  const int gspace0 = npts_global_gspace[0];
  fft_cufftmp_mpi_2d_c2r_distributed_device(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      dev_in, dev_other, fft_gpu_get_stream());
  if (fft_sizes_rs[2] == 1)
    fft_gpu_launch_transpose_2d((const double *)dev_other, (double *)dev_in,
                                npts_global[0], fft_sizes_rs[1], 2 * gspace0,
                                fft_sizes_rs[1], 1, FFT_STREAM);
  else
    fft_gpu_launch_transpose_2d_block(
        (const double *)dev_other, (double *)dev_in, npts_global[0],
        fft_sizes_rs[1], fft_sizes_rs[2], 2 * gspace0, fft_sizes_rs[2],
        fft_sizes_rs[1], fft_sizes_rs[2], 1, FFT_STREAM);
  fft_stop_timer(fft_timer_handle);
}

#else
/* Host-staged fallbacks used when cuFFTMp is not compiled in. */
static void ray_fw_c2c_2d_device(const double complex *grid_rs,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out) {
  double complex *gb1 = get_buffer_1();
  if (is_complex) {
    gpu_transpose_local_complex_block_host(
        grid_rs, gb1, fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[2],
        fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2]);
    offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
  } else {
    gpu_real_to_complex_host((const double *)grid_rs, grid_out,
                             product3(fft_sizes_rs));
    gpu_transpose_local_complex_block_host(
        grid_out, gb1, fft_sizes_rs[1], fft_sizes_rs[0], fft_sizes_rs[2],
        fft_sizes_rs[1], fft_sizes_rs[2], fft_sizes_rs[0], fft_sizes_rs[2]);
    offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
  }
  fft_cufftmp_mpi_2d_distributed(
      true, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, gb1, grid_out);
}

static void ray_fw_r2c_2d_device(const double *grid_rs,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_out) {
  double complex *gb1 = get_buffer_1();
  gpu_transpose_local_double_block_host(
      grid_rs, (double *)gb1, fft_sizes_rs[1], npts_global[0],
      fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2],
      2 * npts_global_gspace[0], fft_sizes_rs[2]);
  offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
  fft_cufftmp_mpi_2d_r2c_distributed(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      (double *)gb1, grid_out);
}

static void ray_bw_c2c_2d_device(const double complex *grid_in,
                                 bool is_complex, const int fft_sizes_rs[3],
                                 const int npts_global[3], int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double complex *grid_rs) {
  double complex *gb1 = get_buffer_1();
  double complex *gb2 = get_buffer_2();
  (void)grid_in;
  fft_cufftmp_mpi_2d_distributed(
      false, (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts,
      sub_comm, gb1, gb2);
  if (is_complex) {
    gpu_transpose_local_complex_block_host(
        gb2, grid_rs, fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2],
        fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
    offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
  } else {
    gpu_transpose_local_complex_block_host(
        gb2, gb1, fft_sizes_rs[0], fft_sizes_rs[1], fft_sizes_rs[2],
        fft_sizes_rs[0], fft_sizes_rs[2], fft_sizes_rs[1], fft_sizes_rs[2]);
    gpu_complex_to_real_host(gb1, (double *)grid_rs, product3(fft_sizes_rs));
    offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
  }
}

static void ray_bw_c2r_2d_device(const double complex *grid_in,
                                 const int fft_sizes_rs[3],
                                 const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int number_of_ffts,
                                 const cp_mpi_comm_t sub_comm,
                                 double *grid_rs) {
  double complex *gb1 = get_buffer_1();
  double complex *gb2 = get_buffer_2();
  (void)grid_in;
  fft_cufftmp_mpi_2d_c2r_distributed(
      (const int[2]){npts_global[1], npts_global[0]}, number_of_ffts, sub_comm,
      gb1, (double *)gb2);
  gpu_transpose_local_double_block_host(
      (const double *)gb2, grid_rs, npts_global[0], fft_sizes_rs[1],
      fft_sizes_rs[2], 2 * npts_global_gspace[0], fft_sizes_rs[2],
      fft_sizes_rs[1], fft_sizes_rs[2]);
  offloadStreamSynchronize((offloadStream_t)fft_gpu_get_stream());
}

static void ray_fw_c2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  (void)dev_in; (void)dev_other; (void)fft_sizes_rs; (void)npts_global;
  (void)number_of_ffts; (void)sub_comm;
}
static void ray_fw_r2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  (void)dev_in; (void)dev_other; (void)fft_sizes_rs; (void)npts_global;
  (void)npts_global_gspace; (void)number_of_ffts; (void)sub_comm;
}
static void ray_bw_c2c_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  (void)dev_in; (void)dev_other; (void)fft_sizes_rs; (void)npts_global;
  (void)number_of_ffts; (void)sub_comm;
}
static void ray_bw_c2r_2d_device_resident(
    double complex *dev_in, double complex *dev_other,
    const int fft_sizes_rs[3], const int npts_global[3],
    const int npts_global_gspace[3], int number_of_ffts,
    const cp_mpi_comm_t sub_comm) {
  (void)dev_in; (void)dev_other; (void)fft_sizes_rs; (void)npts_global;
  (void)npts_global_gspace; (void)number_of_ffts; (void)sub_comm;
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
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_full = proc2local_gs[my_process][0][1] *
                      proc2local_gs[my_process][1][1] *
                      proc2local_gs[my_process][2][1];
  const int gs_in = index_to_cart_pos != NULL ? number_of_local_gpts : gs_full;
  fft_gpu_ensure_io_buffer_size(imax(rs_count, imax(gs_full, gs_in)));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  offloadMemcpyAsyncHtoD(dev_gs, grid_gs,
                         (size_t)gs_in * sizeof(double complex),
                         (offloadStream_t)stream);
  fft_3d_gpu_bw_c2r_blocked_device(
      dev_gs, index_to_cart_pos, number_of_local_gpts, (double *)dev_rs,
      npts_global, npts_global_gspace, proc2local_rs, proc2local_ms,
      proc2local_gs, proc2local_x_gs, proc2local_y_gs, redistribution, comm,
      sub_comm, stream);
  offloadMemcpyAsyncDtoH(grid_rs, dev_rs, (size_t)rs_count * sizeof(double),
                         (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
}

void fft_3d_gpu_fw_ray_device(const double complex *grid_rs, bool is_complex,
                       double complex *grid_gs, int npts_gs_local,
                       const int npts_global[3], int *index_to_ray,
                       int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
                       int (*proc2local_x_gs)[2], int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input) {
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    fft_gpu_ensure_buffer_size(imax(rs_vol, req));
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( rs_vol * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( rs_vol * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, rs_vol,
                                     FFT_STREAM);
    }
    ray_fw_c2c_2d_device_resident(grid_buffer_dev_1, grid_buffer_dev_2,
                                  fft_sizes_rs, npts_global, fft_sizes_rs[2],
                                  sub_comm[1]);
    collect_z_and_distribute_xy_ray_pack_transposed_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    reorder_gather_index(grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_gpu_2d_local_device(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        true, false, grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[1] > 1) {
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    fft_gpu_ensure_buffer_size(imax(rs_vol, req));
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( rs_vol * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( rs_vol * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, rs_vol,
                                     FFT_STREAM);
    }
    ray_fw_c2c_2d_device_resident(grid_buffer_dev_1, grid_buffer_dev_2,
                                  fft_sizes_rs, npts_global, fft_sizes_rs[2],
                                  sub_comm[1]);
    collect_z_and_distribute_xy_ray_pack_transposed_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, fft_stream);
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    reorder_gather_index(grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else {
    const int rs_vol_ray = product3(fft_sizes_rs);
    fft_gpu_ensure_buffer_size(imax(rs_vol_ray, npts_gs_local));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    if (is_complex) {
      if (reuse_input)
      gb_dev_1 = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD((gb_dev_1), (grid_rs), ((size_t)rs_vol_ray * sizeof(double complex)), ((offloadStream_t)stream));
    } else {
      fft_gpu_launch_real_to_complex((const double *)grid_rs,
                                     (double *)gb_dev_1, rs_vol_ray,
                                     (offloadStream_t)stream);
    }

    fft_gpu_3d_local_device(true, npts_global, 1, false, false, gb_dev_1,
                            gb_dev_2, stream);
    reorder_gather_index(gb_dev_2, gb_dev_1, index_to_ray, npts_gs_local,
                         scaling_factor, false, stream);
    offloadMemcpyAsyncDtoD(grid_gs, gb_dev_1,
                           (size_t)npts_gs_local * sizeof(double complex),
                           (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_local_device(true, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(grid_buffer_dev_2,
                                                grid_buffer_dev_1,
                                                redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1, npts_real,
                                     FFT_STREAM);
    }

    // Now, we only need a local 2D FFT (x,y,z_d) -> (z_d,x,y)
    fft_gpu_2d_local_device(
        true, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_ms[2],
        true, false, grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[1] > 1) {

    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_local_device(true, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
                            fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Perform redistribution (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    reorder_gather_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  } else {
    if (is_complex) {
      if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_rs), ((
              product3(fft_sizes_rs) * sizeof(double complex))), ((offloadStream_t)stream));
    } else {
      const int npts_real = product3(fft_sizes_rs);
      if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_rs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_rs), (( npts_real * sizeof(double))), ((offloadStream_t)stream));
      fft_gpu_launch_real_to_complex((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2, npts_real,
                                     FFT_STREAM);
    }

    fft_gpu_3d_local_device(true, npts_global, 1, false, false,
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    reorder_gather_index(grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray,
                         npts_gs_local, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), ( npts_gs_local * sizeof(double complex)), (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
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
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_count = imax(1, npts_gs_local);
  fft_gpu_ensure_io_buffer_size(imax(imax(1, rs_count), gs_count));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  const size_t rs_bytes =
      is_complex ? (size_t)rs_count * sizeof(double complex)
                 : (size_t)rs_count * sizeof(double);
  if (rs_bytes > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs, rs_bytes,
                           (offloadStream_t)stream);
  fft_3d_gpu_fw_ray_device(dev_rs, is_complex, dev_gs, npts_gs_local,
                           npts_global, index_to_ray, proc2local_rs,
                           proc2local_ms, proc2local_x_gs, rays_per_process,
                           redistribution, comm, sub_comm, stream, reuse_input);
  if (npts_gs_local > 0)
    offloadMemcpyAsyncDtoH(grid_gs, dev_gs,
                           (size_t)npts_gs_local * sizeof(double complex),
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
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
    const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_x_gs)[2], int *rays_per_process,
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2], void *stream) {

  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    const int gspace0 = npts_global_gspace[0];
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    long long dst_extent;
    if (fft_sizes_rs[2] == 1)
      dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
    else
      dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 *
                       fft_sizes_rs[2] +
                   (long long)npts_global[0] * fft_sizes_rs[2];
    fft_gpu_ensure_buffer_size(
        imax(imax(rs_vol, req), (int)((dst_extent + 1) / 2)));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    offloadMemcpyAsyncDtoD((dev1), ( grid_rs), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
    ray_fw_r2c_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  npts_global_gspace, fft_sizes_rs[2],
                                  sub_comm[1]);
    collect_z_and_distribute_xy_ray_pack_transposed_device(
        dev1, dev2, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(dev2, dev1, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(dev1, dev2, redistribution,
                                                  fft_stream);
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            dev2, dev1, stream);
    offloadMemsetAsync(dev2, 0,
                       (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        dev1, dev2, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_neg, number_of_negative_points, true,
        scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( dev2), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;
    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // The first two FFTs can be performed locally
    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], npts_global[1] * fft_sizes_ms[2], true, false,
        npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_1d_local_device(
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], true,
        false, npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // but we need to redistribute to rays (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[1] > 1) {
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    const int gspace0 = npts_global_gspace[0];
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    long long dst_extent;
    if (fft_sizes_rs[2] == 1)
      dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
    else
      dst_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 *
                       fft_sizes_rs[2] +
                   (long long)npts_global[0] * fft_sizes_rs[2];
    fft_gpu_ensure_buffer_size(
        imax(imax(rs_vol, req), (int)((dst_extent + 1) / 2)));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    offloadMemcpyAsyncDtoD((dev1), ( grid_rs), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
    ray_fw_r2c_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  npts_global_gspace, fft_sizes_rs[2],
                                  sub_comm[1]);
    collect_z_and_distribute_xy_ray_pack_transposed_device(
        dev1, dev2, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(dev2, dev1, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(dev1, dev2, redistribution,
                                                  fft_stream);
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            dev2, dev1, stream);
    offloadMemsetAsync(dev2, 0,
                       (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        dev1, dev2, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_neg, number_of_negative_points, true,
        scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( dev2), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else {
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    fft_gpu_ensure_buffer_size(
        imax(product3(fft_sizes_rs),
             npts_global_gspace[0] * npts_global[1] * npts_global[2]));
    offloadMemcpyAsyncDtoD((gb_dev_1), (grid_rs),
                           ((size_t)product3(fft_sizes_rs) * sizeof(double)),
                           (offloadStream_t)stream);

    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
        (double *)gb_dev_1, gb_dev_2, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_2d_local_device(true,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false, gb_dev_2,
                            gb_dev_1, stream);

    // Copy to the ray format
    offloadMemsetAsync(
        gb_dev_2, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
        (offloadStream_t)stream);
    reorder_scatter_pairs_multi(
        gb_dev_1, gb_dev_2, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0, false,
        scaling_factor, false, stream);
    offloadMemcpyAsyncDtoD(
        (grid_gs), (gb_dev_2),
        ((number_of_positive_points + number_of_negative_points) *
         sizeof(double complex)),
        (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {

    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // The first two FFTs can be performed locally
    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], npts_global[1] * fft_sizes_ms[2], true, false,
        npts_global[1] * fft_sizes_ms[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_1d_local_device(
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], true,
        false, npts_global_gspace[0] * fft_sizes_ms[2], npts_global[1],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // but we need to redistribute to rays (z_d,x,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else if (proc_grid[1] > 1) {

    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // Perform the first FFT (x,y_d,z_d) -> (y_d,z_d,x)
    fft_gpu_1d_r2c_local_device(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], true, false,
        fft_sizes_rs[1] * fft_sizes_rs[2], npts_global[0] / 2 + 1,
        (double *)grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Pack buffer for (y_d,z_d,x) -> (y,z_d,x_d)
    collect_y_and_distribute_x_blocked_pack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform communication for (y_d,z_d,x) -> (y,z_d,x_d)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_y_and_distribute_x_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform the second FFT (y,z_d,x_d) -> (z_d,x_d,y)
    fft_gpu_1d_local_device(true, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], true, false,
                            fft_sizes_ms[0] * fft_sizes_ms[2], npts_global[1],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second redistribution (z_d,x_d,y) -> (z,xy_d)
    collect_z_and_distribute_xy_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_z_and_distribute_xy_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_z_and_distribute_xy_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the third FFT (z,xy_d) -> (xy_d,z)
    fft_gpu_1d_local_device(true, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_1), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  } else {

    offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_rs), (
            product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);

    // FFTs (x,y,z_d) -> (y,z_d,x)
    fft_gpu_1d_r2c_local_device(npts_global[0], npts_global[1] * npts_global[2],
                                true, true, npts_global[1] * npts_global[2],
                                npts_global[1] * npts_global[2],
                                (double *)grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // second FFT (y,z_d,x) -> (z_d,x,y)
    fft_gpu_2d_local_device(true,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);

    // Copy to the ray format
    offloadMemsetAsync(
        grid_buffer_dev_2, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray_pos, number_of_positive_points, false,
        index_to_ray_neg, number_of_negative_points, true, NULL, 0,
        false, scaling_factor, false, fft_stream);
    offloadMemcpyAsyncDtoD((grid_gs), ( grid_buffer_dev_2), (
            (number_of_positive_points + number_of_negative_points) *
                sizeof(double complex)), (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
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
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int out_count = imax(1, number_of_positive_points +
                                    number_of_negative_points);
  fft_gpu_ensure_io_buffer_size(imax(imax(1, rs_count), out_count));
  double complex *dev_rs = fft_gpu_get_io_buffer_1();
  double complex *dev_gs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  if (rs_count > 0)
    offloadMemcpyAsyncHtoD(dev_rs, grid_rs,
                           (size_t)rs_count * sizeof(double),
                           (offloadStream_t)stream);
  fft_3d_gpu_fw_r2c_ray_device(
      (const double *)dev_rs, dev_gs, index_to_ray_pos, index_to_ray_neg,
      number_of_positive_points, number_of_positive_conj,
      number_of_negative_points, npts_global, npts_global_gspace,
      proc2local_rs, proc2local_ms, proc2local_x_gs, rays_per_process,
      redistribution, comm, sub_comm, stream);
  if (number_of_positive_points + number_of_negative_points > 0)
    offloadMemcpyAsyncDtoH(
        grid_gs, dev_gs,
        (size_t)(number_of_positive_points + number_of_negative_points) *
            sizeof(double complex),
        (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
}

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_ray_device(const double complex *grid_gs,
                       int *index_to_ray, int number_of_local_gpts,
                       double complex *grid_rs, bool is_complex,
                       const int npts_global[3], int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input) {
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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


  // Collect the local sizes (for buffer sizes and FFT dimensions)
  int fft_sizes_rs[3] = {proc2local_rs[my_process][0][1],
                         proc2local_rs[my_process][1][1],
                         proc2local_rs[my_process][2][1]};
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
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    fft_gpu_ensure_buffer_size(imax(rs_vol, req));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    if (reuse_input)
      (dev2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((dev2)), (grid_gs), (( number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        dev1, 0, (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index(dev2, dev1, index_to_ray, number_of_local_gpts, 1.0,
                          false, fft_stream);
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            dev1, dev2, stream);
    collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                comm);
    collect_xy_and_distribute_z_ray_unpack_transposed_device(
        dev2, dev1, redistribution, fft_stream);
    ray_bw_c2c_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  fft_sizes_rs[2], sub_comm[1]);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( dev1), ( rs_vol * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_complex_to_real((const double *)dev1, (double *)dev2,
                                     rs_vol, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( dev2), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
    }
  } else if (proc_grid[0] > 1) {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;
    if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
            number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                          number_of_local_gpts, 1.0, false, fft_stream);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT
    fft_gpu_2d_local_device(
        false, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        false, true, grid_buffer_dev_1, grid_buffer_dev_2, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }
    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }
  } else if (proc_grid[1] > 1) {
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    fft_gpu_ensure_buffer_size(imax(rs_vol, req));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    if (reuse_input)
      (dev2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((dev2)), (grid_gs), (( number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        dev1, 0, (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
        FFT_STREAM);
    reorder_scatter_index(dev2, dev1, index_to_ray, number_of_local_gpts, 1.0,
                          false, fft_stream);
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            dev1, dev2, stream);
    collect_xy_and_distribute_z_ray_pack_device(dev2, dev1, redistribution,
                                                fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(dev1, dev2, redistribution,
                                                comm);
    collect_xy_and_distribute_z_ray_unpack_transposed_device(
        dev2, dev1, redistribution, fft_stream);
    ray_bw_c2c_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  fft_sizes_rs[2], sub_comm[1]);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( dev1), ( rs_vol * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_launch_complex_to_real((const double *)dev1, (double *)dev2,
                                     rs_vol, FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( dev2), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
    }
  } else {
    // Ray distribution
    fft_gpu_ensure_buffer_size(
        imax(product3(npts_global), product3(fft_sizes_rs)));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    offloadMemsetAsync(
        gb_dev_2, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex),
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
          (const double *)gb_dev_1, (double *)gb_dev_2,
          product3(fft_sizes_rs), (offloadStream_t)stream);
      offloadMemcpyAsyncDtoD(grid_rs, gb_dev_2,
                             (size_t)product3(fft_sizes_rs) * sizeof(double),
                             (offloadStream_t)stream);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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
    if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
            number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                          number_of_local_gpts, 1.0, false, fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_local_device(false, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }

    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }

  } else if (proc_grid[0] > 1) {
    if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
            number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                          number_of_local_gpts, 1.0, false, fft_stream);
    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT
    fft_gpu_2d_local_device(
        false, (const int[2]){npts_global[0], npts_global[1]}, fft_sizes_rs[2],
        false, true, grid_buffer_dev_1, grid_buffer_dev_2, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }
    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_2,
                                     (double *)grid_buffer_dev_1,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }
  } else if (proc_grid[1] > 1) {
    if (reuse_input)
      (grid_buffer_dev_2) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_2)), (grid_gs), ((
            number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        grid_buffer_dev_1, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_index(grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray,
                          number_of_local_gpts, 1.0, false, fft_stream);

    // Perform the first FFT (xy_d,z) -> (z,xy_d)
    fft_gpu_1d_local_device(false, npts_global[2], number_of_local_xy_rays,
                            false, false, npts_global[2], npts_global[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform transpose (z,xy_d) -> (z_d,x_d,y)
    collect_xy_and_distribute_z_ray_pack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_xy_and_distribute_z_ray_comm_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_local_device(false, npts_global[0],
                            fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
                            npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2],
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    if (is_complex) {
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    }
    if (!is_complex) {
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }

  } else {
    // Ray distribution
    if (reuse_input)
      (grid_buffer_dev_1) = (double complex *)grid_gs;
    else
      offloadMemcpyAsyncDtoD(((grid_buffer_dev_1)), (grid_gs), ((
            number_of_local_gpts * sizeof(double complex))), ((offloadStream_t)stream));
    offloadMemsetAsync(
        grid_buffer_dev_2, 0,
        (size_t)fft_gpu_get_buffer_size() * sizeof(double complex), FFT_STREAM);
    reorder_scatter_index(grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray,
                          number_of_local_gpts, 1.0, false, fft_stream);

    if (is_complex) {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
              product3(fft_sizes_rs) * sizeof(double complex)), (offloadStream_t)stream);
    } else {
      fft_gpu_3d_local_device(false, npts_global, 1, false, false,
                              grid_buffer_dev_2, grid_buffer_dev_1, stream);
      fft_gpu_launch_complex_to_real((const double *)grid_buffer_dev_1,
                                     (double *)grid_buffer_dev_2,
                                     product3(fft_sizes_rs), FFT_STREAM);
      offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
              product3(fft_sizes_rs) * sizeof(double)), (offloadStream_t)stream);
    }
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
}

/*******************************************************************************
 * \brief Host-facing backward 3D-FFT wrapper (ray). Stages the g-space grid
 *        onto the device, runs the device entry point, and stages the
 *        real-space result back. Synchronizes on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_ray(const double complex *grid_gs,
                       int *index_to_ray, int number_of_local_gpts,
                       double complex *grid_rs, bool is_complex,
                       const int npts_global[3], int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  const int gs_in = imax(1, number_of_local_gpts);
  fft_gpu_ensure_io_buffer_size(imax(imax(1, rs_count), gs_in));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  if (number_of_local_gpts > 0)
    offloadMemcpyAsyncHtoD(dev_gs, grid_gs,
                           (size_t)number_of_local_gpts *
                               sizeof(double complex),
                           (offloadStream_t)stream);
  fft_3d_gpu_bw_ray_device(
      dev_gs, index_to_ray, number_of_local_gpts, dev_rs, is_complex,
      npts_global, proc2local_rs, proc2local_ms, proc2local_x_gs,
      rays_per_process, redistribution, comm, sub_comm, stream, reuse_input);
  if (rs_count > 0) {
    const size_t rs_bytes =
        is_complex ? (size_t)rs_count * sizeof(double complex)
                   : (size_t)rs_count * sizeof(double);
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs, rs_bytes,
                           (offloadStream_t)stream);
  }
  offloadStreamSynchronize((offloadStream_t)stream);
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
    const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_x_gs)[2], int *rays_per_process,
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2], void *stream) {
  if (fft_lib_uses_cufftmp() &&
      fft_lib_cufftmp_supported(npts_global, cp_mpi_comm_size(comm))) {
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
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    const int gspace0 = npts_global_gspace[0];
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    long long src_extent;
    if (fft_sizes_rs[2] == 1)
      src_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
    else
      src_extent = (long long)(npts_global[0] - 1) * 2 * gspace0 *
                       fft_sizes_rs[2] +
                   (long long)fft_sizes_rs[1] * fft_sizes_rs[2];
    fft_gpu_ensure_buffer_size(
        imax(imax(rs_vol, req), (int)((src_extent + 1) / 2)));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    int ray_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_pos, number_of_positive_points);
    const int z0_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_z0, number_of_ray_z0_points);
    if (z0_src_extent > ray_src_extent)
      ray_src_extent = z0_src_extent;
    offloadMemcpyAsyncDtoD((dev2), ( grid_gs), ( (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(dev1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        dev2, dev1, index_to_ray_pos, number_of_positive_conj, true,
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
                                                comm);
    collect_xy_and_distribute_z_ray_unpack_transposed_device(
        dev2, dev1, redistribution, fft_stream);
    ray_bw_c2r_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  npts_global_gspace, fft_sizes_rs[2],
                                  sub_comm[1]);
    offloadMemcpyAsyncDtoD((grid_rs), ( dev1), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
  } else if (proc_grid[0] > 1) {
    double complex *grid_buffer_dev_1 = fft_gpu_get_buffer_1();
    double complex *grid_buffer_dev_2 = fft_gpu_get_buffer_2();
    void *fft_stream = stream;
    int ray_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_pos, number_of_positive_points);
    const int z0_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_z0, number_of_ray_z0_points);
    if (z0_src_extent > ray_src_extent)
      ray_src_extent = z0_src_extent;
    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
            (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_conj, true,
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
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_1d_local_device(
        false, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], false,
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], npts_global[1] * fft_sizes_ms[2], false, true,
        npts_global[0] / 2 + 1, npts_global[1] * fft_sizes_ms[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
            (size_t)npts_global[0] * npts_global[1] * fft_sizes_ms[2] *
                sizeof(double)), (offloadStream_t)stream);
  } else if (proc_grid[1] > 1) {
    void *fft_stream = stream;
    const int rs_vol = product3(fft_sizes_rs);
    const int gspace0 = npts_global_gspace[0];
    int l0, l0s, l1, l1s;
    const int req = fft_cufftmp_mpi_2d_distributed_sizes_r2c(
        (const int[2]){npts_global[1], npts_global[0]}, fft_sizes_rs[2],
        sub_comm[1], &l0, &l0s, &l1, &l1s);
    long long src_extent;
    if (fft_sizes_rs[2] == 1)
      src_extent = (long long)(fft_sizes_rs[1] - 1) * 2 * gspace0 + npts_global[0];
    else
      src_extent = (long long)(npts_global[0] - 1) * 2 * gspace0 *
                       fft_sizes_rs[2] +
                   (long long)fft_sizes_rs[1] * fft_sizes_rs[2];
    fft_gpu_ensure_buffer_size(
        imax(imax(rs_vol, req), (int)((src_extent + 1) / 2)));
    double complex *dev1 = fft_gpu_get_buffer_1();
    double complex *dev2 = fft_gpu_get_buffer_2();
    int ray_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_pos, number_of_positive_points);
    const int z0_src_extent =
        gpu_index_pairs_source_extent(index_to_ray_z0, number_of_ray_z0_points);
    if (z0_src_extent > ray_src_extent)
      ray_src_extent = z0_src_extent;
    offloadMemcpyAsyncDtoD((dev2), ( grid_gs), ( (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(dev1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        dev2, dev1, index_to_ray_pos, number_of_positive_conj, true,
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
                                                comm);
    collect_xy_and_distribute_z_ray_unpack_transposed_device(
        dev2, dev1, redistribution, fft_stream);
    ray_bw_c2r_2d_device_resident(dev1, dev2, fft_sizes_rs, npts_global,
                                  npts_global_gspace, fft_sizes_rs[2],
                                  sub_comm[1]);
    offloadMemcpyAsyncDtoD((grid_rs), ( dev1), ( rs_vol * sizeof(double)), (offloadStream_t)stream);
  } else {
    const int ray_src_extent = imax(
        gpu_index_pairs_source_extent(index_to_ray_pos,
                                      number_of_positive_points),
        gpu_index_pairs_source_extent(index_to_ray_z0,
                                      number_of_ray_z0_points));
    fft_gpu_ensure_buffer_size(
        imax(ray_src_extent, product3(npts_global_gspace)));
    double complex *gb_dev_1 = fft_gpu_get_buffer_1();
    double complex *gb_dev_2 = fft_gpu_get_buffer_2();
    offloadMemcpyAsyncDtoD(
        gb_dev_1, grid_gs, (size_t)ray_src_extent * sizeof(double complex),
        (offloadStream_t)stream);
    offloadMemsetAsync(gb_dev_2, 0,
                       (size_t)product3(npts_global_gspace) *
                           sizeof(double complex),
                       (offloadStream_t)stream);
    reorder_scatter_pairs_multi(
        gb_dev_1, gb_dev_2, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true, stream);
    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_2d_local_device(false,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false, gb_dev_2,
                            gb_dev_1, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
        gb_dev_1, (double *)gb_dev_2, stream);
    offloadMemcpyAsyncDtoD((grid_rs), (gb_dev_2),
                           ((size_t)npts_global[0] * npts_global[1] *
                            npts_global[2] * sizeof(double)),
                           (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);

    return;
  }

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

  int proc_grid[2];
  int periods[2];
  int my_coord[2];
  cp_mpi_cart_get(comm, 2, proc_grid, periods, my_coord);

  int ray_src_extent =
      gpu_index_pairs_source_extent(index_to_ray_pos, number_of_positive_points);
  const int z0_src_extent =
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
    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
            (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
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
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);
    // Unpack the buffer
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
            (size_t)npts_global[0] * fft_sizes_rs[1] * fft_sizes_rs[2] *
                sizeof(double)), (offloadStream_t)stream);

  } else if (proc_grid[0] > 1) {

    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
            (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_conj, true,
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
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_1d_local_device(
        false, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2], false,
        true, npts_global[1], npts_global_gspace[0] * fft_sizes_ms[2],
        grid_buffer_dev_1, grid_buffer_dev_2, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], npts_global[1] * fft_sizes_ms[2], false, true,
        npts_global[0] / 2 + 1, npts_global[1] * fft_sizes_ms[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
            (size_t)npts_global[0] * npts_global[1] * fft_sizes_ms[2] *
                sizeof(double)), (offloadStream_t)stream);

  } else if (proc_grid[1] > 1) {
    offloadMemcpyAsyncDtoD((grid_buffer_dev_2), ( grid_gs), (
            (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_1, 0,
                       number_of_local_xy_rays * npts_global[2] *
                           sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_2, grid_buffer_dev_1, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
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
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, comm);
    collect_xy_and_distribute_z_ray_unpack_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, fft_stream);

    // Perform the second FFT (z_d,x_d,y) -> (y,z_d,x_d)
    fft_gpu_1d_local_device(false, npts_global[1],
                            fft_sizes_ms[0] * fft_sizes_ms[2], false, true,
                            npts_global[1], fft_sizes_ms[0] * fft_sizes_ms[2],
                            grid_buffer_dev_1, grid_buffer_dev_2, stream);

    // Perform second transpose (y,z_d,x_d) -> (y_d,z_d,x)
    offloadStreamSynchronize((offloadStream_t)fft_stream);
    collect_x_and_distribute_y_blocked_comm_device(
        grid_buffer_dev_2, grid_buffer_dev_1, redistribution, sub_comm[1]);
    // Unpack the buffer
    collect_x_and_distribute_y_blocked_unpack_device(
        grid_buffer_dev_1, grid_buffer_dev_2, redistribution, proc2local_x_gs,
        fft_stream);

    // Perform the third FFT (y_d,z_d,x) -> (x,y_d,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], fft_sizes_rs[1] * fft_sizes_rs[2], false, true,
        npts_global[0] / 2 + 1, fft_sizes_rs[1] * fft_sizes_rs[2],
        grid_buffer_dev_2, (double *)grid_buffer_dev_1, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_1), (
            (size_t)npts_global[0] * fft_sizes_rs[1] * fft_sizes_rs[2] *
                sizeof(double)), (offloadStream_t)stream);

  } else {
    offloadMemcpyAsyncDtoD((grid_buffer_dev_1), ( grid_gs), (
            (size_t)ray_src_extent * sizeof(double complex)), (offloadStream_t)stream);
    offloadMemsetAsync(grid_buffer_dev_2, 0,
                       product3(npts_global_gspace) * sizeof(double complex),
                       FFT_STREAM);
    reorder_scatter_pairs_multi(
        grid_buffer_dev_1, grid_buffer_dev_2, index_to_ray_pos, number_of_positive_conj, true,
        index_to_ray_pos + number_of_positive_conj,
        number_of_positive_points - number_of_positive_conj, false,
        index_to_ray_z0, number_of_ray_z0_points, true, 1.0, true,
        fft_stream);

    // second FFT (z_d,x,y) -> (y,z_d,x)
    fft_gpu_2d_local_device(false,
                            (const int[2]){npts_global[1], npts_global[2]},
                            npts_global_gspace[0], false, false,
                            grid_buffer_dev_2, grid_buffer_dev_1, stream);
    // third FFT (y,z_d,x) -> (x,y,z_d)
    fft_gpu_1d_c2r_local_device(
        npts_global[0], npts_global[1] * npts_global[2], true, true,
        npts_global[1] * npts_global[2], npts_global[1] * npts_global[2],
        grid_buffer_dev_1, (double *)grid_buffer_dev_2, stream);
    offloadMemcpyAsyncDtoD((grid_rs), ( grid_buffer_dev_2), (
            (size_t)npts_global[0] * npts_global[1] * npts_global[2] *
                sizeof(double)), (offloadStream_t)stream);
  }

  fft_stop_timer(handle2);
  fft_stop_timer(handle);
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
  const int my_process = cp_mpi_comm_rank(comm);
  const int rs_count = proc2local_rs[my_process][0][1] *
                       proc2local_rs[my_process][1][1] *
                       proc2local_rs[my_process][2][1];
  int gs_in = imax(gpu_index_pairs_source_extent(index_to_ray_pos,
                                                 number_of_positive_points),
                   gpu_index_pairs_source_extent(index_to_ray_z0,
                                                 number_of_ray_z0_points));
  if (gs_in < 1)
    gs_in = 1;
  fft_gpu_ensure_io_buffer_size(imax(imax(1, rs_count), gs_in));
  double complex *dev_gs = fft_gpu_get_io_buffer_1();
  double complex *dev_rs = fft_gpu_get_io_buffer_2();
  void *stream = fft_gpu_get_stream();
  if (gs_in > 0)
    offloadMemcpyAsyncHtoD(dev_gs, grid_gs,
                           (size_t)gs_in * sizeof(double complex),
                           (offloadStream_t)stream);
  fft_3d_gpu_bw_c2r_ray_device(
      dev_gs, index_to_ray_pos, number_of_positive_points,
      number_of_positive_conj, index_to_ray_z0, number_of_ray_z0_points,
      (double *)dev_rs, npts_global, npts_global_gspace, proc2local_rs,
      proc2local_ms, proc2local_x_gs, rays_per_process, redistribution, comm,
      sub_comm, stream);
  if (rs_count > 0)
    offloadMemcpyAsyncDtoH(grid_rs, dev_rs,
                           (size_t)rs_count * sizeof(double),
                           (offloadStream_t)stream);
  offloadStreamSynchronize((offloadStream_t)stream);
}




#else // !(__OFFLOAD && !__NO_OFFLOAD_FFT)

/* The distributed GPU FFT driver is not available without offload support.
 * These stubs keep fft_grid_layout.c linkable; they are never called because
 * fft_lib_use_gpu_driver() is false in such builds. Parameters are explicitly
 * marked unused to stay warning-free without compiler-specific pragmas. */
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
void fft_3d_gpu_fw_blocked(const double complex *grid_rs,
                           bool is_complex, double complex *grid_gs,
                           int *index_to_cart, const int npts_gs_local,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  (void)reuse_input;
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
void fft_3d_gpu_bw_blocked(const double complex *grid_gs,
                           int *index_to_cart, int number_of_local_gpts,
                           double complex *grid_rs, bool is_complex,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  (void)reuse_input;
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
void fft_3d_gpu_fw_ray(const double complex *grid_rs, bool is_complex,
                       double complex *grid_gs,
                       const int npts_gs_local, const int npts_global[3],
                       int *index_to_cart, int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  (void)reuse_input;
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
void fft_3d_gpu_fw_r2c_ray(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points, const int npts_global[3],
    const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_x_gs)[2], int *rays_per_process,
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2]) {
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
void fft_3d_gpu_bw_ray(const double complex *grid_gs, int *index_to_g,
                       int number_of_local_gpts,
                       double complex *grid_rs, bool is_complex,
                       const int npts_global[3], int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input) {
  (void)reuse_input;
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
void fft_3d_gpu_bw_c2r_ray(const double complex *restrict grid_gs,
                           int (*index_to_ray_pos)[2],
                           int number_of_positive_points,
                           int number_of_positive_conj,
                           int (*index_to_ray_z0)[2],
                           int number_of_ray_z0_points,
                           double *restrict grid_rs, const int npts_global[3],
                           const int npts_global_gspace[3],
                           int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_x_gs)[2], int *rays_per_process,
                           fft_redistribution_t *redistribution,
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
