/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#ifndef FFT_GPU_KERNELS_H
#define FFT_GPU_KERNELS_H

#include "../../offload/offload_runtime.h"
#include <stddef.h>
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)

#ifdef __cplusplus
extern "C" {
#endif

/*******************************************************************************
 * \brief Launcher for pw_real_to_complex kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_real_to_complex(const double *din, double *zout,
                                    const size_t ngpts, offloadStream_t stream);

/*******************************************************************************
 * \brief Launcher for pw_complex_to_real kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_complex_to_real(const double *zin, double *dout,
                                    const size_t ngpts, offloadStream_t stream);

/*******************************************************************************
 * \brief Launcher for pw_gather kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_gather(double *pwcc, const double *c, const double scale,
                           const size_t ngpts, const int *ghatmap,
                           offloadStream_t stream);

/*******************************************************************************
 * \brief Launcher for pw_scatter kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_scatter(double *c, const double *pwcc, const double scale,
                            const size_t ngpts, const int nmaps,
                            const int *ghatmap, offloadStream_t stream);

void fft_gpu_launch_half_gather(double *pw, const double *spectrum,
                                double scale, size_t ngpts, const int *map,
                                int nx, offloadStream_t stream);
void fft_gpu_launch_half_scatter(double *spectrum, const double *pw,
                                 double scale, size_t ngpts, const int *map,
                                 int nx, offloadStream_t stream);

void fft_gpu_launch_full_gather(double *pw, const double *spectrum,
                                double scale, size_t ngpts, const int *map,
                                const int *npts, offloadStream_t stream);
void fft_gpu_launch_project(double *spectrum, const double *full,
                            const int *npts, offloadStream_t stream);
void fft_gpu_launch_ray_pack_z_xy(const double *grid, double *send_buffer,
                                  const int *xy_to_proc, const int number_of_xy,
                                  const int my_size_x_gs,
                                  const int npts_global_y,
                                  const int my_size_z_rs,
                                  offloadStream_t stream);

void fft_gpu_launch_ray_unpack_z_xy(
    const double *recv_buffer, double *transposed, const int *xy_to_proc,
    const int number_of_xy, const int my_size_x_gs, const int npts_global_y,
    const int my_size_z_rs, offloadStream_t stream);

void fft_gpu_launch_ray_segment_copy(const double *src, double *dst,
                                     const int *segments, const int nsegments,
                                     const int o0_is_source,
                                     offloadStream_t stream);

void fft_gpu_launch_scale(double *data, const double scale, const size_t ngpts,
                          offloadStream_t stream);

void fft_gpu_launch_gather_index(const double *src, double *dst, const int *idx,
                                 const size_t n, const double scale,
                                 const bool conj, offloadStream_t stream);

void fft_gpu_launch_gather_index_ed(const double *src, double *dst,
                                    const int *idx, const size_t n,
                                    const double scale, const bool conj,
                                    const int element_doubles,
                                    const int idx_offset,
                                    offloadStream_t stream);

void fft_gpu_launch_scatter_index(const double *src, double *dst,
                                  const int *idx, const size_t n,
                                  const double scale, const bool conj,
                                  offloadStream_t stream);

void fft_gpu_launch_scatter_index_ed(const double *src, double *dst,
                                     const int *idx, const size_t n,
                                     const double scale, const bool conj,
                                     const int element_doubles,
                                     const int idx_offset,
                                     offloadStream_t stream);

void fft_gpu_launch_packed_block_transpose(
    const double *a, double *b, const int n0, const int l1, const int seg,
    const long long a_cell_stride, const long long b_cell_stride,
    const int a_is_ro, offloadStream_t stream);

void fft_gpu_launch_scatter_pairs(const double *src, double *dst,
                                  const int *pairs, const size_t n,
                                  const double scale, const bool conj,
                                  const bool reverse, offloadStream_t stream);
void fft_gpu_launch_scatter_pairs_multi(
    const double *src, double *dst, const int *pairs0, const size_t n0,
    const bool conj0, const int *pairs1, const size_t n1, const bool conj1,
    const int *pairs2, const size_t n2, const bool conj2, const double scale,
    const bool reverse, offloadStream_t stream);

void fft_gpu_launch_transpose_2d(const double *src, double *dst,
                                 const int number_of_columns,
                                 const int number_of_rows,
                                 const long long leading_dimension_src,
                                 const long long leading_dimension_dst,
                                 const int element_doubles,
                                 offloadStream_t stream);

void fft_gpu_launch_transpose_2d_scale(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const int element_doubles,
    const double scale, offloadStream_t stream);

void fft_gpu_launch_transpose_2d_block(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const int block_size,
    const long long total_columns_src, const long long total_block_src,
    const long long total_columns_dst, const long long total_block_dst,
    const int element_doubles, offloadStream_t stream);

void fft_gpu_launch_transpose_xyz2zyx(
    const double *src, double *dst, const int npts_0, const int npts_1,
    const int npts_2, const long long local_dim_1, const long long local_dim_2,
    const long long local_dim_transposed_0,
    const long long local_dim_transposed_2, const int element_doubles,
    offloadStream_t stream);

#ifdef __cplusplus
}
#endif

#endif // defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
#endif

// EOF
