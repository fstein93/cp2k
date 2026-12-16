/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "../../offload/offload_runtime.h"
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)

#include "fft_gpu_kernels.h"

#if defined(_OMP_H)
#error "OpenMP should not be used in .cu files to accommodate HIP."
#endif

#include <stddef.h>

/* Use a bounded one-dimensional grid and a grid-stride loop so that element
 * counts beyond INT_MAX are handled without overflowing the launch or kernel
 * index arithmetic. */
static inline unsigned int fft_gpu_grid_dim(const size_t n,
                                            const unsigned int threads) {
  const size_t blocks = (n + (size_t)threads - 1) / (size_t)threads;
  return (unsigned int)(blocks < 65535 ? blocks : 65535);
}

/*******************************************************************************
 * \brief   Performs a out-of-place copy of a double precision vector (first
 *          half filled) into a double precision complex vector on the GPU.
 *          It requires a global double precision vector 'zout' of length '2n'.
 *          [memory (shared):  none Byte
 *           memory (private): 4 Byte
 *           memory (global):  16*n Byte]
 *          n - size of double precision input vector
 * \author  Andreas Gloess
 ******************************************************************************/
__global__ void pw_real_to_complex(const double *din, double *zout,
                                   const size_t ngpts) {
  for (size_t igpt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       igpt < ngpts; igpt += (size_t)gridDim.x * blockDim.x) {
    zout[2 * igpt] = din[igpt];
    zout[2 * igpt + 1] = 0.0;
  }
}

/*******************************************************************************
 * \brief Launcher for pw_real_to_complex kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_real_to_complex(const double *din, double *zout,
                                    const size_t ngpts, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int threadsPerBlock = 1024;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, threadsPerBlock);
  pw_real_to_complex<<<numBlocks, threadsPerBlock, 0, stream>>>(din, zout,
                                                                ngpts);
}

/*******************************************************************************
 * \brief   Performs a out-of-place copy of a double precision complex vector
 *          (real part) into a double precision vector on the GPU.
 *          It requires a global double precision vector 'dout' of length 'n'.
 *          [memory (shared):  none Byte
 *           memory (private): 4 Byte
 *           memory (global):  16*n Byte]
 *          n - size of double precision output vector
 * \author  Andreas Gloess
 ******************************************************************************/
__global__ void pw_complex_to_real(const double *zin, double *dout,
                                   const size_t ngpts) {
  for (size_t igpt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       igpt < ngpts; igpt += (size_t)gridDim.x * blockDim.x) {
    dout[igpt] = zin[2 * igpt];
  }
}

/*******************************************************************************
 * \brief Launcher for pw_complex_to_real kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_complex_to_real(const double *zin, double *dout,
                                    const size_t ngpts, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int threadsPerBlock = 1024;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, threadsPerBlock);
  pw_complex_to_real<<<numBlocks, threadsPerBlock, 0, stream>>>(zin, dout,
                                                                ngpts);
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) gather and scale on the GPU.
 * \author  Andreas Gloess
 ******************************************************************************/
__global__ void pw_gather(double *pwcc, const double *c, const double scale,
                          const size_t ngpts, const int *ghatmap) {
  for (size_t igpt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       igpt < ngpts; igpt += (size_t)gridDim.x * blockDim.x) {
    const size_t src = (size_t)ghatmap[igpt];
    pwcc[2 * igpt] = scale * c[2 * src];
    pwcc[2 * igpt + 1] = scale * c[2 * src + 1];
  }
}

/*******************************************************************************
 * \brief Launcher for pw_gather kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_gather(double *pwcc, const double *c, const double scale,
                           const size_t ngpts, const int *ghatmap,
                           offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int threadsPerBlock = 32;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, threadsPerBlock);
  pw_gather<<<numBlocks, threadsPerBlock, 0, stream>>>(pwcc, c, scale, ngpts,
                                                       ghatmap);
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) scatter and scale on the GPU.
 * \author  Andreas Gloess
 ******************************************************************************/
__global__ void pw_scatter(double *c, const double *pwcc, const double scale,
                           const size_t ngpts, const int nmaps,
                           const int *ghatmap) {
  for (size_t igpt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       igpt < ngpts; igpt += (size_t)gridDim.x * blockDim.x) {
    const size_t dst = (size_t)ghatmap[igpt];
    c[2 * dst] = scale * pwcc[2 * igpt];
    c[2 * dst + 1] = scale * pwcc[2 * igpt + 1];
    if (nmaps == 2) {
      const size_t dst2 = (size_t)ghatmap[igpt + ngpts];
      c[2 * dst2] = scale * pwcc[2 * igpt];
      c[2 * dst2 + 1] = -scale * pwcc[2 * igpt + 1];
    }
  }
}

/*******************************************************************************
 * \brief Launcher for pw_scatter kernel.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_launch_scatter(double *c, const double *pwcc, const double scale,
                            const size_t ngpts, const int nmaps,
                            const int *ghatmap, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int threadsPerBlock = 32;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, threadsPerBlock);
  pw_scatter<<<numBlocks, threadsPerBlock, 0, stream>>>(c, pwcc, scale, ngpts,
                                                        nmaps, ghatmap);
}

// The real FFT compresses x, whereas CP2K's half space is selected along z.
// Convert a full index to a packed index, rejecting the omitted half.
static __device__ int half_index(const int index, const int nx) {
  const int row = index / nx;
  const int x = index - row * nx;
  return x <= nx / 2 ? row * (nx / 2 + 1) + x : -1;
}

static __global__ void pw_half_gather(double *pw, const double *spectrum,
                                      const double scale, const size_t ngpts,
                                      const int *map, const int nx) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < ngpts;
       i += (size_t)gridDim.x * blockDim.x) {
    const int pos = half_index(map[i], nx);
    const size_t j =
        (size_t)(pos >= 0 ? pos : half_index(map[i + ngpts], nx));
    pw[2ull * i] = scale * spectrum[2 * j];
    pw[2ull * i + 1] = (pos >= 0 ? scale : -scale) * spectrum[2 * j + 1];
  }
}

static __global__ void pw_half_scatter(double *spectrum, const double *pw,
                                       const double scale, const size_t ngpts,
                                       const int *map, const int nx) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < ngpts;
       i += (size_t)gridDim.x * blockDim.x) {
    const int pos = half_index(map[i], nx);
    const int neg = half_index(map[i + ngpts], nx);
    const double re = scale * pw[2ull * i];
    const double im = scale * pw[2ull * i + 1];
    // Both partners occur on the x=0 and (for even nx) Nyquist planes.
    // Self-conjugate points must be real for the inverse real FFT.
    if (pos >= 0) {
      spectrum[2ull * pos] = re;
      spectrum[2ull * pos + 1] = pos == neg ? 0.0 : im;
    }
    if (neg >= 0 && neg != pos) {
      spectrum[2ull * neg] = re;
      spectrum[2ull * neg + 1] = -im;
    }
  }
}

void fft_gpu_launch_half_gather(double *pw, const double *spectrum,
                                double scale, size_t ngpts, const int *map,
                                int nx, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, 256);
  pw_half_gather<<<numBlocks, 256, 0, stream>>>(pw, spectrum, scale, ngpts, map,
                                                nx);
}

void fft_gpu_launch_half_scatter(double *spectrum, const double *pw,
                                 double scale, size_t ngpts, const int *map,
                                 int nx, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, 256);
  pw_half_scatter<<<numBlocks, 256, 0, stream>>>(spectrum, pw, scale, ngpts,
                                                 map, nx);
}

static __device__ int mirror(int k, int n) { return k == 0 ? 0 : n - k; }

static __global__ void pw_full_gather(double *pw, const double *spectrum,
                                      double scale, size_t ngpts, const int *map,
                                      int nx, int ny, int nz) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < ngpts;
       i += (size_t)gridDim.x * blockDim.x) {
    const int row = map[i] / nx;
    const int x = map[i] - row * nx;
    const bool direct = x <= nx / 2;
    const int r =
        direct ? row : mirror(row / ny, nz) * ny + mirror(row % ny, ny);
    const size_t j = (size_t)r * (size_t)(nx / 2 + 1) +
                     (size_t)(direct ? x : nx - x);
    pw[2ull * i] = scale * spectrum[2 * j];
    pw[2ull * i + 1] = (direct ? scale : -scale) * spectrum[2 * j + 1];
  }
}

static __global__ void project_hermitian(double *spectrum, const double *full,
                                         int nx, int ny, int nz, size_t nc) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nc;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t half = (size_t)(nx / 2 + 1);
    const size_t row = i / half;
    const size_t x = i - row * half;
    const size_t pos = row * (size_t)nx + x;
    const size_t r0 =
        (size_t)mirror((int)(row / (size_t)ny), nz) * (size_t)ny +
        (size_t)mirror((int)(row % (size_t)ny), ny);
    const size_t neg = r0 * (size_t)nx + (size_t)mirror((int)x, nx);
    spectrum[2ull * i] = .5 * (full[2 * pos] + full[2 * neg]);
    spectrum[2ull * i + 1] = .5 * (full[2 * pos + 1] - full[2 * neg + 1]);
  }
}

void fft_gpu_launch_full_gather(double *pw, const double *spectrum,
                                double scale, size_t ngpts, const int *map,
                                const int *npts, offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, 256);
  pw_full_gather<<<numBlocks, 256, 0, stream>>>(
      pw, spectrum, scale, ngpts, map, npts[0], npts[1], npts[2]);
}

void fft_gpu_launch_project(double *spectrum, const double *full,
                            const int *npts, offloadStream_t stream) {
  if (npts[0] <= 0 || npts[1] <= 0 || npts[2] <= 0)
    return;
  const size_t nc =
      (size_t)(npts[0] / 2 + 1) * (size_t)npts[1] * (size_t)npts[2];
  if (nc == 0)
    return;
  const unsigned int numBlocks = fft_gpu_grid_dim(nc, 256);
  project_hermitian<<<numBlocks, 256, 0, stream>>>(
      spectrum, full, npts[0], npts[1], npts[2], nc);
}

/*******************************************************************************
 * \brief Ray pack z xy.
 ******************************************************************************/
__global__ void ray_pack_z_xy(const double *grid, double *send_buffer,
                              const int *xy_to_proc, const int number_of_xy,
                              const int my_size_x_gs, const int npts_global_y,
                              const int my_size_z_rs) {
  const size_t total = (size_t)number_of_xy * (size_t)my_size_z_rs;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (size_t)gridDim.x * blockDim.x) {
    const size_t xy_pair = idx / (size_t)my_size_z_rs;
    const size_t index_z = idx % (size_t)my_size_z_rs;
    const size_t src = 2 * (index_z * (size_t)my_size_x_gs *
                                (size_t)npts_global_y +
                            xy_pair);
    const size_t dst =
        2 * ((size_t)xy_to_proc[xy_pair] * (size_t)my_size_z_rs + index_z);
    send_buffer[dst] = grid[src];
    send_buffer[dst + 1] = grid[src + 1];
  }
}

/*******************************************************************************
 * \brief Launch the kernel that packs ray-layout data by z into xy segments.
 ******************************************************************************/
void fft_gpu_launch_ray_pack_z_xy(const double *grid, double *send_buffer,
                                  const int *xy_to_proc, const int number_of_xy,
                                  const int my_size_x_gs,
                                  const int npts_global_y,
                                  const int my_size_z_rs,
                                  offloadStream_t stream) {
  if (number_of_xy <= 0 || my_size_z_rs <= 0)
    return;
  const size_t total = (size_t)number_of_xy * (size_t)my_size_z_rs;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(total, threadsPerBlock);
  ray_pack_z_xy<<<numBlocks, threadsPerBlock, 0, stream>>>(
      grid, send_buffer, xy_to_proc, number_of_xy, my_size_x_gs, npts_global_y,
      my_size_z_rs);
}

/*******************************************************************************
 * \brief Ray unpack z xy.
 ******************************************************************************/
__global__ void ray_unpack_z_xy(const double *recv_buffer, double *transposed,
                                const int *xy_to_proc, const int number_of_xy,
                                const int my_size_x_gs, const int npts_global_y,
                                const int my_size_z_rs) {
  const size_t total = (size_t)number_of_xy * (size_t)my_size_z_rs;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (size_t)gridDim.x * blockDim.x) {
    const size_t xy_pair = idx / (size_t)my_size_z_rs;
    const size_t index_z = idx % (size_t)my_size_z_rs;
    const size_t dst = 2 * (index_z * (size_t)my_size_x_gs *
                                (size_t)npts_global_y +
                            xy_pair);
    const size_t src =
        2 * ((size_t)xy_to_proc[xy_pair] * (size_t)my_size_z_rs + index_z);
    transposed[dst] = recv_buffer[src];
    transposed[dst + 1] = recv_buffer[src + 1];
  }
}

/*******************************************************************************
 * \brief Launch the kernel that unpacks xy segments into ray-layout data by z.
 ******************************************************************************/
void fft_gpu_launch_ray_unpack_z_xy(
    const double *recv_buffer, double *transposed, const int *xy_to_proc,
    const int number_of_xy, const int my_size_x_gs, const int npts_global_y,
    const int my_size_z_rs, offloadStream_t stream) {
  if (number_of_xy <= 0 || my_size_z_rs <= 0)
    return;
  const size_t total = (size_t)number_of_xy * (size_t)my_size_z_rs;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(total, threadsPerBlock);
  ray_unpack_z_xy<<<numBlocks, threadsPerBlock, 0, stream>>>(
      recv_buffer, transposed, xy_to_proc, number_of_xy, my_size_x_gs,
      npts_global_y, my_size_z_rs);
}

/* Copy a set of contiguous segments described by (offset0, offset1, length)
 * triples.  One block per segment replaces millions of tiny memcpy calls. */
/*******************************************************************************
 * \brief Ray segment copy kernel.
 ******************************************************************************/
__global__ void ray_segment_copy_kernel(const double2 *src, double2 *dst,
                                        const int *segments,
                                        const int nsegments,
                                        const int o0_is_source) {
  for (int r = blockIdx.x; r < nsegments; r += gridDim.x) {
    const int o0 = segments[3 * r];
    const int o1 = segments[3 * r + 1];
    const int len = segments[3 * r + 2];
    const double2 *s;
    double2 *d;
    if (o0_is_source) {
      s = src + o0;
      d = dst + o1;
    } else {
      s = src + o1;
      d = dst + o0;
    }
    for (int i = threadIdx.x; i < len; i += blockDim.x)
      d[i] = s[i];
  }
}

/*******************************************************************************
 * \brief Launch the ray segment copy kernel.
 ******************************************************************************/
void fft_gpu_launch_ray_segment_copy(const double *src, double *dst,
                                     const int *segments, const int nsegments,
                                     const int o0_is_source,
                                     offloadStream_t stream) {
  if (nsegments <= 0)
    return;
  const unsigned int numBlocks =
      (unsigned int)(nsegments < 65535 ? nsegments : 65535);
  ray_segment_copy_kernel<<<numBlocks, 128, 0, stream>>>(
      (const double2 *)src, (double2 *)dst, segments, nsegments, o0_is_source);
}

/* Coalesced block transpose used to convert between the cuFFTMp produced /
 * consumed layout and CP2K's transposed layout without an index map. */
/*******************************************************************************
 * \brief Packed block transpose kernel.
 ******************************************************************************/
__global__ void packed_block_transpose_kernel(const double2 *a, double2 *b,
                                              const int n0, const int l1,
                                              const int seg,
                                              const long long a_cell_stride,
                                              const long long b_cell_stride,
                                              const int a_is_ro) {
  const int i0 = blockIdx.x;
  const int i1 = blockIdx.y;
  long long so, doff;
  if (a_is_ro) {
    so = ((long long)i0 * l1 + i1) * a_cell_stride;
    doff = ((long long)i1 * n0 + i0) * b_cell_stride;
  } else {
    so = ((long long)i1 * n0 + i0) * a_cell_stride;
    doff = ((long long)i0 * l1 + i1) * b_cell_stride;
  }
  for (int k = threadIdx.x; k < seg; k += blockDim.x)
    b[doff + k] = a[so + k];
}

/*******************************************************************************
 * \brief Launch the packed-block transpose kernel.
 ******************************************************************************/
void fft_gpu_launch_packed_block_transpose(
    const double *a, double *b, const int n0, const int l1, const int seg,
    const long long a_cell_stride, const long long b_cell_stride,
    const int a_is_ro, offloadStream_t stream) {
  if (n0 <= 0 || l1 <= 0 || seg <= 0)
    return;
  const dim3 grid(n0, l1);
  packed_block_transpose_kernel<<<grid, 128, 0, stream>>>(
      (const double2 *)a, (double2 *)b, n0, l1, seg, a_cell_stride,
      b_cell_stride, a_is_ro);
}

/*******************************************************************************
 * \brief Gather index kernel.
 ******************************************************************************/
__global__ void gather_index_kernel(const double *src, double *dst,
                                    const int *idx, const size_t n,
                                    const double scale, const bool conj,
                                    const int element_doubles,
                                    const int idx_offset) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t j = (size_t)((long long)idx[i] + (long long)idx_offset);
    if (element_doubles == 2) {
      double re = src[2 * j];
      double im = src[2 * j + 1];
      if (conj)
        im = -im;
      dst[2 * i] = scale * re;
      dst[2 * i + 1] = scale * im;
    } else {
      dst[i] = scale * src[j];
    }
  }
}

/*******************************************************************************
 * \brief Launch the indexed gather kernel (element-doubles variant).
 ******************************************************************************/
void fft_gpu_launch_gather_index_ed(const double *src, double *dst,
                                    const int *idx, const size_t n,
                                    const double scale, const bool conj,
                                    const int element_doubles,
                                    const int idx_offset,
                                    offloadStream_t stream) {
  if (n == 0)
    return;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(n, threadsPerBlock);
  gather_index_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
      src, dst, idx, n, scale, conj, element_doubles, idx_offset);
}

/*******************************************************************************
 * \brief Launch the indexed gather kernel.
 ******************************************************************************/
void fft_gpu_launch_gather_index(const double *src, double *dst, const int *idx,
                                 const size_t n, const double scale,
                                 const bool conj, offloadStream_t stream) {
  fft_gpu_launch_gather_index_ed(src, dst, idx, n, scale, conj, 2, 0, stream);
}

/*******************************************************************************
 * \brief Scatter index kernel.
 ******************************************************************************/
__global__ void scatter_index_kernel(const double *src, double *dst,
                                     const int *idx, const size_t n,
                                     const double scale, const bool conj,
                                     const int element_doubles,
                                     const int idx_offset) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t j = (size_t)((long long)idx[i] + (long long)idx_offset);
    if (element_doubles == 2) {
      double re = src[2 * i];
      double im = src[2 * i + 1];
      if (conj)
        im = -im;
      dst[2 * j] = scale * re;
      dst[2 * j + 1] = scale * im;
    } else {
      dst[j] = scale * src[i];
    }
  }
}

/*******************************************************************************
 * \brief Launch the indexed scatter kernel (element-doubles variant).
 ******************************************************************************/
void fft_gpu_launch_scatter_index_ed(const double *src, double *dst,
                                     const int *idx, const size_t n,
                                     const double scale, const bool conj,
                                     const int element_doubles,
                                     const int idx_offset,
                                     offloadStream_t stream) {
  if (n == 0)
    return;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(n, threadsPerBlock);
  scatter_index_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
      src, dst, idx, n, scale, conj, element_doubles, idx_offset);
}

/*******************************************************************************
 * \brief Launch the indexed scatter kernel.
 ******************************************************************************/
void fft_gpu_launch_scatter_index(const double *src, double *dst,
                                  const int *idx, const size_t n,
                                  const double scale, const bool conj,
                                  offloadStream_t stream) {
  fft_gpu_launch_scatter_index_ed(src, dst, idx, n, scale, conj, 2, 0, stream);
}

/*******************************************************************************
 * \brief Scatter pairs kernel.
 ******************************************************************************/
__global__ void scatter_pairs_kernel(const double *src, double *dst,
                                     const int *pairs, const size_t n,
                                     const double scale, const bool conj,
                                     const bool reverse) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t s =
        (size_t)(reverse ? pairs[2 * i] : pairs[2 * i + 1]);
    const size_t d = (size_t)(reverse ? pairs[2 * i + 1] : pairs[2 * i]);
    double re = src[2 * s];
    double im = src[2 * s + 1];
    if (conj)
      im = -im;
    dst[2 * d] = scale * re;
    dst[2 * d + 1] = scale * im;
  }
}

/*******************************************************************************
 * \brief Launch the paired scatter kernel.
 ******************************************************************************/
void fft_gpu_launch_scatter_pairs(const double *src, double *dst,
                                  const int *pairs, const size_t n,
                                  const double scale, const bool conj,
                                  const bool reverse, offloadStream_t stream) {
  if (n == 0)
    return;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(n, threadsPerBlock);
  scatter_pairs_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
      src, dst, pairs, n, scale, conj, reverse);
}

// Fused variant: scatter up to three index-pair sections in a single launch.
/*******************************************************************************
 * \brief Scatter pairs multi kernel.
 ******************************************************************************/
__global__ void scatter_pairs_multi_kernel(const double *src, double *dst,
                                           const int *pairs0, const size_t n0,
                                           const bool conj0, const int *pairs1,
                                           const size_t n1, const bool conj1,
                                           const int *pairs2, const size_t n2,
                                           const bool conj2, const double scale,
                                           const bool reverse) {
  const size_t total = n0 + n1 + n2;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const int *pairs;
    bool conj;
    size_t j = i;
    if (j < n0) {
      pairs = pairs0;
      conj = conj0;
    } else if (j < n0 + n1) {
      j -= n0;
      pairs = pairs1;
      conj = conj1;
    } else {
      j -= n0 + n1;
      pairs = pairs2;
      conj = conj2;
    }
    const size_t s =
        (size_t)(reverse ? pairs[2 * j] : pairs[2 * j + 1]);
    const size_t d = (size_t)(reverse ? pairs[2 * j + 1] : pairs[2 * j]);
    double re = src[2 * s];
    double im = src[2 * s + 1];
    if (conj)
      im = -im;
    dst[2 * d] = scale * re;
    dst[2 * d + 1] = scale * im;
  }
}

/*******************************************************************************
 * \brief Launch the multi-pair scatter kernel.
 ******************************************************************************/
void fft_gpu_launch_scatter_pairs_multi(
    const double *src, double *dst, const int *pairs0, const size_t n0,
    const bool conj0, const int *pairs1, const size_t n1, const bool conj1,
    const int *pairs2, const size_t n2, const bool conj2, const double scale,
    const bool reverse, offloadStream_t stream) {
  const size_t total = n0 + n1 + n2;
  if (total == 0)
    return;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(total, threadsPerBlock);
  scatter_pairs_multi_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
      src, dst, pairs0, n0, conj0, pairs1, n1, conj1, pairs2, n2, conj2, scale,
      reverse);
}

/*******************************************************************************
 * \brief Scale complex.
 ******************************************************************************/
__global__ void scale_complex(double *data, const double scale,
                              const size_t ngpts) {
  for (size_t igpt = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       igpt < ngpts; igpt += (size_t)gridDim.x * blockDim.x) {
    data[2 * igpt] *= scale;
    data[2 * igpt + 1] *= scale;
  }
}

/*******************************************************************************
 * \brief Launch the scaling kernel.
 ******************************************************************************/
void fft_gpu_launch_scale(double *data, const double scale, const size_t ngpts,
                          offloadStream_t stream) {
  if (ngpts == 0)
    return;
  const unsigned int threadsPerBlock = 1024;
  const unsigned int numBlocks = fft_gpu_grid_dim(ngpts, threadsPerBlock);
  scale_complex<<<numBlocks, threadsPerBlock, 0, stream>>>(data, scale, ngpts);
}

#define FFT_TRANSPOSE_TILE 32

/*******************************************************************************
 * \brief Transpose 2d complex kernel.
 ******************************************************************************/
__global__ void transpose_2d_complex_kernel(
    const double2 *src, double2 *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const double scale) {
  __shared__ double2 tile[FFT_TRANSPOSE_TILE][FFT_TRANSPOSE_TILE + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const long long c =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + tx;
  const long long r =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + ty;
  if (c < number_of_columns && r < number_of_rows)
    tile[ty][tx] = src[r * leading_dimension_src + c];
  __syncthreads();
  const long long c2 =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + ty;
  const long long r2 =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + tx;
  if (r2 < number_of_rows && c2 < number_of_columns) {
    double2 v = tile[tx][ty];
    v.x *= scale;
    v.y *= scale;
    dst[c2 * leading_dimension_dst + r2] = v;
  }
}

/*******************************************************************************
 * \brief Transpose 2d double kernel.
 ******************************************************************************/
__global__ void transpose_2d_double_kernel(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const double scale) {
  __shared__ double tile[FFT_TRANSPOSE_TILE][FFT_TRANSPOSE_TILE + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const long long c =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + tx;
  const long long r =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + ty;
  if (c < number_of_columns && r < number_of_rows)
    tile[ty][tx] = src[r * leading_dimension_src + c];
  __syncthreads();
  const long long c2 =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + ty;
  const long long r2 =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + tx;
  if (r2 < number_of_rows && c2 < number_of_columns)
    dst[c2 * leading_dimension_dst + r2] = scale * tile[tx][ty];
}

/*******************************************************************************
 * \brief Launch the 2D transpose kernel.
 ******************************************************************************/
void fft_gpu_launch_transpose_2d(const double *src, double *dst,
                                 const int number_of_columns,
                                 const int number_of_rows,
                                 const long long leading_dimension_src,
                                 const long long leading_dimension_dst,
                                 const int element_doubles,
                                 offloadStream_t stream) {
  fft_gpu_launch_transpose_2d_scale(
      src, dst, number_of_columns, number_of_rows, leading_dimension_src,
      leading_dimension_dst, element_doubles, 1.0, stream);
}

/*******************************************************************************
 * \brief Launch the 2D transpose kernel with scaling.
 ******************************************************************************/
void fft_gpu_launch_transpose_2d_scale(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const long long leading_dimension_src,
    const long long leading_dimension_dst, const int element_doubles,
    const double scale, offloadStream_t stream) {
  if (number_of_columns <= 0 || number_of_rows <= 0)
    return;
  const dim3 block(FFT_TRANSPOSE_TILE, FFT_TRANSPOSE_TILE);
  const dim3 grid(
      (unsigned int)(((size_t)number_of_columns + FFT_TRANSPOSE_TILE - 1) /
                     FFT_TRANSPOSE_TILE),
      (unsigned int)(((size_t)number_of_rows + FFT_TRANSPOSE_TILE - 1) /
                     FFT_TRANSPOSE_TILE));
  if (element_doubles == 2) {
    transpose_2d_complex_kernel<<<grid, block, 0, stream>>>(
        (const double2 *)src, (double2 *)dst, number_of_columns, number_of_rows,
        leading_dimension_src, leading_dimension_dst, scale);
  } else {
    transpose_2d_double_kernel<<<grid, block, 0, stream>>>(
        src, dst, number_of_columns, number_of_rows, leading_dimension_src,
        leading_dimension_dst, scale);
  }
}

/*******************************************************************************
 * \brief Transpose 2d block kernel.
 ******************************************************************************/
__global__ void transpose_2d_block_kernel(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const int block_size,
    const long long total_columns_src, const long long total_block_src,
    const long long total_columns_dst, const long long total_block_dst,
    const int element_doubles) {
  const size_t total = (size_t)number_of_columns * (size_t)number_of_rows;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const long long c = (long long)(i / (size_t)number_of_rows);
    const long long r = (long long)(i % (size_t)number_of_rows);
    const long long so = (r * total_columns_src + c) * total_block_src;
    const long long doff = (c * total_columns_dst + r) * total_block_dst;
    const long long n = (long long)block_size * element_doubles;
    for (long long k = 0; k < n; k++)
      dst[doff + k] = src[so + k];
  }
}

/*******************************************************************************
 * \brief Launch the blocked 2D transpose kernel.
 ******************************************************************************/
void fft_gpu_launch_transpose_2d_block(
    const double *src, double *dst, const int number_of_columns,
    const int number_of_rows, const int block_size,
    const long long total_columns_src, const long long total_block_src,
    const long long total_columns_dst, const long long total_block_dst,
    const int element_doubles, offloadStream_t stream) {
  if (number_of_columns <= 0 || number_of_rows <= 0 || block_size <= 0)
    return;
  const size_t total = (size_t)number_of_columns * (size_t)number_of_rows;
  const unsigned int threadsPerBlock = 256;
  const unsigned int numBlocks = fft_gpu_grid_dim(total, threadsPerBlock);
  transpose_2d_block_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(
      src, dst, number_of_columns, number_of_rows, block_size,
      total_columns_src, total_block_src, total_columns_dst, total_block_dst,
      element_doubles);
}

/*******************************************************************************
 * \brief Transpose xyz2zyx complex kernel.
 ******************************************************************************/
__global__ void transpose_xyz2zyx_complex_kernel(
    const double2 *src, double2 *dst, const int npts_r, const int npts_c,
    const long long src_r, const long long src_c, const long long src_b,
    const long long dst_r, const long long dst_c, const long long dst_b) {
  __shared__ double2 tile[FFT_TRANSPOSE_TILE][FFT_TRANSPOSE_TILE + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const long long b = blockIdx.z;
  const long long c =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + tx;
  const long long r =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + ty;
  if (c < npts_c && r < npts_r)
    tile[ty][tx] = src[b * src_b + r * src_r + c * src_c];
  __syncthreads();
  const long long c2 =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + ty;
  const long long r2 =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + tx;
  if (r2 < npts_r && c2 < npts_c)
    dst[b * dst_b + c2 * dst_c + r2 * dst_r] = tile[tx][ty];
}

/*******************************************************************************
 * \brief Transpose xyz2zyx double kernel.
 ******************************************************************************/
__global__ void transpose_xyz2zyx_double_kernel(
    const double *src, double *dst, const int npts_r, const int npts_c,
    const long long src_r, const long long src_c, const long long src_b,
    const long long dst_r, const long long dst_c, const long long dst_b) {
  __shared__ double tile[FFT_TRANSPOSE_TILE][FFT_TRANSPOSE_TILE + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const long long b = blockIdx.z;
  const long long c =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + tx;
  const long long r =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + ty;
  if (c < npts_c && r < npts_r)
    tile[ty][tx] = src[b * src_b + r * src_r + c * src_c];
  __syncthreads();
  const long long c2 =
      (long long)blockIdx.x * FFT_TRANSPOSE_TILE + ty;
  const long long r2 =
      (long long)blockIdx.y * FFT_TRANSPOSE_TILE + tx;
  if (r2 < npts_r && c2 < npts_c)
    dst[b * dst_b + c2 * dst_c + r2 * dst_r] = tile[tx][ty];
}

/*******************************************************************************
 * \brief Launch the xyz-to-zyx transpose kernel.
 ******************************************************************************/
void fft_gpu_launch_transpose_xyz2zyx(
    const double *src, double *dst, const int npts_0, const int npts_1,
    const int npts_2, const long long local_dim_1, const long long local_dim_2,
    const long long local_dim_transposed_0,
    const long long local_dim_transposed_2, const int element_doubles,
    offloadStream_t stream) {
  if (npts_0 <= 0 || npts_1 <= 0 || npts_2 <= 0)
    return;
  const dim3 block(FFT_TRANSPOSE_TILE, FFT_TRANSPOSE_TILE);
  const dim3 grid(
      (unsigned int)(((size_t)npts_2 + FFT_TRANSPOSE_TILE - 1) /
                     FFT_TRANSPOSE_TILE),
      (unsigned int)(((size_t)npts_0 + FFT_TRANSPOSE_TILE - 1) /
                     FFT_TRANSPOSE_TILE),
      npts_1);
  const long long src_r = local_dim_1 * local_dim_2;
  const long long src_c = 1;
  const long long src_b = local_dim_2;
  const long long dst_r = 1;
  const long long dst_c = local_dim_transposed_0 * local_dim_transposed_2;
  const long long dst_b = local_dim_transposed_2;
  if (element_doubles == 2) {
    transpose_xyz2zyx_complex_kernel<<<grid, block, 0, stream>>>(
        (const double2 *)src, (double2 *)dst, npts_0, npts_2, src_r, src_c,
        src_b, dst_r, dst_c, dst_b);
  } else {
    transpose_xyz2zyx_double_kernel<<<grid, block, 0, stream>>>(
        src, dst, npts_0, npts_2, src_r, src_c, src_b, dst_r, dst_c, dst_b);
  }
}

#endif // defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)

// EOF
