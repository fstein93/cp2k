/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

/* Standalone microbenchmark comparing the scalar and tiled 2D transpose.
 *
 * Build (outside the CP2K CMake):
 *   nvcc -O3 -arch=native fft_gpu_transpose_benchmark.cu -o transpose_bench
 * Run:
 *   ./transpose_bench
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#if defined(_OMP_H)
#error "OpenMP should not be used in .cu files to accommodate HIP."
#endif

/* ---- Old scalar kernel (the implementation before tiling) ---------------- */
__global__ void transpose_2d_scalar_complex(const double *src, double *dst,
                                            const int cols, const int rows,
                                            const long long ldc,
                                            const long long ldd,
                                            const double scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = cols * rows;
  if (i < total) {
    const int c = i / rows;
    const int r = i % rows;
    const long long so = ((long long)r * ldc + c) * 2;
    const long long doff = ((long long)c * ldd + r) * 2;
    dst[doff] = scale * src[so];
    dst[doff + 1] = scale * src[so + 1];
  }
}

__global__ void transpose_2d_scalar_double(const double *src, double *dst,
                                           const int cols, const int rows,
                                           const long long ldc,
                                           const long long ldd,
                                           const double scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = cols * rows;
  if (i < total) {
    const int c = i / rows;
    const int r = i % rows;
    dst[(long long)c * ldd + r] = scale * src[(long long)r * ldc + c];
  }
}

/* ---- New tiled kernels --------------------------------------------------- */
#define TILE 32

__global__ void transpose_2d_tiled_complex(const double2 *src, double2 *dst,
                                           const int cols, const int rows,
                                           const long long ldc,
                                           const long long ldd,
                                           const double scale) {
  __shared__ double2 tile[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int c = blockIdx.x * TILE + tx;
  const int r = blockIdx.y * TILE + ty;
  if (c < cols && r < rows)
    tile[ty][tx] = src[(long long)r * ldc + c];
  __syncthreads();
  const int c2 = blockIdx.x * TILE + ty;
  const int r2 = blockIdx.y * TILE + tx;
  if (r2 < rows && c2 < cols) {
    double2 v = tile[tx][ty];
    v.x *= scale;
    v.y *= scale;
    dst[(long long)c2 * ldd + r2] = v;
  }
}

__global__ void transpose_2d_tiled_double(const double *src, double *dst,
                                          const int cols, const int rows,
                                          const long long ldc,
                                          const long long ldd,
                                          const double scale) {
  __shared__ double tile[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int c = blockIdx.x * TILE + tx;
  const int r = blockIdx.y * TILE + ty;
  if (c < cols && r < rows)
    tile[ty][tx] = src[(long long)r * ldc + c];
  __syncthreads();
  const int c2 = blockIdx.x * TILE + ty;
  const int r2 = blockIdx.y * TILE + tx;
  if (r2 < rows && c2 < cols)
    dst[(long long)c2 * ldd + r2] = scale * tile[tx][ty];
}

static void run_scalar(const double *src, double *dst, int cols, int rows,
                       long long ldc, long long ldd, double scale,
                       int complex_data) {
  const int total = cols * rows;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  if (complex_data)
    transpose_2d_scalar_complex<<<blocks, threads>>>(src, dst, cols, rows, ldc,
                                                     ldd, scale);
  else
    transpose_2d_scalar_double<<<blocks, threads>>>(src, dst, cols, rows, ldc,
                                                    ldd, scale);
}

static void run_tiled(const double *src, double *dst, int cols, int rows,
                      long long ldc, long long ldd, double scale,
                      int complex_data) {
  const dim3 block(TILE, TILE);
  const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
  if (complex_data)
    transpose_2d_tiled_complex<<<grid, block>>>(
        (const double2 *)src, (double2 *)dst, cols, rows, ldc, ldd, scale);
  else
    transpose_2d_tiled_double<<<grid, block>>>(src, dst, cols, rows, ldc, ldd,
                                               scale);
}

static void check(const char *name, int cols, int rows, long long ldc,
                  long long ldd, int complex_data) {
  const size_t n = (size_t)2048 * 2048;
  double *a, *b, *c;
  cudaMalloc(&a, n * sizeof(double));
  cudaMalloc(&b, n * sizeof(double));
  cudaMalloc(&c, n * sizeof(double));
  double *h = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++)
    h[i] = (double)((i % 1000) + 1);
  cudaMemcpy(a, h, n * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemset(b, 0, n * sizeof(double));
  cudaMemset(c, 0, n * sizeof(double));
  run_scalar(a, b, cols, rows, ldc, ldd, 1.0, complex_data);
  run_tiled(a, c, cols, rows, ldc, ldd, 1.0, complex_data);
  cudaDeviceSynchronize();
  double *hb = (double *)malloc(n * sizeof(double));
  double *hc = (double *)malloc(n * sizeof(double));
  cudaMemcpy(hb, b, n * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hc, c, n * sizeof(double), cudaMemcpyDeviceToHost);
  double maxdiff = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = fabs(hb[i] - hc[i]);
    if (d > maxdiff)
      maxdiff = d;
  }
  printf("check %-22s cols=%d rows=%d ldc=%lld ldd=%lld  maxdiff=%g\n", name,
         cols, rows, ldc, ldd, maxdiff);
  free(h);
  free(hb);
  free(hc);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
}

static void bench(const char *name, int cols, int rows, long long ldc,
                  long long ldd, int complex_data, int iters) {
  const int ed = complex_data ? 2 : 1;
  const size_t elems_src = ((size_t)(rows - 1) * ldc + cols) * ed;
  const size_t elems_dst = ((size_t)(cols - 1) * ldd + rows) * ed;
  const size_t bytes =
      (elems_src > elems_dst ? elems_src : elems_dst) * sizeof(double);
  double *a, *b;
  cudaMalloc(&a, bytes);
  cudaMalloc(&b, bytes);
  cudaMemset(a, 1, bytes);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);

  run_scalar(a, b, cols, rows, ldc, ldd, 1.0, complex_data);
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int i = 0; i < iters; i++)
    run_scalar(a, b, cols, rows, ldc, ldd, 1.0, complex_data);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms_scalar;
  cudaEventElapsedTime(&ms_scalar, e0, e1);
  ms_scalar /= iters;

  run_tiled(a, b, cols, rows, ldc, ldd, 1.0, complex_data);
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int i = 0; i < iters; i++)
    run_tiled(a, b, cols, rows, ldc, ldd, 1.0, complex_data);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms_tiled;
  cudaEventElapsedTime(&ms_tiled, e0, e1);
  ms_tiled /= iters;

  printf("%-22s %s cols=%-6d rows=%-7d  scalar %8.3f ms   tiled %8.3f ms   "
         "speedup %5.2fx\n",
         name, complex_data ? "C" : "D", cols, rows, ms_scalar, ms_tiled,
         ms_scalar / ms_tiled);
  cudaFree(a);
  cudaFree(b);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
}

/* ---- transpose_xyz2zyx: old scalar and new tiled ------------------------- */
__global__ void xyz2zyx_scalar_complex(const double *src, double *dst, int n0,
                                       int n1, int n2, long long ld1,
                                       long long ld2, long long ldt0,
                                       long long ldt2) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)n0 * n1 * n2;
  if (i < total) {
    const int y = i / ((long long)n2 * n0);
    const int rem = i % (n2 * n0);
    const int c = rem / n0;
    const int r = rem % n0;
    const long long so =
        ((long long)y * ld2 + (long long)r * ld1 * ld2 + c) * 2;
    const long long doff =
        ((long long)y * ldt2 + (long long)c * ldt0 * ldt2 + r) * 2;
    dst[doff] = src[so];
    dst[doff + 1] = src[so + 1];
  }
}

__global__ void xyz2zyx_scalar_double(const double *src, double *dst, int n0,
                                      int n1, int n2, long long ld1,
                                      long long ld2, long long ldt0,
                                      long long ldt2) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)n0 * n1 * n2;
  if (i < total) {
    const int y = i / ((long long)n2 * n0);
    const int rem = i % (n2 * n0);
    const int c = rem / n0;
    const int r = rem % n0;
    dst[(long long)y * ldt2 + (long long)c * ldt0 * ldt2 + r] =
        src[(long long)y * ld2 + (long long)r * ld1 * ld2 + c];
  }
}

__global__ void xyz2zyx_tiled_complex(const double2 *src, double2 *dst, int nR,
                                      int nC, long long src_r, long long src_b,
                                      long long dst_c, long long dst_b) {
  __shared__ double2 tile[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const long long b = blockIdx.z;
  const int c = blockIdx.x * TILE + tx;
  const int r = blockIdx.y * TILE + ty;
  if (c < nC && r < nR)
    tile[ty][tx] = src[b * src_b + (long long)r * src_r + c];
  __syncthreads();
  const int c2 = blockIdx.x * TILE + ty;
  const int r2 = blockIdx.y * TILE + tx;
  if (r2 < nR && c2 < nC)
    dst[b * dst_b + (long long)c2 * dst_c + r2] = tile[tx][ty];
}

__global__ void xyz2zyx_tiled_double(const double *src, double *dst, int nR,
                                     int nC, long long src_r, long long src_b,
                                     long long dst_c, long long dst_b) {
  __shared__ double tile[TILE][TILE + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const long long b = blockIdx.z;
  const int c = blockIdx.x * TILE + tx;
  const int r = blockIdx.y * TILE + ty;
  if (c < nC && r < nR)
    tile[ty][tx] = src[b * src_b + (long long)r * src_r + c];
  __syncthreads();
  const int c2 = blockIdx.x * TILE + ty;
  const int r2 = blockIdx.y * TILE + tx;
  if (r2 < nR && c2 < nC)
    dst[b * dst_b + (long long)c2 * dst_c + r2] = tile[tx][ty];
}

static void run_xyz_scalar(const double *src, double *dst, int n0, int n1,
                           int n2, long long ld1, long long ld2, long long ldt0,
                           long long ldt2, int cplx) {
  const long long total = (long long)n0 * n1 * n2;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  if (cplx)
    xyz2zyx_scalar_complex<<<(int)blocks, threads>>>(src, dst, n0, n1, n2, ld1,
                                                     ld2, ldt0, ldt2);
  else
    xyz2zyx_scalar_double<<<(int)blocks, threads>>>(src, dst, n0, n1, n2, ld1,
                                                    ld2, ldt0, ldt2);
}

static void run_xyz_tiled(const double *src, double *dst, int n0, int n1,
                          int n2, long long ld1, long long ld2, long long ldt0,
                          long long ldt2, int cplx) {
  const dim3 block(TILE, TILE);
  const dim3 grid((n2 + TILE - 1) / TILE, (n0 + TILE - 1) / TILE, n1);
  const long long src_r = ld1 * ld2, src_b = ld2;
  const long long dst_c = ldt0 * ldt2, dst_b = ldt2;
  if (cplx)
    xyz2zyx_tiled_complex<<<grid, block>>>((const double2 *)src, (double2 *)dst,
                                           n0, n2, src_r, src_b, dst_c, dst_b);
  else
    xyz2zyx_tiled_double<<<grid, block>>>(src, dst, n0, n2, src_r, src_b, dst_c,
                                          dst_b);
}

static void check_xyz(int n0, int n1, int n2, long long ld1, long long ld2,
                      long long ldt0, long long ldt2, int cplx) {
  const int ed = cplx ? 2 : 1;
  const size_t src_e =
      ((size_t)(n1 - 1) * ld2 + (size_t)(n0 - 1) * ld1 * ld2 + n2) * ed;
  const size_t dst_e =
      ((size_t)(n1 - 1) * ldt2 + (size_t)(n2 - 1) * ldt0 * ldt2 + n0) * ed;
  const size_t n = src_e > dst_e ? src_e : dst_e;
  double *a, *b, *c;
  cudaMalloc(&a, n * sizeof(double));
  cudaMalloc(&b, n * sizeof(double));
  cudaMalloc(&c, n * sizeof(double));
  double *h = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++)
    h[i] = (double)((i % 999) + 1);
  cudaMemcpy(a, h, n * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemset(b, 0, n * sizeof(double));
  cudaMemset(c, 0, n * sizeof(double));
  run_xyz_scalar(a, b, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  run_xyz_tiled(a, c, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  cudaDeviceSynchronize();
  double *hb = (double *)malloc(n * sizeof(double));
  double *hc = (double *)malloc(n * sizeof(double));
  cudaMemcpy(hb, b, n * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hc, c, n * sizeof(double), cudaMemcpyDeviceToHost);
  double md = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = fabs(hb[i] - hc[i]);
    if (d > md)
      md = d;
  }
  printf("check xyz2zyx %-6s n=(%d,%d,%d) ld1=%lld ld2=%lld ldt0=%lld "
         "ldt2=%lld maxdiff=%g\n",
         cplx ? "C" : "D", n0, n1, n2, ld1, ld2, ldt0, ldt2, md);
  free(h);
  free(hb);
  free(hc);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
}

static void bench_xyz(const char *name, int n0, int n1, int n2, long long ld1,
                      long long ld2, long long ldt0, long long ldt2, int cplx,
                      int iters) {
  const int ed = cplx ? 2 : 1;
  const size_t src_e =
      ((size_t)(n1 - 1) * ld2 + (size_t)(n0 - 1) * ld1 * ld2 + n2) * ed;
  const size_t dst_e =
      ((size_t)(n1 - 1) * ldt2 + (size_t)(n2 - 1) * ldt0 * ldt2 + n0) * ed;
  const size_t elems = src_e > dst_e ? src_e : dst_e;
  double *a, *b;
  cudaMalloc(&a, elems * sizeof(double));
  cudaMalloc(&b, elems * sizeof(double));
  cudaMemset(a, 1, elems * sizeof(double));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  run_xyz_scalar(a, b, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int i = 0; i < iters; i++)
    run_xyz_scalar(a, b, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float m0;
  cudaEventElapsedTime(&m0, e0, e1);
  m0 /= iters;
  run_xyz_tiled(a, b, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int i = 0; i < iters; i++)
    run_xyz_tiled(a, b, n0, n1, n2, ld1, ld2, ldt0, ldt2, cplx);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float m1;
  cudaEventElapsedTime(&m1, e0, e1);
  m1 /= iters;
  printf("%-22s %s n=(%d,%d,%d)  scalar %8.3f ms   tiled %8.3f ms   speedup "
         "%5.2fx\n",
         name, cplx ? "C" : "D", n0, n1, n2, m0, m1, m0 / m1);
  cudaFree(a);
  cudaFree(b);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
}

int main(void) {
  cudaFree(0);
  check("small complex", 128, 96, 128, 96, 1);
  check("small double", 128, 96, 128, 96, 0);
  check("padded complex", 128, 96, 128, 98, 1);

  /* Representative CP2K shapes. */
  bench("square", 1024, 1024, 1024, 1024, 1, 50);
  bench("padded-r2c", 512, 512, 512, 514, 1, 50);
  bench("tall", 400, 32000, 400, 32000, 1, 20);
  bench("real-square", 2048, 2048, 2048, 2048, 0, 50);
  bench("real-tall", 400, 32000, 400, 32000, 0, 20);

  check_xyz(64, 32, 48, 64, 48, 64, 64, 1);
  check_xyz(64, 32, 48, 64, 48, 64, 64, 0);
  bench_xyz("xyz slab", 256, 256, 64, 256, 64, 256, 256, 1, 50);
  bench_xyz("xyz slab", 400, 200, 100, 400, 100, 400, 400, 1, 30);
  bench_xyz("xyz slab", 256, 256, 64, 256, 64, 256, 256, 0, 50);
  return 0;
}
