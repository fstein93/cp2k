/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

/*
 * Shared helpers of the distributed GPU FFT backends (cuFFTMp and
 * rocFFTMp): the pencil block distribution, the packing between the
 * FFTW-style host layout and the contiguous staging layout expected by the
 * backends, the device gather/scatter index maps, and the local buffer
 * size computation.
 */

#include "fft_gpu_mpi_common.h"

#include <string.h>

/*******************************************************************************
 * \brief Partition n elements over P ranks.
 ******************************************************************************/
void fft_gpu_mpi_block_dist(const int n, const int P, const int proc,
                            int *start, int *length,
                            const bool even_distribution) {
  if (even_distribution) {
    const int base = n / P;
    const int rem = n % P;
    const int s = proc * base + (proc < rem ? proc : rem);
    *length = base + (proc < rem ? 1 : 0);
    *start = (*length == 0) ? 0 : s;
  } else {
    const int block = (n + P - 1) / P;
    int s = proc * block;
    if (s > n)
      s = n;
    int e = s + block;
    if (e > n)
      e = n;
    *length = e - s;
    *start = (*length == 0) ? 0 : s;
  }
}

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 0 distributed).
 ******************************************************************************/
void fft_gpu_mpi_pack_dim0(char *restrict ro, const char *restrict host,
                           const int l0, const int n1, const int seg,
                           const int host_last, const int H, const bool dim3,
                           const size_t esize, const int b,
                           const bool to_ro) {
  for (int i0 = 0; i0 < l0; i0++) {
    for (int i1 = 0; i1 < n1; i1++) {
      if (dim3) {
        for (int k = 0; k < seg; k++) {
          const size_t roff = ((size_t)i0 * n1 + i1) * seg + k;
          const size_t hoff = ((size_t)i0 * n1 + i1) * host_last + k;
          if (to_ro)
            memcpy(ro + roff * esize, host + hoff * esize, esize);
          else
            memcpy((char *)host + hoff * esize, ro + roff * esize, esize);
        }
      } else {
        const size_t roff = (size_t)i0 * n1 + i1;
        const size_t hoff = (size_t)b + ((size_t)i0 * host_last + i1) * H;
        if (to_ro)
          memcpy(ro + roff * esize, host + hoff * esize, esize);
        else
          memcpy((char *)host + hoff * esize, ro + roff * esize, esize);
      }
    }
  }
}

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 1 distributed).
 ******************************************************************************/
void fft_gpu_mpi_pack_dim1(char *restrict ro, const char *restrict host,
                           const int n0, const int l1, const int seg,
                           const int host_last, const int H, const bool dim3,
                           const bool fast_layout, const size_t esize,
                           const int b, const bool to_ro) {
  for (int i0 = 0; i0 < n0; i0++) {
    for (int i1 = 0; i1 < l1; i1++) {
      if (dim3) {
        for (int k = 0; k < seg; k++) {
          const size_t roff =
              fast_layout ? ((size_t)i0 * seg + k) * l1 + i1
                          : ((size_t)i0 * l1 + i1) * seg + k;
          const size_t hoff = ((size_t)i1 * n0 + i0) * host_last + k;
          if (to_ro)
            memcpy(ro + roff * esize, host + hoff * esize, esize);
          else
            memcpy((char *)host + hoff * esize, ro + roff * esize, esize);
        }
      } else {
        const size_t roff = (size_t)i0 * l1 + i1;
        const size_t hoff = (size_t)b + ((size_t)i1 * n0 + i0) * H;
        if (to_ro)
          memcpy(ro + roff * esize, host + hoff * esize, esize);
        else
          memcpy((char *)host + hoff * esize, ro + roff * esize, esize);
      }
    }
  }
}

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 0 distributed
 *        2D transforms.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim0(int *map, const int l0, const int n1,
                                const int seg, const int host_last,
                                const int b, const int H, const bool dim3) {
  for (int i0 = 0; i0 < l0; i0++)
    for (int i1 = 0; i1 < n1; i1++)
      for (int k = 0; k < seg; k++) {
        const size_t ridx = ((size_t)i0 * n1 + i1) * seg + k;
        if (dim3)
          map[ridx] = (int)(((size_t)i0 * n1 + i1) * host_last + k);
        else
          map[ridx] = b + (int)(((size_t)i0 * host_last + i1) * H);
      }
}

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 1 distributed
 *        2D transforms.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim1(int *map, const int n0, const int l1,
                                const int seg, const int host_last,
                                const int b, const int H, const bool dim3) {
  for (int i0 = 0; i0 < n0; i0++)
    for (int i1 = 0; i1 < l1; i1++)
      for (int k = 0; k < seg; k++) {
        const size_t ridx = ((size_t)i0 * l1 + i1) * seg + k;
        if (dim3)
          map[ridx] = (int)(((size_t)i1 * n0 + i0) * host_last + k);
        else
          map[ridx] = b + (int)(((size_t)i1 * n0 + i0) * H);
      }
}

/*******************************************************************************
 * \brief Size of the local buffer of a distributed FFT.
 ******************************************************************************/
int fft_gpu_mpi_distributed_size(const int rank, const int npts_global[3],
                                 const int number_of_ffts, const bool r2c,
                                 const int local0, const int local1) {
  size_t in_elems, out_elems;
  if (rank == 3) {
    const int n2c = npts_global[2] / 2 + 1;
    if (r2c) {
      in_elems = (size_t)local0 * npts_global[1] * n2c;
      out_elems = (size_t)npts_global[0] * local1 * n2c;
    } else {
      in_elems = (size_t)local0 * npts_global[1] * npts_global[2];
      out_elems = (size_t)npts_global[0] * local1 * npts_global[2];
    }
  } else {
    if (r2c) {
      in_elems = (size_t)local0 * (npts_global[1] / 2 + 1);
      out_elems = (size_t)npts_global[0] * local1;
    } else {
      in_elems = (size_t)local0 * npts_global[1];
      out_elems = (size_t)npts_global[0] * local1;
    }
  }
  const size_t per_fft = (in_elems > out_elems) ? in_elems : out_elems;
  return (int)((size_t)number_of_ffts * per_fft);
}
