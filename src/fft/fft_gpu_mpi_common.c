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
#include "fft_gpu_mpi.h"

#include "../base/cp_assert.h"
#include "../offload/offload_library.h"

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
void fft_gpu_mpi_pack_dim0(const fft_gpu_mpi_pack_dim0_params *params) {

  for (int i0 = 0; i0 < params->l0; i0++) {
    for (int i1 = 0; i1 < params->n1; i1++) {
      if (params->dim3) {
        for (int k = 0; k < params->seg; k++) {
          const size_t roff = ((size_t)i0 * params->n1 + i1) * params->seg + k;
          const size_t hoff =
              ((size_t)i0 * params->n1 + i1) * params->host_last + k;
          if (params->to_ro)
            memcpy(params->ro + roff * params->esize,
                   params->host + hoff * params->esize, params->esize);
          else
            memcpy((char *)params->host + hoff * params->esize,
                   params->ro + roff * params->esize, params->esize);
        }
      } else {
        const size_t roff = (size_t)i0 * params->n1 + i1;
        const size_t hoff = (size_t)params->b +
                            ((size_t)i0 * params->host_last + i1) * params->H;
        if (params->to_ro)
          memcpy(params->ro + roff * params->esize,
                 params->host + hoff * params->esize, params->esize);
        else
          memcpy((char *)params->host + hoff * params->esize,
                 params->ro + roff * params->esize, params->esize);
      }
    }
  }
}

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 1 distributed).
 ******************************************************************************/
void fft_gpu_mpi_pack_dim1(const fft_gpu_mpi_pack_dim1_params *params) {

  for (int i0 = 0; i0 < params->n0; i0++) {
    for (int i1 = 0; i1 < params->l1; i1++) {
      if (params->dim3) {
        for (int k = 0; k < params->seg; k++) {
          size_t roff;
          if (params->fast_layout) {
            roff = ((size_t)i0 * params->seg + k) * params->l1 + i1;
          } else {
            roff = ((size_t)i0 * params->l1 + i1) * params->seg + k;
          }
          const size_t hoff =
              ((size_t)i1 * params->n0 + i0) * params->host_last + k;
          if (params->to_ro)
            memcpy(params->ro + roff * params->esize,
                   params->host + hoff * params->esize, params->esize);
          else
            memcpy((char *)params->host + hoff * params->esize,
                   params->ro + roff * params->esize, params->esize);
        }
      } else {
        const size_t roff = (size_t)i0 * params->l1 + i1;
        const size_t hoff =
            (size_t)params->b + ((size_t)i1 * params->n0 + i0) * params->H;
        if (params->to_ro)
          memcpy(params->ro + roff * params->esize,
                 params->host + hoff * params->esize, params->esize);
        else
          memcpy((char *)params->host + hoff * params->esize,
                 params->ro + roff * params->esize, params->esize);
      }
    }
  }
}

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 0 distributed
 *        2D transforms.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim0(int *map, const int l0, const int n1,
                                const int seg, const int host_last, const int b,
                                const int H, const bool dim3) {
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
                                const int seg, const int host_last, const int b,
                                const int H, const bool dim3) {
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

/*******************************************************************************
 * \brief Ensure a reusable pinned host staging buffer has at least the
 *        given size in bytes.
 ******************************************************************************/
void fft_gpu_mpi_ensure_host_buffer(char **buffer, size_t *buffer_bytes,
                                    const size_t bytes) {
  if (*buffer_bytes >= bytes)
    return;
  if (*buffer != NULL)
    offload_host_free(*buffer);
  void *pinned = NULL;
  if (offload_get_chosen_device() >= 0)
    offload_activate_chosen_device();
  offload_host_malloc(&pinned, bytes);
  *buffer = (char *)pinned;
  cp_assert(*buffer != NULL);
  *buffer_bytes = bytes;
}

/*******************************************************************************
 * \brief Look up a plan cache entry, evicting the oldest entry on a miss.
 ******************************************************************************/
bool fft_gpu_mpi_plan_cache_probe(fft_gpu_mpi_plan_cache *cache) {
  if (cache->last != NULL && cache->matches(cache->last, cache->ctx)) {
    return true;
  }
  for (int i = 0; i < cache->capacity; i++) {
    const void *entry = cache->entries + (size_t)i * cache->entry_size;
    if (cache->matches(entry, cache->ctx)) {
      return true;
    }
  }
  return false;
}

void *fft_gpu_mpi_plan_cache_lookup(fft_gpu_mpi_plan_cache *cache) {
  if (cache->last != NULL && cache->matches(cache->last, cache->ctx)) {
    return cache->last;
  }
  for (int i = 0; i < cache->capacity; i++) {
    void *entry = cache->entries + (size_t)i * cache->entry_size;
    if (cache->matches(entry, cache->ctx)) {
      cache->last = entry;
      return entry;
    }
  }
  void *victim = cache->entries + (size_t)cache->oldest * cache->entry_size;
  cache->oldest = (cache->oldest + 1) % cache->capacity;
  cache->destroy(victim, cache->ctx);
  memset(victim, 0, cache->entry_size);
  cache->last = victim;
  return victim;
}

/*******************************************************************************
 * \brief Reset a plan cache without releasing its entries.
 ******************************************************************************/
void fft_gpu_mpi_plan_cache_reset(fft_gpu_mpi_plan_cache *cache) {
  memset(cache->entries, 0, (size_t)cache->capacity * cache->entry_size);
  cache->oldest = 0;
  cache->last = NULL;
}

/*******************************************************************************
 * \brief Release all entries of a plan cache and reset it.
 ******************************************************************************/
void fft_gpu_mpi_plan_cache_clear(fft_gpu_mpi_plan_cache *cache) {
  for (int i = 0; i < cache->capacity; i++) {
    void *entry = cache->entries + (size_t)i * cache->entry_size;
    cache->destroy(entry, cache->ctx);
  }
  fft_gpu_mpi_plan_cache_reset(cache);
}

/* Stubs so that the shared drivers can reference the distributed GPU FFT
 * dispatch targets in builds that do not enable a distributed GPU FFT
 * backend (or do not enable MPI parallelism).  They are never called in
 * that case.  Whenever a backend is compiled in, the implementations in
 * fft_gpu_mpi.c and fft_lib_cufftmp_mpi.c provide these symbols, so the
 * stubs must not be compiled then. */
#if !__FFT_GPU_MPI_BACKEND || !defined(__parallel)

/*******************************************************************************
 * \brief Initialize the distributed GPU FFT backend.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_init_lib(void) { return 1; }
/*******************************************************************************
 * \brief Finalize the distributed GPU FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {}

/*******************************************************************************
 * \brief Register a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_distributed(const bool direction,
                                         const int npts_global[2],
                                         const int number_of_ffts,
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_r2c_distributed(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double *restrict grid_in,
    double complex *restrict grid_out) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_c2r_distributed(const int npts_global[2],
                                             const int number_of_ffts,
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_distributed(const bool direction,
                                         const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_r2c_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double *restrict grid_in, double complex *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_c2r_distributed(const int npts_global[3],
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction, const int npts_global[2],
                                const int number_of_ffts,
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction, const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed_device(const bool direction,
                                       const int npts_global[3],
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream) {
  (void)direction;
  (void)npts_global;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  (void)npts_global;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  (void)npts_global;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out, void *stream) {
  (void)direction;
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 2D C2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes(const int npts_global[2],
                                     const int number_of_ffts,
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)local_n0;
  (void)local_n0_start;
  (void)local_n1;
  (void)local_n1_start;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
  return -1;
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 2D R2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes_r2c(const int npts_global[2],
                                         const int number_of_ffts,
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return fft_gpu_mpi_2d_distributed_sizes(npts_global, number_of_ffts, comm,
                                          local_n0, local_n0_start, local_n1,
                                          local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D C2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start) {
  (void)npts_global;
  (void)comm;
  (void)local_n0;
  (void)local_n0_start;
  (void)local_n1;
  (void)local_n1_start;
  cp_assert(0 && "Distributed GPU FFT backend not compiled in.");
  return -1;
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D R2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return fft_gpu_mpi_3d_distributed_sizes(
      npts_global, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

#endif /* !__FFT_GPU_MPI_BACKEND || !__parallel */
