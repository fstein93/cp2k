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
#include "../offload/offload_runtime.h"

#include <limits.h>
#include <string.h>

/*******************************************************************************
 * \brief Initialize a reentrant OpenMP lock.
 ******************************************************************************/
void fft_gpu_mpi_lock_init(fft_gpu_mpi_lock *lock) {
  if (lock->initialized)
    return;
  omp_init_lock(&lock->lock);
  omp_init_lock(&lock->meta);
  lock->owner = -1;
  lock->depth = 0;
  lock->initialized = true;
}

/*******************************************************************************
 * \brief Acquire a reentrant OpenMP lock.
 ******************************************************************************/
void fft_gpu_mpi_lock_acquire(fft_gpu_mpi_lock *lock) {
  cp_assert(lock->initialized);
  const int tid = omp_get_thread_num();
  omp_set_lock(&lock->meta);
  if (lock->owner == tid) {
    lock->depth++;
    omp_unset_lock(&lock->meta);
    return;
  }
  omp_unset_lock(&lock->meta);
  omp_set_lock(&lock->lock);
  omp_set_lock(&lock->meta);
  lock->owner = tid;
  lock->depth = 1;
  omp_unset_lock(&lock->meta);
}

/*******************************************************************************
 * \brief Release a reentrant OpenMP lock.
 ******************************************************************************/
void fft_gpu_mpi_lock_release(fft_gpu_mpi_lock *lock) {
  cp_assert(lock->initialized);
  const int tid = omp_get_thread_num();
  omp_set_lock(&lock->meta);
  cp_assert(lock->owner == tid && lock->depth > 0);
  lock->depth--;
  const bool last = (lock->depth == 0);
  if (last)
    lock->owner = -1;
  omp_unset_lock(&lock->meta);
  if (last)
    omp_unset_lock(&lock->lock);
}

/*******************************************************************************
 * \brief Destroy a reentrant OpenMP lock.  It must be unlocked.
 ******************************************************************************/
void fft_gpu_mpi_lock_destroy(fft_gpu_mpi_lock *lock) {
  if (!lock->initialized)
    return;
  cp_assert(lock->owner == -1 && lock->depth == 0);
  omp_destroy_lock(&lock->lock);
  omp_destroy_lock(&lock->meta);
  lock->initialized = false;
}

/*******************************************************************************
 * \brief Partition n elements over P ranks.
 ******************************************************************************/
void fft_gpu_mpi_block_dist(const int n, const int P, const int proc,
                            int *start, int *length,
                            const bool even_distribution) {
  cp_assert(n >= 0 && P > 0 && proc >= 0 && proc < P);
  if (even_distribution) {
    const int base = n / P;
    const int rem = n % P;
    const int s = proc * base + (proc < rem ? proc : rem);
    *length = base + (proc < rem ? 1 : 0);
    *start = (*length == 0) ? 0 : s;
  } else {
    /* Compute the ceiling without n + P - 1, which can overflow int. */
    const int block = n / P + (n % P != 0);
    int s = proc * block;
    if (s > n)
      s = n;
    int e = s + block;
    if (e > n)
      e = n;
    *length = e - s;
    *start = (*length == 0) ? 0 : s;
  }
  cp_assert(*start >= 0 && *length >= 0 && *start <= n &&
            *length <= n - *start);
}

/*******************************************************************************
 * \brief Convert a gather/scatter map offset to the backend kernel's int type.
 ******************************************************************************/
static inline int fft_gpu_mpi_checked_map_index(const size_t value) {
  cp_assert(value <= (size_t)INT_MAX &&
            "FFT distributed index map offset exceeds int range");
  return (int)value;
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
  cp_assert(map != NULL && l0 >= 0 && n1 >= 0 && seg >= 0 && host_last >= 0 &&
            H >= 0);
  for (int i0 = 0; i0 < l0; i0++)
    for (int i1 = 0; i1 < n1; i1++)
      for (int k = 0; k < seg; k++) {
        const size_t ridx = ((size_t)i0 * n1 + i1) * seg + k;
        const size_t host_idx =
            dim3 ? ((size_t)i0 * n1 + i1) * host_last + k
                 : (size_t)b + ((size_t)i0 * host_last + i1) * (size_t)H;
        map[ridx] = fft_gpu_mpi_checked_map_index(host_idx);
      }
}

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 1 distributed
 *        2D transforms.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim1(int *map, const int n0, const int l1,
                                const int seg, const int host_last, const int b,
                                const int H, const bool dim3) {
  cp_assert(map != NULL && n0 >= 0 && l1 >= 0 && seg >= 0 && host_last >= 0 &&
            H >= 0);
  for (int i0 = 0; i0 < n0; i0++)
    for (int i1 = 0; i1 < l1; i1++)
      for (int k = 0; k < seg; k++) {
        const size_t ridx = ((size_t)i0 * l1 + i1) * seg + k;
        const size_t host_idx =
            dim3 ? ((size_t)i1 * n0 + i0) * host_last + k
                 : (size_t)b + ((size_t)i1 * n0 + i0) * (size_t)H;
        map[ridx] = fft_gpu_mpi_checked_map_index(host_idx);
      }
}

/*******************************************************************************
 * \brief Size of the local buffer of a distributed FFT.
 ******************************************************************************/
size_t fft_gpu_mpi_distributed_size(const int rank, const int npts_global[3],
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
  return (size_t)number_of_ffts * per_fft;
}

/*******************************************************************************
 * \brief Ensure a reusable pinned host staging buffer has at least the
 *        given size in bytes.
 ******************************************************************************/
void fft_gpu_mpi_compute_layout(const int npts_global[3], const int type,
                                const bool direction, const int P,
                                const int proc, const bool even_distribution,
                                fft_gpu_mpi_layout *layout) {
  const int rank = (npts_global[2] > 0) ? 3 : 2;
  layout->rank = rank;

  int local0_start = 0, local0 = 0, local1_start = 0, local1 = 0;
  fft_gpu_mpi_block_dist(npts_global[0], P, proc, &local0_start, &local0,
                         even_distribution);

  size_t in_elems = 0, out_elems = 0;
  if (rank == 3) {
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    fft_gpu_mpi_block_dist(n1, P, proc, &local1_start, &local1,
                           even_distribution);
    in_elems = (size_t)local0 * n1 * n2;
    out_elems = (size_t)npts_global[0] * local1 *
                ((type == FFT_GPU_MPI_C2C) ? (size_t)n2 : (size_t)(n2 / 2 + 1));
  } else {
    const int n1 = npts_global[1];
    const int n1_out = (type == FFT_GPU_MPI_C2C) ? n1 : (n1 / 2 + 1);
    fft_gpu_mpi_block_dist(n1_out, P, proc, &local1_start, &local1,
                           even_distribution);
    in_elems = (size_t)local0 * n1;
    out_elems = (size_t)npts_global[0] * local1;
  }

  layout->local0 = local0;
  layout->local1 = local1;
  layout->local0_start = local0_start;
  layout->local1_start = local1_start;
  cp_assert(in_elems <= (size_t)INT_MAX && out_elems <= (size_t)INT_MAX &&
            "Local distributed FFT buffer exceeds int index-map range");

  layout->n0 = npts_global[0];
  layout->n1 = npts_global[1];
  layout->is_r2c = (type != FFT_GPU_MPI_C2C);
  layout->in_elems = in_elems;
  layout->out_elems = out_elems;
  if (rank == 3) {
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;
    layout->seg_in = n2;
    layout->seg_out = layout->is_r2c ? n2c : n2;
    layout->host_last_in = layout->is_r2c ? 2 * n2c : n2;
    layout->host_last_out = layout->seg_out;
  } else {
    layout->seg_in = 1;
    layout->seg_out = 1;
    layout->host_last_in =
        layout->is_r2c ? 2 * (npts_global[1] / 2 + 1) : npts_global[1];
    layout->host_last_out = 1;
  }

  /* "consumed" is the buffer this transform reads, "produced" is what it
   * writes.  For R2C the input is real, for C2R the input is complex. */
  if (type == FFT_GPU_MPI_C2C) {
    if (direction) {
      layout->consumed_elems = in_elems;
      layout->produced_elems = out_elems;
      layout->consumed_is_output = false;
    } else {
      layout->consumed_elems = out_elems;
      layout->produced_elems = in_elems;
      layout->consumed_is_output = true;
    }
  } else if (type == FFT_GPU_MPI_R2C) {
    layout->consumed_elems = in_elems;  /* real */
    layout->produced_elems = out_elems; /* complex */
    layout->consumed_is_output = false;
  } else {
    layout->consumed_elems = out_elems; /* complex */
    layout->produced_elems = in_elems;  /* real */
    layout->consumed_is_output = true;
  }
}

ptrdiff_t fft_gpu_mpi_sizes_impl(const int rank, const int npts_global[3],
                           const int number_of_ffts, const bool r2c,
                           const cp_mpi_comm_t comm, const int P_eff,
                           const bool even_distribution, int *local_n0,
                           int *local_n0_start, int *local_n1,
                           int *local_n1_start) {
  const int proc = cp_mpi_comm_rank(comm);

  int l0_start = 0, l0 = 0, l1_start = 0, l1 = 0;
  if (proc < P_eff) {
    fft_gpu_mpi_block_dist(npts_global[0], P_eff, proc, &l0_start, &l0,
                           even_distribution);
    if (rank == 3) {
      fft_gpu_mpi_block_dist(npts_global[1], P_eff, proc, &l1_start, &l1,
                             even_distribution);
    } else if (r2c) {
      fft_gpu_mpi_block_dist(npts_global[1] / 2 + 1, P_eff, proc, &l1_start,
                             &l1, even_distribution);
    } else {
      fft_gpu_mpi_block_dist(npts_global[1], P_eff, proc, &l1_start, &l1,
                             even_distribution);
    }
  }

  *local_n0 = l0;
  *local_n0_start = l0_start;
  *local_n1 = l1;
  *local_n1_start = l1_start;

  return (ptrdiff_t)fft_gpu_mpi_distributed_size(rank, npts_global,
                                                 number_of_ffts, r2c, l0, l1);
}

void fft_gpu_mpi_ensure_host_buffer(char **buffer, size_t *buffer_bytes,
                                    const size_t bytes) {
  if (*buffer_bytes >= bytes)
    return;
  if (*buffer != NULL) {
    /* Precondition documented in fft_gpu_mpi_common.h: callers hold the
     * backend operation lock and every execution drains its stream before
     * releasing that lock, so no device copy can still reference the pinned
     * host buffer when it is replaced. */
    offload_host_free(*buffer);
  }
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
bool fft_gpu_mpi_plan_cache_probe(fft_gpu_mpi_plan_cache *cache, void *ctx) {
  if (cache->last != NULL && cache->matches(cache->last, ctx)) {
    return true;
  }
  for (int i = 0; i < cache->capacity; i++) {
    const void *entry = cache->entries + (size_t)i * cache->entry_size;
    if (cache->matches(entry, ctx)) {
      return true;
    }
  }
  return false;
}

void *fft_gpu_mpi_get_or_create_plan(fft_gpu_mpi_plan_cache *cache,
                                     const cp_mpi_comm_t comm,
                                     fft_gpu_mpi_plan_create_fn create,
                                     void *ctx) {
  /* The caller holds the backend operation lock, which serializes the cache
   * and these collectives together with all executions in this process. */
  const bool local_hit = fft_gpu_mpi_plan_cache_probe(cache, ctx);
  int global_miss = local_hit ? 0 : 1;
  cp_mpi_max_int(&global_miss, 1, comm);
  void *entry = fft_gpu_mpi_plan_cache_lookup(cache, ctx);
  if (local_hit) {
    if (global_miss)
      create(entry, ctx, true);
  } else {
    create(entry, ctx, false);
  }
  return entry;
}

void *fft_gpu_mpi_plan_cache_lookup(fft_gpu_mpi_plan_cache *cache,
                                    void *ctx) {
  if (cache->last != NULL && cache->matches(cache->last, ctx)) {
    return cache->last;
  }
  for (int i = 0; i < cache->capacity; i++) {
    void *entry = cache->entries + (size_t)i * cache->entry_size;
    if (cache->matches(entry, ctx)) {
      cache->last = entry;
      return entry;
    }
  }
  void *victim = cache->entries + (size_t)cache->oldest * cache->entry_size;
  cache->oldest = (cache->oldest + 1) % cache->capacity;
  cache->destroy(victim);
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
    cache->destroy(entry);
  }
  fft_gpu_mpi_plan_cache_reset(cache);
}

/* Stubs so that the shared drivers can reference the distributed GPU FFT
 * dispatch targets in builds that do not enable a distributed GPU FFT
 * backend (or do not enable MPI parallelism).  They are never called in
 * that case.  Whenever a backend is compiled in, the implementations in
 * fft_lib_rocfftmp.c and fft_lib_cufftmp.c provide these symbols, so the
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
 * \brief Release cached plans for a communicator (no backend compiled in).
 ******************************************************************************/
void fft_gpu_mpi_release_comm_plans(const cp_mpi_comm_t comm) { (void)comm; }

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
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes(const int npts_global[2],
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
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes_r2c(const int npts_global[2],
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
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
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
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return fft_gpu_mpi_3d_distributed_sizes(
      npts_global, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

#endif /* !__FFT_GPU_MPI_BACKEND || !__parallel */
