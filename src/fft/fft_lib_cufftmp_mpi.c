/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

/*
 * cuFFTMp distributed FFT backend.
 *
 * The local FFTs (1D/2D/3D and the guru interface) are still served by the
 * FFTW backend.  This file only implements the distributed FFT interface
 * (fft_*_distributed and fft_*_distributed_sizes) on top of cuFFTMp.
 *
 * cuFFTMp works on device memory and supports arbitrary slab/pencil
 * decompositions through cufftXtSetDistribution().  We describe the same
 * transposed pencil decomposition that FFTW's MPI backend uses.  cuFFTMp,
 * however, stores a local box in row-major order of the global axes, whereas
 * CP2K/FFTW store the (transposed) output distribution with the distributed
 * axis as the outermost one and the batch of a 2D transform as the innermost
 * one.  The difference is bridged by explicitly packing/unpacking the host
 * buffer around each cuFFTMp call.
 *
 * Plan creation is serialized by an internal lock in cufftmp_get_plan();
 * the cache-miss decision is synchronized across the communicator because
 * creation may enter collectives.
 */

#include "fft_gpu_mpi.h"
#include "fft_gpu_mpi_common.h"

#include "../base/cp_assert.h"
#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "fft_log.h"
#include "gpu/fft_gpu_kernels.h"

#include <complex.h>
#include <omp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__CUFFTMP) && defined(__parallel)

#include <cuda_runtime.h>

/* The cuFFTMp header uses a C++-style opaque struct typedef that is not valid
 * C.  Provide the tag typedef up front so that the header also works in C. */
#ifndef __cplusplus
typedef struct cufftReshapeHandle_st cufftReshapeHandle_st;
#endif

/* Including the header through its sub-directory makes the relative include
 * of the version-locked "cufft.h" work. */
#include <cufftmp/cufftMp.h>

/* cuFFTMp initializes NVSHMEM internally.  Finalize it explicitly so the
 * host-side NVSHMEM state is released before LeakSanitizer / process exit.
 * The symbol is optional for compatibility with older NVSHMEM versions. */
#if defined(__GNUC__)
extern void nvshmemx_host_finalize(void *device_ctx, void *transport_device_ctx)
    __attribute__((weak));
#else
extern void nvshmemx_host_finalize(void *device_ctx,
                                   void *transport_device_ctx);
#endif

typedef enum { CUFFTMP_C2C, CUFFTMP_R2C, CUFFTMP_C2R } cufftmp_type;

/*******************************************************************************
 * \brief Box layout of a distributed transform for cuFFTMp.
 *
 * The boxes describe the transposed pencil decomposition in cuFFTMp's
 * row-major axis order.  "Consumed" is the buffer this transform reads,
 * "produced" is what it writes.
 ******************************************************************************/
typedef struct {
  long long lower_in[3], upper_in[3], strides_in[3];
  long long lower_out[3], upper_out[3], strides_out[3];
  int rank;
  int local0, local1;
  int n0, n1;
  int seg_in, seg_out;
  int host_last_in, host_last_out;
  bool is_r2c;
  size_t consumed_elems;
  size_t produced_elems;
  bool consumed_is_output;
} cufftmp_layout;

typedef struct {
  bool used;
  int rank;
  int npts_global[3];
  cufftmp_type type;
  bool direction;
  int comm_f;
  cp_mpi_comm_t comm;
  cufftHandle plan;
  cufftType fft_type;
  /* Box layout of this transform (see cufftmp_layout). */
  cufftmp_layout layout;
  /* Borrowed pointer to the shared pinned host staging buffer. */
  char *ro;
  size_t ro_size;
  bool uses_shared_staging;
} cufftmp_plan_entry;

static cufftmp_plan_entry plan_cache[FFT_GPU_MPI_PLAN_CACHE_SIZE];
static bool nvshmem_finalize_pending = false;

/* Single shared device buffer per rank for the 2D index maps, plus the
 * shared pinned host staging buffer.  Both are grow-only and reused by all
 * plan entries (executions are serialized by the caller), so this backend
 * keeps only one device data buffer (the execution descriptor) per rank at
 * a time instead of one allocation per cached plan/batch chunk. */
static int *cufftmp_dev_map = NULL;
static size_t cufftmp_dev_map_elems = 0;
static const void *cufftmp_dev_map_owner = NULL;
static int cufftmp_dev_map_number_of_ffts = 0;
static char *cufftmp_staging_ro = NULL;
static size_t cufftmp_staging_ro_bytes = 0;

/*******************************************************************************
 * \brief Check cuFFT(Mp) return codes.
 ******************************************************************************/
static void cufftmp_check(const cufftResult result, const char *what) {
  if (result != CUFFT_SUCCESS) {
    fft_log_printf("cuFFTMp error %d in %s\n", (int)result, what);
    cp_assert(0 && "cuFFTMp call failed.");
  }
}

/*******************************************************************************
 * \brief Fill the layout of the transposed pencil decomposition.
 ******************************************************************************/
static void cufftmp_compute_layout(const int proc, const int P,
                                   const int npts_global[3],
                                   const cufftmp_type type,
                                   const bool direction,
                                   cufftmp_layout *layout) {
  const int rank = (npts_global[2] > 0) ? 3 : 2;
  layout->rank = rank;

  int local0_start, local0, local1_start, local1;
  fft_gpu_mpi_block_dist(npts_global[0], P, proc, &local0_start, &local0,
                         false);

  size_t in_elems, out_elems;

  if (rank == 3) {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;

    fft_gpu_mpi_block_dist(n1, P, proc, &local1_start, &local1, false);
    in_elems = (size_t)local0 * n1 * n2;
    out_elems = (size_t)n0 * local1 *
                ((type == CUFFTMP_C2C) ? (size_t)n2 : (size_t)n2c);

    layout->lower_in[0] = local0_start;
    layout->lower_in[1] = 0;
    layout->lower_in[2] = 0;
    layout->upper_in[0] = local0_start + local0;
    layout->upper_in[1] = n1;
    layout->upper_in[2] = n2;
    layout->strides_in[0] = (long long)n1 * n2;
    layout->strides_in[1] = n2;
    layout->strides_in[2] = 1;

    layout->lower_out[0] = 0;
    layout->lower_out[1] = local1_start;
    layout->lower_out[2] = 0;
    layout->upper_out[0] = n0;
    layout->upper_out[1] = local1_start + local1;
    layout->upper_out[2] = (type == CUFFTMP_C2C) ? n2 : n2c;
    layout->strides_out[0] = (long long)local1 * layout->upper_out[2];
    layout->strides_out[1] = layout->upper_out[2];
    layout->strides_out[2] = 1;
  } else {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n1_out = (type == CUFFTMP_C2C) ? n1 : (n1 / 2 + 1);

    fft_gpu_mpi_block_dist(n1_out, P, proc, &local1_start, &local1, false);
    in_elems = (size_t)local0 * n1;
    out_elems = (size_t)n0 * local1;

    layout->lower_in[0] = local0_start;
    layout->lower_in[1] = 0;
    layout->lower_in[2] = 0;
    layout->upper_in[0] = local0_start + local0;
    layout->upper_in[1] = n1;
    layout->upper_in[2] = 1;
    layout->strides_in[0] = n1;
    layout->strides_in[1] = 1;
    layout->strides_in[2] = 1;

    layout->lower_out[0] = 0;
    layout->lower_out[1] = local1_start;
    layout->lower_out[2] = 0;
    layout->upper_out[0] = n0;
    layout->upper_out[1] = local1_start + local1;
    layout->upper_out[2] = 1;
    layout->strides_out[0] = local1;
    layout->strides_out[1] = 1;
    layout->strides_out[2] = 1;
  }

  layout->local0 = local0;
  layout->local1 = local1;

  layout->n0 = npts_global[0];
  layout->n1 = npts_global[1];
  layout->is_r2c = (type != CUFFTMP_C2C);
  if (layout->rank == 3) {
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
  if (type == CUFFTMP_C2C) {
    if (direction) {
      layout->consumed_elems = in_elems;
      layout->produced_elems = out_elems;
      layout->consumed_is_output = false;
    } else {
      layout->consumed_elems = out_elems;
      layout->produced_elems = in_elems;
      layout->consumed_is_output = true;
    }
  } else if (type == CUFFTMP_R2C) {
    layout->consumed_elems = in_elems;  /* real */
    layout->produced_elems = out_elems; /* complex */
    layout->consumed_is_output = false;
  } else {
    layout->consumed_elems = out_elems; /* complex */
    layout->produced_elems = in_elems;  /* real */
    layout->consumed_is_output = true;
  }
}

/*******************************************************************************
 * \brief Release the resources owned by a plan cache entry.
 ******************************************************************************/
static void cufftmp_free_entry(void *entry, void *ctx) {
  cufftmp_plan_entry *e = (cufftmp_plan_entry *)entry;
  (void)ctx;
  if (!e->used)
    return;
  if (!e->uses_shared_staging && e->ro != NULL)
    offload_host_free(e->ro);
  cufftDestroy(e->plan);
}

/*******************************************************************************
 * \brief Whether a plan cache entry matches the given transform.
 ******************************************************************************/
typedef struct {
  int rank;
  const int *npts_global;
  cufftmp_type type;
  bool direction;
  int comm_f;
} cufftmp_plan_ctx;

static bool cufftmp_plan_matches(const void *entry, void *ctx) {
  const cufftmp_plan_entry *e = (const cufftmp_plan_entry *)entry;
  const cufftmp_plan_ctx *key = (const cufftmp_plan_ctx *)ctx;
  if (!e->used || e->rank != key->rank || e->type != key->type ||
      e->comm_f != key->comm_f)
    return false;
  if (key->type == CUFFTMP_C2C && e->direction != key->direction)
    return false;
  for (int d = 0; d < key->rank; d++) {
    if (e->npts_global[d] != key->npts_global[d])
      return false;
  }
  return true;
}

static fft_gpu_mpi_plan_cache plan_cache_obj = {
    .entries = (char *)plan_cache,
    .entry_size = sizeof(cufftmp_plan_entry),
    .capacity = FFT_GPU_MPI_PLAN_CACHE_SIZE,
    .matches = cufftmp_plan_matches,
    .destroy = cufftmp_free_entry,
};

/*******************************************************************************
 * \brief Serialize plan-cache lookup and creation within this process.
 ******************************************************************************/
/*******************************************************************************
 * \brief Find or create the cuFFTMp plan for the given transform.
 *
 * The caller (cufftmp_get_plan) serializes this via an OpenMP critical
 * region.  The cache-miss
 * decision is synchronized across the communicator because creation may
 * enter collectives: a rank that hits must still take part in a peer's
 * creation calls instead of returning early.
 ******************************************************************************/
static cufftmp_plan_entry *cufftmp_get_plan_locked(const int rank,
                                                   const int npts_global[3],
                                                   const cufftmp_type type,
                                                   const bool direction,
                                                   const cp_mpi_comm_t comm) {
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);
  const int comm_f = cp_mpi_comm_c2f(comm);

  cufftmp_plan_ctx ctx = {.rank = rank,
                          .npts_global = npts_global,
                          .type = type,
                          .direction = direction,
                          .comm_f = comm_f};
  plan_cache_obj.ctx = &ctx;
  const bool local_hit = fft_gpu_mpi_plan_cache_probe(&plan_cache_obj);
  int global_miss = local_hit ? 0 : 1;
  cp_mpi_max_int(&global_miss, 1, comm);
  cufftmp_plan_entry *e = fft_gpu_mpi_plan_cache_lookup(&plan_cache_obj);
  if (e->used) {
    if (global_miss) {
      /* A peer missed and will enter the creation calls below; take part
       * in them here with a dummy plan (destroyed immediately) so the
       * collective matching cannot diverge between ranks. */
      if (offload_get_chosen_device() >= 0)
        offload_activate_chosen_device();
      cufftHandle dummy = NULL;
      size_t dummy_workspace = 0;
      cufftmp_check(cufftCreate(&dummy), "cufftCreate");
      cufftmp_check(cufftMpAttachComm(dummy, CUFFT_COMM_MPI, (void *)&comm),
                    "cufftMpAttachComm");
      cufftmp_check(cufftXtSetDistribution(
                        dummy, e->rank, e->layout.lower_in, e->layout.upper_in,
                        e->layout.lower_out, e->layout.upper_out,
                        e->layout.strides_in, e->layout.strides_out),
                    "cufftXtSetDistribution");
      if (e->rank == 3) {
        cufftmp_check(cufftMakePlan3d(dummy, npts_global[0], npts_global[1],
                                      npts_global[2], e->fft_type,
                                      &dummy_workspace),
                      "cufftMakePlan3d");
      } else {
        cufftmp_check(cufftMakePlan2d(dummy, npts_global[0], npts_global[1],
                                      e->fft_type, &dummy_workspace),
                      "cufftMakePlan2d");
      }
      cufftmp_check(cufftDestroy(dummy), "cufftDestroy");
    }
    return e;
  }
  e->used = true;
  e->rank = rank;
  for (int d = 0; d < rank; d++)
    e->npts_global[d] = npts_global[d];
  e->type = type;
  e->direction = direction;
  e->comm_f = comm_f;
  e->comm = comm;

  cufftmp_compute_layout(proc, P, npts_global, type, direction, &e->layout);
  e->rank = e->layout.rank;

  switch (type) {
  case CUFFTMP_C2C:
    e->fft_type = CUFFT_Z2Z;
    break;
  case CUFFTMP_R2C:
    e->fft_type = CUFFT_D2Z;
    break;
  case CUFFTMP_C2R:
    e->fft_type = CUFFT_Z2D;
    break;
  }

  if (offload_get_chosen_device() >= 0)
    offload_activate_chosen_device();
  cufftmp_check(cufftCreate(&e->plan), "cufftCreate");
  cufftmp_check(cufftMpAttachComm(e->plan, CUFFT_COMM_MPI, (void *)&e->comm),
                "cufftMpAttachComm");
  cufftmp_check(cufftXtSetDistribution(
                    e->plan, e->rank, e->layout.lower_in, e->layout.upper_in,
                    e->layout.lower_out, e->layout.upper_out,
                    e->layout.strides_in, e->layout.strides_out),
                "cufftXtSetDistribution");
  size_t workspace = 0;
  if (e->rank == 3) {
    cufftmp_check(cufftMakePlan3d(e->plan, npts_global[0], npts_global[1],
                                  npts_global[2], e->fft_type, &workspace),
                  "cufftMakePlan3d");
  } else {
    cufftmp_check(cufftMakePlan2d(e->plan, npts_global[0], npts_global[1],
                                  e->fft_type, &workspace),
                  "cufftMakePlan2d");
  }
  return e;
}

static cufftmp_plan_entry *cufftmp_get_plan(const int rank,
                                            const int npts_global[3],
                                            const cufftmp_type type,
                                            const bool direction,
                                            const cp_mpi_comm_t comm) {
  cufftmp_plan_entry *e = NULL;
#pragma omp critical(cufftmp_plan_cache)
  {
    e = cufftmp_get_plan_locked(rank, npts_global, type, direction, comm);
  }
  return e;
}

/*******************************************************************************
 * \brief Execute a (possibly batched) distributed FFT through cuFFTMp.
 ******************************************************************************/
static void cufftmp_execute(const int rank, const int npts_global[3],
                            const cufftmp_type type, const bool direction,
                            const int number_of_ffts, const cp_mpi_comm_t comm,
                            void *grid_in, void *grid_out) {
  if (npts_global[0] == 0 || npts_global[1] == 0 ||
      (rank == 3 && npts_global[2] == 0) || number_of_ffts == 0)
    return;

  cufftmp_plan_entry *e =
      cufftmp_get_plan(rank, npts_global, type, direction, comm);

  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const int fft_direction = direction ? CUFFT_FORWARD : CUFFT_INVERSE;

  const size_t consumed_esize =
      (type == CUFFTMP_R2C) ? sizeof(double) : sizeof(double complex);
  const size_t produced_esize =
      (type == CUFFTMP_C2R) ? sizeof(double) : sizeof(double complex);

  const bool consumed_dim1 = e->layout.consumed_is_output;
  const bool produced_dim1 = !e->layout.consumed_is_output;
  const bool dim3 = (e->rank == 3);

  const size_t max_elems = (e->layout.consumed_elems > e->layout.produced_elems)
                               ? e->layout.consumed_elems
                               : e->layout.produced_elems;
  const size_t ro_bytes = max_elems * sizeof(double complex);
  fft_gpu_mpi_ensure_host_buffer(&cufftmp_staging_ro, &cufftmp_staging_ro_bytes,
                                 ro_bytes);
  e->ro = cufftmp_staging_ro;
  e->ro_size = cufftmp_staging_ro_bytes;
  e->uses_shared_staging = true;
  char *ro = e->ro;

  for (int b = 0; b < number_of_ffts; b++) {
    if (consumed_dim1) {
      fft_gpu_mpi_pack_dim1(&(const fft_gpu_mpi_pack_dim1_params){
          .ro = ro,
          .host = (const char *)grid_in,
          .n0 = e->layout.n0,
          .l1 = e->layout.local1,
          .seg = e->layout.seg_out,
          .host_last = e->layout.host_last_out,
          .H = number_of_ffts,
          .dim3 = dim3,
          .fast_layout = false,
          .esize = consumed_esize,
          .b = b,
          .to_ro = true});
    } else {
      fft_gpu_mpi_pack_dim0(&(const fft_gpu_mpi_pack_dim0_params){
          .ro = ro,
          .host = (const char *)grid_in,
          .l0 = e->layout.local0,
          .n1 = e->layout.n1,
          .seg = e->layout.seg_in,
          .host_last = e->layout.host_last_in,
          .H = number_of_ffts,
          .dim3 = dim3,
          .esize = consumed_esize,
          .b = b,
          .to_ro = true});
    }

    cudaLibXtDesc *desc = NULL;
    cufftmp_check(cufftXtMalloc(e->plan, &desc, consumed_format),
                  "cufftXtMalloc");
    cufftmp_check(
        cufftXtMemcpy(e->plan, (void *)desc, ro, CUFFT_COPY_HOST_TO_DEVICE),
        "cufftXtMemcpy (H2D)");
    cufftmp_check(cufftXtExecDescriptor(e->plan, desc, desc, fft_direction),
                  "cufftXtExecDescriptor");
    cp_assert(cudaDeviceSynchronize() == cudaSuccess);
    cufftmp_check(
        cufftXtMemcpy(e->plan, ro, (void *)desc, CUFFT_COPY_DEVICE_TO_HOST),
        "cufftXtMemcpy (D2H)");
    cufftmp_check(cufftXtFree(desc), "cufftXtFree");

    if (produced_dim1) {
      fft_gpu_mpi_pack_dim1(&(const fft_gpu_mpi_pack_dim1_params){
          .ro = ro,
          .host = (char *)grid_out,
          .n0 = e->layout.n0,
          .l1 = e->layout.local1,
          .seg = e->layout.seg_out,
          .host_last = e->layout.host_last_out,
          .H = number_of_ffts,
          .dim3 = dim3,
          .fast_layout = false,
          .esize = produced_esize,
          .b = b,
          .to_ro = false});
    } else {
      fft_gpu_mpi_pack_dim0(&(const fft_gpu_mpi_pack_dim0_params){
          .ro = ro,
          .host = (char *)grid_out,
          .l0 = e->layout.local0,
          .n1 = e->layout.n1,
          .seg = e->layout.seg_in,
          .host_last = e->layout.host_last_in,
          .H = number_of_ffts,
          .dim3 = dim3,
          .esize = produced_esize,
          .b = b,
          .to_ro = false});
    }
  }
}

/*******************************************************************************
 * \brief Common implementation of the distributed sizes routines.
 ******************************************************************************/
static int cufftmp_sizes_impl(const int rank, const int npts_global[3],
                              const int number_of_ffts, const bool r2c,
                              const cp_mpi_comm_t comm, int *local_n0,
                              int *local_n0_start, int *local_n1,
                              int *local_n1_start) {
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);

  int l0_start, l0, l1_start, l1;
  fft_gpu_mpi_block_dist(npts_global[0], P, proc, &l0_start, &l0, false);
  if (rank == 3) {
    fft_gpu_mpi_block_dist(npts_global[1], P, proc, &l1_start, &l1, false);
  } else if (r2c) {
    fft_gpu_mpi_block_dist(npts_global[1] / 2 + 1, P, proc, &l1_start, &l1,
                           false);
  } else {
    fft_gpu_mpi_block_dist(npts_global[1], P, proc, &l1_start, &l1, false);
  }

  *local_n0 = l0;
  *local_n0_start = l0_start;
  *local_n1 = l1;
  *local_n1_start = l1_start;

  return fft_gpu_mpi_distributed_size(rank, npts_global, number_of_ffts, r2c,
                                      l0, l1);
}

/* ------------------------------------------------------------------------- */
/* Public interface                                                          */
/* ------------------------------------------------------------------------- */

/*******************************************************************************
 * \brief Initialize the distributed GPU FFT backend.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_init_lib(void) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1)
    return 1;
  /* cuFFTMp/NVSHMEM require an explicitly selected CUDA device. */
  if (offload_get_chosen_device() >= 0)
    offload_activate_chosen_device();
  fft_gpu_mpi_plan_cache_reset(&plan_cache_obj);
  nvshmem_finalize_pending = true;
  return 0;
}

/*******************************************************************************
 * \brief Finalize the distributed GPU FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {
  fft_gpu_mpi_plan_cache_clear(&plan_cache_obj);
  if (cufftmp_dev_map != NULL)
    cp_assert(cudaFree(cufftmp_dev_map) == cudaSuccess);
  if (cufftmp_staging_ro != NULL)
    offload_host_free(cufftmp_staging_ro);
  cufftmp_dev_map = NULL;
  cufftmp_dev_map_elems = 0;
  cufftmp_dev_map_owner = NULL;
  cufftmp_dev_map_number_of_ffts = 0;
  cufftmp_staging_ro = NULL;
  cufftmp_staging_ro_bytes = 0;
  if (nvshmem_finalize_pending && nvshmemx_host_finalize != NULL) {
    /* cuFFTMp itself uses the NULL/NULL form for its own cleanup paths.
     * NVSHMEM ignores the call if initialization has already been finalized. */
    nvshmemx_host_finalize(NULL, NULL);
  }
  nvshmem_finalize_pending = false;
}

/*******************************************************************************
 * \brief Register a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_distributed(const bool direction,
                                         const int npts_global[2],
                                         const int number_of_ffts,
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out) {
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   CUFFTMP_C2C, direction, comm);
}

/*******************************************************************************
 * \brief Register a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_r2c_distributed(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double *restrict grid_in,
    double complex *restrict grid_out) {
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   CUFFTMP_R2C, true, comm);
}

/*******************************************************************************
 * \brief Register a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_c2r_distributed(const int npts_global[2],
                                             const int number_of_ffts,
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out) {
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   CUFFTMP_C2R, false, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_distributed(const bool direction,
                                         const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(3, npts_global, CUFFTMP_C2C, direction, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_r2c_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double *restrict grid_in, double complex *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(3, npts_global, CUFFTMP_R2C, true, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_c2r_distributed(const int npts_global[3],
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  cufftmp_get_plan(3, npts_global, CUFFTMP_C2R, false, comm);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction, const int npts_global[2],
                                const int number_of_ffts,
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  cufftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                  CUFFTMP_C2C, direction, number_of_ffts, comm, grid_in,
                  grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  cufftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                  CUFFTMP_R2C, true, number_of_ffts, comm, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  cufftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                  CUFFTMP_C2R, false, number_of_ffts, comm, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Execute a (possibly batched, possibly R2C/C2R) distributed FFT
 *        directly on device buffers.
 ******************************************************************************/
static void cufftmp_execute_device(const int rank, const int npts_global[3],
                                   const cufftmp_type type,
                                   const bool direction,
                                   const int number_of_ffts,
                                   const cp_mpi_comm_t comm, const void *dev_in,
                                   void *dev_out, void *stream) {
  if (npts_global[0] == 0 || npts_global[1] == 0 ||
      (rank == 3 && npts_global[2] == 0) || number_of_ffts == 0)
    return;
  const cudaStream_t s = (cudaStream_t)stream;

  cufftmp_plan_entry *e =
      cufftmp_get_plan(rank, npts_global, type, direction, comm);
  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const int fft_direction = direction ? CUFFT_FORWARD : CUFFT_INVERSE;

  const int consumed_ed = (type == CUFFTMP_R2C) ? 1 : 2;
  const int produced_ed = (type == CUFFTMP_C2R) ? 1 : 2;
  const size_t in_bytes =
      e->layout.consumed_elems * (size_t)consumed_ed * sizeof(double);
  const size_t out_bytes =
      e->layout.produced_elems * (size_t)produced_ed * sizeof(double);
  const size_t in_elems = e->layout.consumed_elems;
  const size_t out_elems = e->layout.produced_elems;
  const size_t max_elems = in_elems > out_elems ? in_elems : out_elems;

  const bool consumed_dim1 = e->layout.consumed_is_output;
  const bool produced_dim1 = !e->layout.consumed_is_output;
  const bool dim3 = (e->rank == 3);
  int *dev_map_in = NULL;
  int *dev_map_out = NULL;

  if (!dim3) {
    if (cufftmp_dev_map_elems < max_elems) {
      cp_assert(cudaDeviceSynchronize() == cudaSuccess);
      if (cufftmp_dev_map != NULL) {
        cp_assert(cudaFree(cufftmp_dev_map) == cudaSuccess);
        cufftmp_dev_map = NULL;
        cufftmp_dev_map_owner = NULL;
      }
      cp_assert(cudaMalloc((void **)&cufftmp_dev_map,
                           2 * max_elems * sizeof(int)) == cudaSuccess);
      cufftmp_dev_map_elems = max_elems;
    }
    dev_map_in = cufftmp_dev_map;
    dev_map_out = cufftmp_dev_map + max_elems;
    if (cufftmp_dev_map_owner != e ||
        cufftmp_dev_map_number_of_ffts != number_of_ffts) {
      int *map = (int *)malloc(max_elems * sizeof(int));
      cp_assert(map != NULL);

      /* The per-batch maps only differ by a constant offset, so build them once
       * (batch 0) and add the batch index inside the gather/scatter kernels. */
      if (consumed_dim1) {
        fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                   e->layout.seg_out, e->layout.host_last_out,
                                   0, number_of_ffts, dim3);
      } else {
        fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                   e->layout.seg_in, e->layout.host_last_in, 0,
                                   number_of_ffts, dim3);
      }
      cp_assert(cudaMemcpy(dev_map_in, map, in_elems * sizeof(int),
                           cudaMemcpyHostToDevice) == cudaSuccess);

      if (produced_dim1) {
        fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                   e->layout.seg_out, e->layout.host_last_out,
                                   0, number_of_ffts, dim3);
      } else {
        fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                   e->layout.seg_in, e->layout.host_last_in, 0,
                                   number_of_ffts, dim3);
      }
      cp_assert(cudaMemcpy(dev_map_out, map, out_elems * sizeof(int),
                           cudaMemcpyHostToDevice) == cudaSuccess);
      free(map);
      cufftmp_dev_map_owner = e;
      cufftmp_dev_map_number_of_ffts = number_of_ffts;
    }
  }

  const bool exec_on_stream = (cufftSetStream(e->plan, s) == CUFFT_SUCCESS);
  /* A single descriptor (hence a single device data buffer) is reused for
   * all batches: pack batch b, execute in place, unpack, then the next
   * batch.  All operations are stream-ordered on s, so this loses no
   * simultaneity compared to allocating a chunk of descriptors alive at
   * once, but bounds the descriptor footprint to one buffer per rank. */
  cudaLibXtDesc *desc = NULL;
  cufftmp_check(cufftXtMalloc(e->plan, &desc, consumed_format),
                "cufftXtMalloc");
  cp_assert(desc->descriptor->size[0] >= in_bytes);
  cp_assert(desc->descriptor->size[0] >= out_bytes);
  for (int b = 0; b < number_of_ffts; b++) {
    void *desc_data = desc->descriptor->data[0];
    if (dim3) {
      if (consumed_dim1) {
        cp_assert(consumed_ed == 2);
        fft_gpu_launch_packed_block_transpose(
            (const double *)dev_in, (double *)desc_data, e->layout.n0,
            e->layout.local1, e->layout.seg_out, e->layout.host_last_out,
            e->layout.seg_out, 0, s);
      } else if (e->layout.seg_in > 0 && e->layout.local0 > 0 &&
                 e->layout.n1 > 0) {
        const size_t esize = (size_t)consumed_ed * sizeof(double);
        cp_assert(
            cudaMemcpy2DAsync(desc_data, (size_t)e->layout.seg_in * esize,
                              dev_in, (size_t)e->layout.host_last_in * esize,
                              (size_t)e->layout.seg_in * esize,
                              (size_t)e->layout.local0 * (size_t)e->layout.n1,
                              cudaMemcpyDeviceToDevice, s) == cudaSuccess);
      }
    } else {
      fft_gpu_launch_gather_index_ed(
          (const double *)dev_in, (double *)desc_data, dev_map_in,
          (int)in_elems, 1.0, false, consumed_ed, b, s);
    }
    if (!exec_on_stream)
      cp_assert(cudaStreamSynchronize(s) == cudaSuccess);

    cufftmp_check(cufftXtExecDescriptor(e->plan, desc, desc, fft_direction),
                  "cufftXtExecDescriptor");
    if (!exec_on_stream)
      cp_assert(cudaDeviceSynchronize() == cudaSuccess);

    if (dim3) {
      if (produced_dim1) {
        cp_assert(produced_ed == 2);
        fft_gpu_launch_packed_block_transpose(
            (const double *)desc_data, (double *)dev_out, e->layout.n0,
            e->layout.local1, e->layout.seg_out, e->layout.seg_out,
            e->layout.host_last_out, 1, s);
      } else if (e->layout.seg_in > 0 && e->layout.local0 > 0 &&
                 e->layout.n1 > 0) {
        const size_t esize = (size_t)produced_ed * sizeof(double);
        cp_assert(
            cudaMemcpy2DAsync(dev_out, (size_t)e->layout.host_last_in * esize,
                              desc_data, (size_t)e->layout.seg_in * esize,
                              (size_t)e->layout.seg_in * esize,
                              (size_t)e->layout.local0 * (size_t)e->layout.n1,
                              cudaMemcpyDeviceToDevice, s) == cudaSuccess);
      }
    } else {
      fft_gpu_launch_scatter_index_ed(
          (const double *)desc_data, (double *)dev_out, dev_map_out,
          (int)out_elems, 1.0, false, produced_ed, b, s);
    }
  }
  cp_assert(cudaStreamSynchronize(s) == cudaSuccess);
  cufftmp_check(cufftXtFree(desc), "cufftXtFree");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed_device(const bool direction,
                                       const int npts_global[3],
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream) {
  cufftmp_execute_device(3, npts_global, CUFFTMP_C2C, direction, 1, comm,
                         dev_in, dev_out, stream);
}

/* The blocked driver stores the real-space grid in the CP2K (x,y,z) layout
 * (x slowest, z contiguous) and the reciprocal grid in the native g-space
 * layout.  These two entry points fold the required xyz->zyx axis permutation
 * into the cuFFTMp descriptor pack/unpack, so the caller no longer needs a
 * separate full-volume transpose. */
/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  if (npts_global[0] <= 0 || npts_global[1] <= 0 || npts_global[2] <= 0)
    return;
  const cudaStream_t s = (cudaStream_t)stream;
  cufftmp_plan_entry *e =
      cufftmp_get_plan(3, npts_global, CUFFTMP_R2C, true, comm);
  const int nx = npts_global[2];
  const int ny = npts_global[1];
  const int nz = e->layout.local0;
  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const size_t in_bytes = e->layout.consumed_elems * sizeof(double);
  const size_t out_bytes = e->layout.produced_elems * 2 * sizeof(double);

  cudaLibXtDesc *desc = NULL;
  cufftmp_check(cufftXtMalloc(e->plan, &desc, consumed_format),
                "cufftXtMalloc");
  cp_assert(desc->descriptor->size[0] >= in_bytes);
  cp_assert(desc->descriptor->size[0] >= out_bytes);

  const bool exec_on_stream = (cufftSetStream(e->plan, s) == CUFFT_SUCCESS);
  /* Pack the natural real-space layout into the distributed input format:
   * (x,y,z) -> (z,y,x). */
  fft_gpu_launch_transpose_xyz2zyx((const double *)dev_in,
                                   (double *)desc->descriptor->data[0], nx, ny,
                                   nz, ny, nz, ny, nx, 1, s);
  if (!exec_on_stream)
    cp_assert(cudaStreamSynchronize(s) == cudaSuccess);

  cufftmp_check(cufftXtExecDescriptor(e->plan, desc, desc, CUFFT_FORWARD),
                "cufftXtExecDescriptor");
  if (!exec_on_stream)
    cp_assert(cudaDeviceSynchronize() == cudaSuccess);

  cp_assert(e->layout.produced_elems ==
            (size_t)e->layout.n0 * e->layout.local1 * e->layout.seg_out);
  fft_gpu_launch_packed_block_transpose(
      (const double *)desc->descriptor->data[0], (double *)dev_out,
      e->layout.n0, e->layout.local1, e->layout.seg_out, e->layout.seg_out,
      e->layout.host_last_out, 1, s);
  cp_assert(cudaStreamSynchronize(s) == cudaSuccess);

  cufftmp_check(cufftXtFree(desc), "cufftXtFree");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  if (npts_global[0] <= 0 || npts_global[1] <= 0 || npts_global[2] <= 0)
    return;
  const cudaStream_t s = (cudaStream_t)stream;
  cufftmp_plan_entry *e =
      cufftmp_get_plan(3, npts_global, CUFFTMP_C2R, false, comm);
  const int nx = npts_global[2];
  const int ny = npts_global[1];
  const int nz = e->layout.local0;
  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const size_t in_bytes = e->layout.consumed_elems * 2 * sizeof(double);
  const size_t out_bytes = e->layout.produced_elems * sizeof(double);

  cudaLibXtDesc *desc = NULL;
  cufftmp_check(cufftXtMalloc(e->plan, &desc, consumed_format),
                "cufftXtMalloc");
  cp_assert(desc->descriptor->size[0] >= in_bytes);
  cp_assert(desc->descriptor->size[0] >= out_bytes);

  const bool exec_on_stream = (cufftSetStream(e->plan, s) == CUFFT_SUCCESS);
  /* Pack the native g-space layout into the distributed output format. */
  fft_gpu_launch_packed_block_transpose(
      (const double *)dev_in, (double *)desc->descriptor->data[0], e->layout.n0,
      e->layout.local1, e->layout.seg_out, e->layout.host_last_out,
      e->layout.seg_out, 0, s);
  if (!exec_on_stream)
    cp_assert(cudaStreamSynchronize(s) == cudaSuccess);

  cufftmp_check(cufftXtExecDescriptor(e->plan, desc, desc, CUFFT_INVERSE),
                "cufftXtExecDescriptor");
  if (!exec_on_stream)
    cp_assert(cudaDeviceSynchronize() == cudaSuccess);

  /* Unpack the real-space result and apply the inverse axis permutation:
   * (z,y,x) -> (x,y,z). */
  fft_gpu_launch_transpose_xyz2zyx((const double *)desc->descriptor->data[0],
                                   (double *)dev_out, nz, ny, nx, ny, nx, ny,
                                   nz, 1, s);
  cp_assert(cudaStreamSynchronize(s) == cudaSuccess);

  cufftmp_check(cufftXtFree(desc), "cufftXtFree");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out, void *stream) {
  cufftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                         CUFFTMP_C2C, direction, number_of_ffts, comm, dev_in,
                         dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  cufftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                         CUFFTMP_R2C, true, number_of_ffts, comm, dev_in,
                         dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  cufftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                         CUFFTMP_C2R, false, number_of_ffts, comm, dev_in,
                         dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction, const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  cufftmp_execute(3, npts_global, CUFFTMP_C2C, direction, 1, comm, grid_in,
                  grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  cufftmp_execute(3, npts_global, CUFFTMP_R2C, true, 1, comm, grid_in,
                  grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  cufftmp_execute(3, npts_global, CUFFTMP_C2R, false, 1, comm, grid_in,
                  grid_out);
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
  return cufftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      false, comm, local_n0, local_n0_start, local_n1, local_n1_start);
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
  return cufftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      true, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D C2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start) {
  return cufftmp_sizes_impl(3, npts_global, 1, false, comm, local_n0,
                            local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D R2C FFT.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return cufftmp_sizes_impl(3, npts_global, 1, true, comm, local_n0,
                            local_n0_start, local_n1, local_n1_start);
}

#endif /* __CUFFTMP && __parallel */

// EOF
