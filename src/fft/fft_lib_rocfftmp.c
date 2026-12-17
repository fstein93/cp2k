/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

/*
 * rocFFT distributed FFT backend.
 *
 * The local FFTs (1D/2D/3D and the guru interface) are still served by the
 * FFTW backend.  This file only implements the distributed FFT interface
 * (fft_*_distributed and fft_*_distributed_sizes) on top of rocFFT's
 * experimental MPI interface.
 *
 * rocFFT works on device memory and describes local data through a
 * rocfft_field of rocfft_bricks.  We describe the same transposed pencil
 * decomposition that FFTW's MPI backend uses.  rocFFT indexes the global grid
 * in column-major order with an explicit batch dimension, whereas CP2K/FFTW
 * store the (transposed) output distribution with the distributed axis as the
 * outermost one and the batch of a 2D transform as the innermost one.  The
 * difference is bridged by explicitly packing/unpacking the host buffer around
 * each rocFFT call.  The global axes are therefore reversed when the FFT
 * lengths and brick boxes are built: rocFFT dimension 0 is CP2K's fastest
 * (last) axis.
 *
 * All distributed operations (plan lookup/creation, shared staging buffer use,
 * and execution) are serialized by a reentrant per-process OpenMP lock.  The
 * cache-miss decision is synchronized across the communicator because creation
 * contains collectives (MPI_Comm_split/MPI_Comm_dup).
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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ROCFFTMP) && defined(__parallel) && !defined(__CUFFTMP)

#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

typedef enum { ROCFFTMP_C2C, ROCFFTMP_R2C, ROCFFTMP_C2R } rocfftmp_type;

/* rocFFT's multi-rank all-to-all requires every rank in the plan communicator
 * to contribute a non-empty brick to both the input and the output field.  The
 * even split keeps every participating rank non-empty whenever n >= P, and
 * idle ranks are removed from the plan communicator via rocfftmp_effective_ranks
 * (see create_entry).  Both the plan layout and the *_distributed_sizes queries
 * must use this same policy so CP2K and rocFFT agree on the data distribution. */
static const bool rocfftmp_even_distribution = true;

/*******************************************************************************
 * \brief Brick layout of a distributed transform in rocFFT ordering.
 *
 * The boxes are given in rocFFT's column-major order (fastest axis first) and
 * include the batch dimension.  "Consumed" is the buffer this transform
 * reads, "produced" is what it writes.
 ******************************************************************************/
typedef struct {
  size_t in_lower[4], in_upper[4], in_stride[4];
  size_t out_lower[4], out_upper[4], out_stride[4];
  size_t dim_with_batch;
  int rank;
  int local0, local1;
  int n0, n1;
  int seg_in, seg_out;
  int host_last_in, host_last_out;
  bool is_r2c;
  size_t consumed_elems;
  size_t produced_elems;
  bool consumed_is_output;
} rocfftmp_layout;

typedef struct {
  bool used;
  /* False on ranks that are idle for this transform (they own no data in at
   * least one distributed dimension).  Such ranks keep a cached placeholder
   * so that their plan-cache lookups stay in lockstep with the active ranks,
   * but they never create a rocFFT plan. */
  bool active;
  int rank;
  int npts_global[3];
  rocfftmp_type type;
  bool direction;
  /* Group of the parent communicator, used as a cache key.  Communicator
   * handles (and their Fortran values) may be reused after MPI_Comm_free, but
   * a group stays valid and identifies the participating ranks. */
  MPI_Group group;
  /* Parent communicator handle that created this plan entry, used to release
   * only plans belonging to the communicator being torn down even when
   * another live communicator has the same rank group. */
  cp_mpi_comm_t parent_comm;
  /* Whether rocfft_plan_destroy() must be deferred to finalize because the
   * MPI runtime can leave stale GPU IPC mappings across buffer reuse. */
  bool defer_plan_destroy;
  cp_mpi_comm_t comm;
  rocfft_plan plan;
  rocfft_execution_info exec_info;
  rocfft_transform_type transform_type;
  /* Brick layout of this transform (see rocfftmp_layout). */
  rocfftmp_layout layout;
  /* For 3D C2C transforms the rocFFT g-space brick uses the distributed axis
   * as the fastest (contiguous) dimension, which avoids a very slow
   * uncoalesced kernel on large cubic grids.  The host layout keeps the
   * conventional CP2K ordering instead, so the two are bridged by a 2D
   * transpose. */
  bool fast_c2c_layout;
  /* Reusable host staging buffer. */
  char *ro;
  size_t ro_size;
  /* Reusable device staging buffers for the device interface.  These point
   * to the shared staging pool (see below) and are not owned by the entry. */
  void *dev_in;
  size_t dev_in_bytes;
  void *dev_out;
  size_t dev_out_bytes;
  bool uses_shared_staging;
  int *dev_map;
  size_t dev_map_elems;
  /* Number of transforms baked into the cached 2D maps, and whether the maps
   * have already been uploaded to the device. */
  int map_number_of_ffts;
  bool maps_uploaded;
} rocfftmp_plan_entry;

static rocfftmp_plan_entry plan_cache[FFT_GPU_MPI_PLAN_CACHE_SIZE];
static bool rocfftmp_finalizing = false;

/* Plans whose destruction must be deferred until finalize (see
 * rocfftmp_mpich_needs_deferred_destroy). */
typedef struct rocfftmp_retired_plan {
  rocfft_plan plan;
  struct rocfftmp_retired_plan *next;
} rocfftmp_retired_plan;
static rocfftmp_retired_plan *rocfftmp_retired_plans = NULL;

/* rocFFT's multi-rank all-to-all requires every rank of the plan communicator
 * to own a brick in both fields.  When a distributed dimension has fewer
 * points than ranks, the pencil split would hand some ranks an empty pencil,
 * which rocFFT cannot represent.  Such ranks are dropped from the plan
 * communicator instead: only the ranks that own data in every distributed
 * dimension take part in the rocFFT call, the remaining ("idle") ranks keep an
 * empty local buffer and do nothing.  Both the local sizes and the brick
 * description use the reduced rank count, so layout and plan stay consistent.
 */

/*******************************************************************************
 * \brief Number of ranks that can participate in a rocFFT plan.
 *
 * Every distributed dimension is split across the plan communicator, so the
 * communicator must not be larger than the smallest distributed dimension.
 * Ranks beyond that limit own no data and are left out of the plan.
 ******************************************************************************/
static int rocfftmp_effective_ranks(const int rank, const int npts_global[3],
                                    const rocfftmp_type type, const int P) {
  int n_out;
  if (rank == 3) {
    /* A 3D transform splits the input along axis 0 and the output along
     * axis 1; the half-spectrum of an R2C transform is along axis 2 and is
     * not distributed. */
    n_out = npts_global[1];
  } else if (type == ROCFFTMP_C2C) {
    n_out = npts_global[1];
  } else {
    /* 2D R2C/C2R distributes the output/input half-spectrum along axis 1. */
    n_out = npts_global[1] / 2 + 1;
  }
  int p = P;
  if (npts_global[0] < p)
    p = npts_global[0];
  if (n_out < p)
    p = n_out;
  return p > 0 ? p : 1;
}

/*******************************************************************************
 * \brief Report a rocFFT error without aborting; returns true on success.
 ******************************************************************************/
static bool rocfftmp_report(const rocfft_status result, const char *what) {
  if (result == rocfft_status_success)
    return true;
  fprintf(stderr, "rocFFT error %d in %s\n", (int)result, what);
  fflush(stderr);
  fft_log_printf("rocFFT error %d in %s\n", (int)result, what);
  return false;
}

/*******************************************************************************
 * \brief Report a HIP error without aborting; returns true on success.
 ******************************************************************************/
static bool rocfftmp_report_hip(const hipError_t result, const char *what) {
  if (result == hipSuccess)
    return true;
  fprintf(stderr, "HIP error %d (%s) in %s\n", (int)result,
          hipGetErrorString(result), what);
  fflush(stderr);
  fft_log_printf("HIP error %d (%s) in %s\n", (int)result,
                 hipGetErrorString(result), what);
  return false;
}

/*******************************************************************************
 * \brief Report an MPI error without aborting; returns true on success.
 ******************************************************************************/
static bool rocfftmp_report_mpi(const int result, const char *what) {
  if (result == MPI_SUCCESS)
    return true;
  fprintf(stderr, "MPI error %d in %s\n", result, what);
  fflush(stderr);
  fft_log_printf("MPI error %d in %s\n", result, what);
  return false;
}

/*******************************************************************************
 * \brief Check rocFFT return codes.
 ******************************************************************************/
static void rocfftmp_check(const rocfft_status result, const char *what) {
  if (!rocfftmp_report(result, what))
    cp_assert(0 && "rocFFT call failed.");
}

/*******************************************************************************
 * \brief Check HIP return codes.
 ******************************************************************************/
static void rocfftmp_check_hip(const hipError_t result, const char *what) {
  if (!rocfftmp_report_hip(result, what))
    cp_assert(0 && "HIP call failed.");
}

/*******************************************************************************
 * \brief Check MPI return codes.
 ******************************************************************************/
static void rocfftmp_check_mpi(const int result, const char *what) {
  if (!rocfftmp_report_mpi(result, what))
    cp_assert(0 && "MPI call failed.");
}

/*******************************************************************************
 * \brief Agree on a local success flag across a communicator.
 *
 * Plan creation may fail locally on a subset of ranks.  Before returning or
 * aborting, every rank must reach the same decision and must not enter later
 * collectives while a peer unwinds, otherwise the peers would hang waiting in
 * a collective.  Returns true only if all ranks passed true.
 ******************************************************************************/
static bool rocfftmp_agree_ok(const cp_mpi_comm_t comm, const bool local_ok,
                              const char *what) {
  int local = local_ok ? 1 : 0;
  int global = 0;
  if (!rocfftmp_report_mpi(
          MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, comm), what))
    return false;
  return global != 0;
}

/*******************************************************************************
 * \brief Fill the layout of the transposed pencil decomposition.
 ******************************************************************************/
static void rocfftmp_compute_layout(const int proc, const int P,
                                    const int npts_global[3],
                                    const rocfftmp_type type,
                                    const bool direction,
                                    rocfftmp_layout *layout) {
  const int common_type =
      (type == ROCFFTMP_C2C)
          ? FFT_GPU_MPI_C2C
          : ((type == ROCFFTMP_R2C) ? FFT_GPU_MPI_R2C : FFT_GPU_MPI_C2R);
  fft_gpu_mpi_layout base;
  fft_gpu_mpi_compute_layout(npts_global, common_type, direction, P, proc,
                             rocfftmp_even_distribution, &base);

  layout->rank = base.rank;
  layout->dim_with_batch = (size_t)base.rank + 1;
  layout->local0 = base.local0;
  layout->local1 = base.local1;
  layout->n0 = base.n0;
  layout->n1 = base.n1;
  layout->seg_in = base.seg_in;
  layout->seg_out = base.seg_out;
  layout->host_last_in = base.host_last_in;
  layout->host_last_out = base.host_last_out;
  layout->is_r2c = base.is_r2c;
  layout->consumed_elems = base.consumed_elems;
  layout->produced_elems = base.produced_elems;
  layout->consumed_is_output = base.consumed_is_output;

  const int local0_start = base.local0_start;
  const int local0 = base.local0;
  const int local1_start = base.local1_start;
  const int local1 = base.local1;
  const size_t in_elems = base.in_elems;
  const size_t out_elems = base.out_elems;

  if (base.rank == 3) {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;
    const int seg = (type == ROCFFTMP_C2C) ? n2 : n2c;

    /* Input brick: distributed along CP2K axis 0 (rocFFT dim 2). */
    layout->in_lower[0] = 0;
    layout->in_lower[1] = 0;
    layout->in_lower[2] = (size_t)local0_start;
    layout->in_lower[3] = 0;
    layout->in_upper[0] = (size_t)n2;
    layout->in_upper[1] = (size_t)n1;
    layout->in_upper[2] = (size_t)(local0_start + local0);
    layout->in_upper[3] = 1;
    layout->in_stride[0] = 1;
    layout->in_stride[1] = (size_t)n2;
    layout->in_stride[2] = (size_t)n1 * (size_t)n2;
    layout->in_stride[3] = in_elems;

    /* Output brick: distributed along CP2K axis 1 (rocFFT dim 1). */
    layout->out_lower[0] = 0;
    layout->out_lower[1] = (size_t)local1_start;
    layout->out_lower[2] = 0;
    layout->out_lower[3] = 0;
    layout->out_upper[0] = (size_t)seg;
    layout->out_upper[1] = (size_t)(local1_start + local1);
    layout->out_upper[2] = (size_t)n0;
    layout->out_upper[3] = 1;
    if (type == ROCFFTMP_C2C) {
      /* Store the distributed axis (CP2K axis 1) contiguously:
       * layout [n0][seg][local1].  rocFFT otherwise chooses a final
       * Stockham kernel with a huge stride along the non-contiguous axis,
       * which is very slow on large grids. */
      layout->out_stride[0] = (size_t)local1;
      layout->out_stride[1] = 1;
      layout->out_stride[2] = (size_t)seg * (size_t)local1;
    } else {
      layout->out_stride[0] = 1;
      layout->out_stride[1] = (size_t)seg;
      layout->out_stride[2] = (size_t)seg * (size_t)local1;
    }
    layout->out_stride[3] = out_elems;
  } else {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];

    /* Input brick: distributed along CP2K axis 0 (rocFFT dim 1). */
    layout->in_lower[0] = 0;
    layout->in_lower[1] = (size_t)local0_start;
    layout->in_lower[2] = 0;
    layout->in_upper[0] = (size_t)n1;
    layout->in_upper[1] = (size_t)(local0_start + local0);
    layout->in_upper[2] = 1;
    layout->in_stride[0] = 1;
    layout->in_stride[1] = (size_t)n1;
    layout->in_stride[2] = in_elems;

    /* Output brick: distributed along CP2K axis 1 (rocFFT dim 0). */
    layout->out_lower[0] = (size_t)local1_start;
    layout->out_lower[1] = 0;
    layout->out_lower[2] = 0;
    layout->out_upper[0] = (size_t)(local1_start + local1);
    layout->out_upper[1] = (size_t)n0;
    layout->out_upper[2] = 1;
    layout->out_stride[0] = 1;
    layout->out_stride[1] = (size_t)local1;
    layout->out_stride[2] = out_elems;
  }
}

/*******************************************************************************
 * \brief Remember a rocFFT plan whose buffers must not be freed yet.
 ******************************************************************************/
static void rocfftmp_defer_plan_destroy(const rocfft_plan plan) {
  rocfftmp_retired_plan *node = malloc(sizeof(*node));
  cp_assert(node != NULL && "Failed to defer rocFFT plan destruction.");
  node->plan = plan;
  node->next = rocfftmp_retired_plans;
  rocfftmp_retired_plans = node;
}

/*******************************************************************************
 * \brief Destroy all plans kept alive until finalize.
 ******************************************************************************/
static void rocfftmp_destroy_retired_plans(void) {
  bool ok = true;
  while (rocfftmp_retired_plans != NULL) {
    rocfftmp_retired_plan *node = rocfftmp_retired_plans;
    rocfftmp_retired_plans = node->next;
    if (!rocfftmp_report(rocfft_plan_destroy(node->plan),
                         "rocfft_plan_destroy (retired)"))
      ok = false;
    free(node);
  }
  cp_assert(ok && "rocFFTMp retired plan destruction failed.");
}

/*******************************************************************************
 * \brief Release the resources owned by a plan cache entry.
 ******************************************************************************/
static void rocfftmp_release_entry(void *entry,
                                   const bool defer_plan_destroy) {
  rocfftmp_plan_entry *e = (rocfftmp_plan_entry *)entry;
  if (!e->used)
    return;
  /* Plan eviction/cleanup always runs under execute_lock, and every execution
   * drains its stream before releasing that lock, so no transform can still
   * reference this plan.  Keep unwinding all remaining resources even if one
   * cleanup call fails, then report the failure once. */
  bool ok = true;
  if (e->exec_info != NULL &&
      !rocfftmp_report(rocfft_execution_info_destroy(e->exec_info),
                       "rocfft_execution_info_destroy"))
    ok = false;
  if (e->plan != NULL) {
    if (defer_plan_destroy)
      rocfftmp_defer_plan_destroy(e->plan);
    else if (!rocfftmp_report(rocfft_plan_destroy(e->plan),
                              "rocfft_plan_destroy"))
      ok = false;
    e->plan = NULL;
  }
  if (e->comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&e->comm);
  if (!rocfftmp_report_mpi(MPI_Group_free(&e->group), "MPI_Group_free"))
    ok = false;
  if (!e->uses_shared_staging) {
    if (e->ro != NULL)
      offload_host_free(e->ro);
    if (e->dev_in != NULL &&
        !rocfftmp_report_hip(hipFree(e->dev_in), "hipFree (dev_in)"))
      ok = false;
    if (e->dev_out != NULL &&
        !rocfftmp_report_hip(hipFree(e->dev_out), "hipFree (dev_out)"))
      ok = false;
  }
  if (e->dev_map != NULL &&
      !rocfftmp_report_hip(hipFree(e->dev_map), "hipFree (dev_map)"))
    ok = false;
  cp_assert(ok && "rocFFTMp plan destruction failed.");
}

/*******************************************************************************
 * \brief Drop a plan cache entry.
 ******************************************************************************/
static void rocfftmp_free_entry(void *entry) {
  rocfftmp_plan_entry *e = (rocfftmp_plan_entry *)entry;
  rocfftmp_release_entry(entry,
                         e->defer_plan_destroy && !rocfftmp_finalizing);
}

/*******************************************************************************
 * \brief Whether rocFFT plans must be kept alive until finalize.
 *
 * MPICH's CH4 GPU IPC handle cache for HIP is not invalidated when a GPU
 * buffer is freed directly with hipFree.  If a later rocFFT plan reuses the
 * same device address, peers can keep using a stale IPC mapping and fail in
 * MPICH/yaksa.  If the user explicitly disabled that cache, or if there is no
 * peer rank in the communicator, the plan can be destroyed immediately.
 * Otherwise free the plan's non-rocFFT resources now and defer the final
 * rocfft_plan_destroy() to finalize, when no further GPU-aware MPI traffic can
 * hit a stale mapping.
 ******************************************************************************/
static bool rocfftmp_mpich_needs_deferred_destroy(
    const cp_mpi_comm_t comm) {
#if defined(MPICH)
  if (cp_mpi_comm_size(comm) <= 1)
    return false;
  static const char *const env_names[] = {
      "MPICH_CH4_IPC_GPU_HANDLE_CACHE",
      "MPIR_PARAM_CH4_IPC_GPU_HANDLE_CACHE",
      "MPIR_CVAR_CH4_IPC_GPU_HANDLE_CACHE"};
  const char *mode = NULL;
  for (size_t i = 0; i < sizeof(env_names) / sizeof(env_names[0]); i++) {
    const char *value = getenv(env_names[i]);
    if (value != NULL)
      mode = value;
  }
  return !(mode != NULL && strcmp(mode, "disabled") == 0);
#else
  (void)comm;
  return false;
#endif
}

/*******************************************************************************
 * \brief Whether a plan cache entry matches the given transform.
 ******************************************************************************/
typedef struct {
  int rank;
  const int *npts_global;
  rocfftmp_type type;
  bool direction;
  MPI_Group group;
  cp_mpi_comm_t comm;
  int proc;
  int P;
  int P_eff;
  bool active;
} rocfftmp_plan_ctx;

static bool rocfftmp_plan_matches(const void *entry, void *ctx) {
  const rocfftmp_plan_entry *e = (const rocfftmp_plan_entry *)entry;
  const rocfftmp_plan_ctx *key = (const rocfftmp_plan_ctx *)ctx;
  if (!e->used || e->rank != key->rank || e->type != key->type)
    return false;
  if (key->type == ROCFFTMP_C2C && e->direction != key->direction)
    return false;
  int group_cmp = 0;
  rocfftmp_check_mpi(MPI_Group_compare(e->group, key->group, &group_cmp),
                     "MPI_Group_compare");
  if (group_cmp != MPI_IDENT)
    return false;
  for (int d = 0; d < key->rank; d++) {
    if (e->npts_global[d] != key->npts_global[d])
      return false;
  }
  return true;
}

static fft_gpu_mpi_plan_cache plan_cache_obj = {
    .entries = (char *)plan_cache,
    .entry_size = sizeof(rocfftmp_plan_entry),
    .capacity = FFT_GPU_MPI_PLAN_CACHE_SIZE,
    .matches = rocfftmp_plan_matches,
    .destroy = rocfftmp_free_entry,
};

/*******************************************************************************
 * \brief Serialize plan-cache lookup and creation within this process.
 ******************************************************************************/
/* Shared staging pool for all distributed executions of this process.
 * The per-plan staging buffers (device input/output and the pinned host
 * buffer) used to be retained by every cached plan entry, so with several
 * cached transforms their aggregate device footprint grew linearly with the
 * cache occupancy and could exhaust the device memory pool.  Executions are
 * serialized by the caller (single driver thread, one stream), so a single
 * grow-only buffer per role suffices and bounds the staging footprint to the
 * largest single transform. */
static void *rocfftmp_staging_dev_in = NULL;
static size_t rocfftmp_staging_dev_in_bytes = 0;
static void *rocfftmp_staging_dev_out = NULL;
static size_t rocfftmp_staging_dev_out_bytes = 0;
static char *rocfftmp_staging_ro = NULL;
static size_t rocfftmp_staging_ro_bytes = 0;

/* Dedicated non-blocking stream for the host-buffer interface.  Using an
 * explicit stream avoids implicit synchronization with the legacy default
 * stream; the plan's execution info is bound to it in rocfftmp_execute(). */
static hipStream_t rocfftmp_host_stream = NULL;

/* Serialize plan-cache access/collectives, staging buffers and executions. */
static fft_gpu_mpi_lock execute_lock;

static void *rocfftmp_ensure_staging_dev(void **shared, size_t *shared_bytes,
                                         const size_t bytes, bool *ok) {
  if (*shared_bytes >= bytes)
    return *shared;
  /* All executions drain their stream before releasing execute_lock, so no
   * transform can still reference the old staging buffer here. */
  if (*shared != NULL) {
    if (!rocfftmp_report_hip(hipFree(*shared), "hipFree (staging buffer)")) {
      *ok = false;
      return NULL;
    }
    *shared = NULL;
    *shared_bytes = 0;
  }
  if (!rocfftmp_report_hip(hipMalloc(shared, bytes),
                           "hipMalloc (staging buffer)")) {
    *ok = false;
    return NULL;
  }
  *shared_bytes = bytes;
  return *shared;
}

static void rocfftmp_create_entry(void *entry_ptr, void *ctx_ptr,
                                  const bool participate_only) {
  rocfftmp_plan_entry *e = (rocfftmp_plan_entry *)entry_ptr;
  rocfftmp_plan_ctx *ctx = (rocfftmp_plan_ctx *)ctx_ptr;
  const int rank = ctx->rank;
  const int *npts_global = ctx->npts_global;
  const rocfftmp_type type = ctx->type;
  const bool direction = ctx->direction;
  const cp_mpi_comm_t comm = ctx->comm;
  const int P = ctx->P;
  const int proc = ctx->proc;
  const int P_eff = ctx->P_eff;
  const bool active = ctx->active;

  if (!participate_only) {
    e->used = true;
    e->active = active;
    e->rank = rank;
    for (int d = 0; d < rank; d++)
      e->npts_global[d] = npts_global[d];
    e->type = type;
    e->direction = direction;
    /* Take ownership of the group copy so it survives a free of the parent
     * communicator. */
    e->group = ctx->group;
    e->parent_comm = comm;
    e->defer_plan_destroy = rocfftmp_mpich_needs_deferred_destroy(comm);
  }

  bool ok = true;
  rocfft_plan_description desc = NULL;
  rocfft_field infield = NULL, outfield = NULL;
  rocfft_brick inbrick = NULL, outbrick = NULL;
  cp_mpi_comm_t plan_comm = cp_mpi_get_comm_null();
  bool plan_comm_stored = false;
  rocfft_plan dummy_plan = NULL;

  const rocfft_transform_type transform_type =
      (type == ROCFFTMP_C2C)
          ? (direction ? rocfft_transform_type_complex_forward
                       : rocfft_transform_type_complex_inverse)
          : ((type == ROCFFTMP_R2C) ? rocfft_transform_type_real_forward
                                    : rocfft_transform_type_real_inverse);

  /* The plan must outlive the parent communicator, which the caller may free
   * and whose handle may then be reused, so it always gets its own
   * communicator.  When some ranks would own an empty pencil, reduce it to the
   * ranks that own data: MPI_Comm_split is collective over the full
   * communicator, so every rank (active or idle, creating or merely
   * participating) takes part here, and idle ranks receive a null
   * communicator. */
  if (P_eff < P) {
    if (!rocfftmp_report_mpi(
            MPI_Comm_split(comm, active ? 0 : MPI_UNDEFINED, proc, &plan_comm),
            "MPI_Comm_split"))
      ok = false;
  } else {
    if (!rocfftmp_report_mpi(MPI_Comm_dup(comm, &plan_comm), "MPI_Comm_dup"))
      ok = false;
  }
  if (!participate_only) {
    e->comm = plan_comm;
    plan_comm_stored = (plan_comm != cp_mpi_get_comm_null());
  }
  /* Do not enter later creation collectives unless all ranks succeeded. */
  ok = rocfftmp_agree_ok(comm, ok, "MPI_Allreduce (rocFFTMp comm setup)");
  if (!ok)
    goto create_cleanup;

  rocfftmp_layout layout;
  size_t lengths[3] = {0, 0, 0};
  if (active) {
    rocfftmp_compute_layout(proc, P_eff, npts_global, type, direction,
                            &layout);
    cp_assert(layout.local0 > 0 && layout.local1 > 0 &&
              "rocFFTMp active rank must own a non-empty pencil");
    if (!participate_only) {
      e->layout = layout;
      e->rank = layout.rank;
      e->fast_c2c_layout = (e->rank == 3 && type == ROCFFTMP_C2C);
      e->transform_type = transform_type;
    }

    int dev = offload_get_chosen_device();
    if (dev < 0)
      dev = 0;

    /* Lengths are given in rocFFT order: dimension 0 is CP2K's last
     * (fastest) axis. */
    if (layout.rank == 3) {
      lengths[0] = (size_t)npts_global[2];
      lengths[1] = (size_t)npts_global[1];
      lengths[2] = (size_t)npts_global[0];
    } else {
      lengths[0] = (size_t)npts_global[1];
      lengths[1] = (size_t)npts_global[0];
    }

    if (!rocfftmp_report(rocfft_plan_description_create(&desc),
                         "rocfft_plan_description_create")) {
      ok = false;
    }
    if (ok) {
      cp_mpi_comm_t *comm_arg =
          plan_comm_stored ? &e->comm : &plan_comm;
      if (!rocfftmp_report(
              rocfft_plan_description_set_comm(desc, rocfft_comm_mpi,
                                               (void *)comm_arg),
              "rocfft_plan_description_set_comm")) {
        ok = false;
      }
    }

    rocfft_array_type in_type = rocfft_array_type_complex_interleaved;
    rocfft_array_type out_type = rocfft_array_type_complex_interleaved;
    if (type == ROCFFTMP_R2C) {
      in_type = rocfft_array_type_real;
      /* The real-forward transform produces a half-spectrum along the fastest
       * axis, i.e. rocFFT's hermitian storage, not a full complex array. */
      out_type = rocfft_array_type_hermitian_interleaved;
    } else if (type == ROCFFTMP_C2R) {
      /* Real-inverse reads the half-spectrum produced by a previous R2C. */
      in_type = rocfft_array_type_hermitian_interleaved;
      out_type = rocfft_array_type_real;
    }
    if (ok && !rocfftmp_report(
                  rocfft_plan_description_set_data_layout(
                      desc, in_type, out_type, NULL, NULL, 0, NULL, 0, 0, NULL,
                      0),
                  "rocfft_plan_description_set_data_layout")) {
      ok = false;
    }

    /* Whichever layout this transform consumes is the input field; the other
     * one is the output field. */
    const size_t *cons_lower =
        layout.consumed_is_output ? layout.out_lower : layout.in_lower;
    const size_t *cons_upper =
        layout.consumed_is_output ? layout.out_upper : layout.in_upper;
    const size_t *cons_stride =
        layout.consumed_is_output ? layout.out_stride : layout.in_stride;
    const size_t *prod_lower =
        layout.consumed_is_output ? layout.in_lower : layout.out_lower;
    const size_t *prod_upper =
        layout.consumed_is_output ? layout.in_upper : layout.out_upper;
    const size_t *prod_stride =
        layout.consumed_is_output ? layout.in_stride : layout.out_stride;

    if (ok &&
        (!rocfftmp_report(rocfft_field_create(&infield),
                          "rocfft_field_create") ||
         !rocfftmp_report(rocfft_field_create(&outfield),
                          "rocfft_field_create") ||
         !rocfftmp_report(rocfft_brick_create(&inbrick, cons_lower, cons_upper,
                                              cons_stride,
                                              layout.dim_with_batch, dev),
                          "rocfft_brick_create") ||
         !rocfftmp_report(rocfft_brick_create(&outbrick, prod_lower,
                                              prod_upper, prod_stride,
                                              layout.dim_with_batch, dev),
                          "rocfft_brick_create") ||
         !rocfftmp_report(rocfft_field_add_brick(infield, inbrick),
                          "rocfft_field_add_brick") ||
         !rocfftmp_report(rocfft_field_add_brick(outfield, outbrick),
                          "rocfft_field_add_brick") ||
         !rocfftmp_report(rocfft_plan_description_add_infield(desc, infield),
                          "rocfft_plan_description_add_infield") ||
         !rocfftmp_report(rocfft_plan_description_add_outfield(desc, outfield),
                          "rocfft_plan_description_add_outfield"))) {
      ok = false;
    }
  }
  /* All ranks (including idle ones) must agree before entering the collective
   * rocfft_plan_create(). */
  ok = rocfftmp_agree_ok(comm, ok, "MPI_Allreduce (rocFFTMp field setup)");
  if (!ok)
    goto create_cleanup;

  if (active) {
    if (!participate_only) {
      if (!rocfftmp_report(rocfft_plan_create(&e->plan,
                                              rocfft_placement_notinplace,
                                              transform_type,
                                              rocfft_precision_double,
                                              (size_t)layout.rank, lengths, 1,
                                              desc),
                           "rocfft_plan_create")) {
        ok = false;
      } else if (!rocfftmp_report(rocfft_execution_info_create(&e->exec_info),
                                  "rocfft_execution_info_create")) {
        ok = false;
      }
    } else {
      if (!rocfftmp_report(rocfft_plan_create(&dummy_plan,
                                              rocfft_placement_notinplace,
                                              transform_type,
                                              rocfft_precision_double,
                                              (size_t)layout.rank, lengths, 1,
                                              desc),
                           "rocfft_plan_create (dummy)")) {
        ok = false;
      }
    }
  }

create_cleanup:
  if (inbrick != NULL &&
      !rocfftmp_report(rocfft_brick_destroy(inbrick),
                       "rocfft_brick_destroy"))
    ok = false;
  if (outbrick != NULL &&
      !rocfftmp_report(rocfft_brick_destroy(outbrick),
                       "rocfft_brick_destroy"))
    ok = false;
  if (infield != NULL &&
      !rocfftmp_report(rocfft_field_destroy(infield),
                       "rocfft_field_destroy"))
    ok = false;
  if (outfield != NULL &&
      !rocfftmp_report(rocfft_field_destroy(outfield),
                       "rocfft_field_destroy"))
    ok = false;
  if (desc != NULL &&
      !rocfftmp_report(rocfft_plan_description_destroy(desc),
                       "rocfft_plan_description_destroy"))
    ok = false;
  if (participate_only && dummy_plan != NULL) {
    if (!rocfftmp_report(rocfft_plan_destroy(dummy_plan),
                         "rocfft_plan_destroy (dummy)"))
      ok = false;
    dummy_plan = NULL;
  }
  /* Let cleanup-only errors participate in the same communicator-wide
   * decision before anyone returns or aborts. */
  ok = rocfftmp_agree_ok(comm, ok, "MPI_Allreduce (rocFFTMp cleanup)");
  if (!ok) {
    /* Unwind every resource that was already allocated before aborting. */
    if (participate_only) {
      if (dummy_plan != NULL)
        rocfftmp_report(rocfft_plan_destroy(dummy_plan),
                        "rocfft_plan_destroy (dummy)");
      if (plan_comm != cp_mpi_get_comm_null())
        cp_mpi_comm_free(&plan_comm);
    } else {
      if (e->exec_info != NULL) {
        rocfftmp_report(rocfft_execution_info_destroy(e->exec_info),
                        "rocfft_execution_info_destroy");
        e->exec_info = NULL;
      }
      if (e->plan != NULL) {
        rocfftmp_report(rocfft_plan_destroy(e->plan), "rocfft_plan_destroy");
        e->plan = NULL;
      }
      if (e->group != MPI_GROUP_NULL) {
        rocfftmp_report_mpi(MPI_Group_free(&e->group), "MPI_Group_free");
        e->group = MPI_GROUP_NULL;
      }
      if (plan_comm_stored) {
        if (e->comm != cp_mpi_get_comm_null())
          cp_mpi_comm_free(&e->comm);
      } else if (plan_comm != cp_mpi_get_comm_null()) {
        cp_mpi_comm_free(&plan_comm);
      }
      e->comm = cp_mpi_get_comm_null();
      e->used = false;
    }
    cp_assert(0 && "rocFFTMp plan creation failed.");
  }
  if (participate_only) {
    if (plan_comm != cp_mpi_get_comm_null())
      cp_mpi_comm_free(&plan_comm);
    return;
  }
  if (!plan_comm_stored && plan_comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&plan_comm);
}

static rocfftmp_plan_entry *rocfftmp_get_plan(const int rank,
                                              const int npts_global[3],
                                              const rocfftmp_type type,
                                              const bool direction,
                                              const cp_mpi_comm_t comm) {
  fft_gpu_mpi_lock_acquire(&execute_lock);
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);
  const int P_eff = rocfftmp_effective_ranks(rank, npts_global, type, P);
  const bool active = (proc < P_eff);

  /* Identify the parent communicator by its group rather than by its handle:
   * handles are process-local and may be reused after MPI_Comm_free, which
   * would otherwise make the plan cache diverge between ranks. */
  MPI_Group cur_group = MPI_GROUP_NULL;
  rocfftmp_check_mpi(MPI_Comm_group(comm, &cur_group), "MPI_Comm_group");

  rocfftmp_plan_ctx ctx = {.rank = rank,
                           .npts_global = npts_global,
                           .type = type,
                           .direction = direction,
                           .group = cur_group,
                           .comm = comm,
                           .proc = proc,
                           .P = P,
                           .P_eff = P_eff,
                           .active = active};
  rocfftmp_plan_entry *e =
      (rocfftmp_plan_entry *)fft_gpu_mpi_get_or_create_plan(
          &plan_cache_obj, comm, rocfftmp_create_entry, &ctx);
  /* On a miss the entry took ownership of cur_group; on a hit it is ours to
   * release. */
  if (e->group != cur_group)
    rocfftmp_check_mpi(MPI_Group_free(&cur_group), "MPI_Group_free");
  fft_gpu_mpi_lock_release(&execute_lock);
  return e;
}

/*******************************************************************************
 * \brief Execute a (possibly batched) distributed FFT through rocFFT using
 *        host buffers.
 ******************************************************************************/
static void rocfftmp_execute(const int rank, const int npts_global[3],
                             const rocfftmp_type type, const bool direction,
                             const int number_of_ffts, const cp_mpi_comm_t comm,
                             void *grid_in, void *grid_out) {
  if (npts_global[0] == 0 || npts_global[1] == 0 ||
      (rank == 3 && npts_global[2] == 0) || number_of_ffts == 0)
    return;

  /* Hold the operation lock across staging setup, execution, and unpacking:
   * the staging buffers and plan-cache state are process-global. */
  fft_gpu_mpi_lock_acquire(&execute_lock);
  rocfftmp_plan_entry *e =
      rocfftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return; /* idle rank: owns no data in this transform */
  }
  bool ok = true;
  const size_t consumed_esize =
      (type == ROCFFTMP_R2C) ? sizeof(double) : sizeof(double complex);
  const size_t produced_esize =
      (type == ROCFFTMP_C2R) ? sizeof(double) : sizeof(double complex);

  const bool consumed_dim1 = e->layout.consumed_is_output;
  const bool produced_dim1 = !e->layout.consumed_is_output;
  const bool dim3 = (e->rank == 3);

  const size_t max_elems = (e->layout.consumed_elems > e->layout.produced_elems)
                               ? e->layout.consumed_elems
                               : e->layout.produced_elems;
  const size_t ro_bytes = max_elems * sizeof(double complex);
  fft_gpu_mpi_ensure_host_buffer(&rocfftmp_staging_ro,
                                 &rocfftmp_staging_ro_bytes, ro_bytes);
  e->ro = rocfftmp_staging_ro;
  e->ro_size = rocfftmp_staging_ro_bytes;
  e->uses_shared_staging = true;
  char *ro = e->ro;

  const size_t in_bytes = e->layout.consumed_elems *
                          ((type == ROCFFTMP_R2C) ? 1u : 2u) * sizeof(double);
  const size_t out_bytes = e->layout.produced_elems *
                           ((type == ROCFFTMP_C2R) ? 1u : 2u) * sizeof(double);
  e->dev_in = rocfftmp_ensure_staging_dev(
      &rocfftmp_staging_dev_in, &rocfftmp_staging_dev_in_bytes, in_bytes, &ok);
  if (ok) {
    e->dev_in_bytes = rocfftmp_staging_dev_in_bytes;
    e->dev_out = rocfftmp_ensure_staging_dev(
        &rocfftmp_staging_dev_out, &rocfftmp_staging_dev_out_bytes, out_bytes,
        &ok);
  }
  if (ok)
    e->dev_out_bytes = rocfftmp_staging_dev_out_bytes;
  e->uses_shared_staging = true;

  if (ok && rocfftmp_host_stream == NULL) {
    if (!rocfftmp_report_hip(
            hipStreamCreateWithFlags(&rocfftmp_host_stream,
                                     hipStreamNonBlocking),
            "hipStreamCreateWithFlags (host stream)"))
      ok = false;
  }
  hipStream_t s = rocfftmp_host_stream;
  if (ok && !rocfftmp_report(
                rocfft_execution_info_set_stream(e->exec_info, (void *)s),
                "rocfft_execution_info_set_stream"))
    ok = false;

  for (int b = 0; ok && b < number_of_ffts; b++) {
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
          .fast_layout = e->fast_c2c_layout,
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

    if (!rocfftmp_report_hip(
            hipMemcpyAsync(e->dev_in, ro, in_bytes, hipMemcpyHostToDevice, s),
            "hipMemcpyAsync (H2D)")) {
      ok = false;
      break;
    }
    /* rocFFTMp does not order its first phase after the execution-info stream,
     * so the staging upload must complete before rocfft_execute starts. */
    if (!rocfftmp_report_hip(hipStreamSynchronize(s),
                             "hipStreamSynchronize (H2D)")) {
      ok = false;
      break;
    }
    void *inbuf[1] = {e->dev_in};
    void *outbuf[1] = {e->dev_out};
    if (!rocfftmp_report(rocfft_execute(e->plan, inbuf, outbuf, e->exec_info),
                         "rocfft_execute")) {
      ok = false;
      break;
    }
    if (!rocfftmp_report_hip(
            hipMemcpyAsync(ro, e->dev_out, out_bytes, hipMemcpyDeviceToHost,
                           s),
            "hipMemcpyAsync (D2H)")) {
      ok = false;
      break;
    }
    if (!rocfftmp_report_hip(hipStreamSynchronize(s),
                             "hipStreamSynchronize (D2H)")) {
      ok = false;
      break;
    }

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
          .fast_layout = e->fast_c2c_layout,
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
  /* Every batch waits for its D2H copy before unpacking, so the stream is
   * already idle here; no additional trailing synchronization is needed. */
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "rocFFTMp host execution failed.");
}

/*******************************************************************************
 * \brief Common implementation of the distributed sizes routines.
 ******************************************************************************/
static ptrdiff_t rocfftmp_sizes_impl(const int rank, const int npts_global[3],
                               const int number_of_ffts, const bool r2c,
                               const cp_mpi_comm_t comm, int *local_n0,
                               int *local_n0_start, int *local_n1,
                               int *local_n1_start) {
  const int P = cp_mpi_comm_size(comm);
  const rocfftmp_type type =
      (rank == 3) ? ROCFFTMP_C2C : (r2c ? ROCFFTMP_R2C : ROCFFTMP_C2C);
  const int P_eff = rocfftmp_effective_ranks(rank, npts_global, type, P);
  return fft_gpu_mpi_sizes_impl(rank, npts_global, number_of_ffts, r2c, comm,
                                P_eff, rocfftmp_even_distribution, local_n0,
                                local_n0_start, local_n1, local_n1_start);
}

/* ------------------------------------------------------------------------- */
/* Public interface                                                          */
/* ------------------------------------------------------------------------- */

/*******************************************************************************
 * \brief Initialize the rocFFT distributed FFT backend.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_init_lib(void) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1)
    return 1;
  if (offload_get_chosen_device() >= 0)
    offload_activate_chosen_device();
  rocfftmp_check(rocfft_setup(), "rocfft_setup");
  fft_gpu_mpi_lock_init(&execute_lock);
  /* Clear rather than reset in case initialization is repeated: destroy pins
   * any leftover plans/communicators/groups before zeroing the entries. */
  rocfftmp_finalizing = true;
  fft_gpu_mpi_plan_cache_clear(&plan_cache_obj);
  rocfftmp_destroy_retired_plans();
  rocfftmp_finalizing = false;
  return 0;
}

/*******************************************************************************
 * \brief Finalize the rocFFT distributed FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {
  fft_gpu_mpi_lock_acquire(&execute_lock);
  rocfftmp_finalizing = true;
  fft_gpu_mpi_plan_cache_clear(&plan_cache_obj);
  rocfftmp_destroy_retired_plans();
  rocfftmp_finalizing = false;
  /* Make sure no stream is still using the shared staging buffers. */
  if (rocfftmp_host_stream != NULL) {
    rocfftmp_check_hip(hipStreamSynchronize(rocfftmp_host_stream),
                       "hipStreamSynchronize (host stream)");
    rocfftmp_check_hip(hipStreamDestroy(rocfftmp_host_stream),
                       "hipStreamDestroy (host stream)");
    rocfftmp_host_stream = NULL;
  }
  /* Conservative final drain before releasing the process-wide staging pool. */
  rocfftmp_check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  if (rocfftmp_staging_dev_in != NULL)
    rocfftmp_check_hip(hipFree(rocfftmp_staging_dev_in),
                       "hipFree (staging buffer)");
  if (rocfftmp_staging_dev_out != NULL)
    rocfftmp_check_hip(hipFree(rocfftmp_staging_dev_out),
                       "hipFree (staging buffer)");
  if (rocfftmp_staging_ro != NULL)
    offload_host_free(rocfftmp_staging_ro);
  rocfftmp_staging_dev_in = NULL;
  rocfftmp_staging_dev_in_bytes = 0;
  rocfftmp_staging_dev_out = NULL;
  rocfftmp_staging_dev_out_bytes = 0;
  rocfftmp_staging_ro = NULL;
  rocfftmp_staging_ro_bytes = 0;
  fft_gpu_mpi_lock_release(&execute_lock);
  fft_gpu_mpi_lock_destroy(&execute_lock);
  rocfft_cleanup();
}

/*******************************************************************************
 * \brief Release cached plans created with the given parent communicator.
 ******************************************************************************/
void fft_gpu_mpi_release_comm_plans(const cp_mpi_comm_t comm) {
  if (!execute_lock.initialized || comm == cp_mpi_get_comm_null())
    return;
  fft_gpu_mpi_lock_acquire(&execute_lock);
  for (int i = 0; i < plan_cache_obj.capacity; i++) {
    char *entry = plan_cache_obj.entries + (size_t)i * plan_cache_obj.entry_size;
    rocfftmp_plan_entry *e = (rocfftmp_plan_entry *)entry;
    if (!e->used || e->parent_comm != comm)
      continue;
    rocfftmp_release_entry(entry, e->defer_plan_destroy);
    memset(entry, 0, plan_cache_obj.entry_size);
  }
  plan_cache_obj.oldest = 0;
  plan_cache_obj.last = NULL;
  fft_gpu_mpi_lock_release(&execute_lock);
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
  rocfftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                    ROCFFTMP_C2C, direction, comm);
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
  rocfftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                    ROCFFTMP_R2C, true, comm);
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
  rocfftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                    ROCFFTMP_C2R, false, comm);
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
  rocfftmp_get_plan(3, npts_global, ROCFFTMP_C2C, direction, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_r2c_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double *restrict grid_in, double complex *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  rocfftmp_get_plan(3, npts_global, ROCFFTMP_R2C, true, comm);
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
  rocfftmp_get_plan(3, npts_global, ROCFFTMP_C2R, false, comm);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction, const int npts_global[2],
                                const int number_of_ffts,
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  rocfftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   ROCFFTMP_C2C, direction, number_of_ffts, comm, grid_in,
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
  rocfftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   ROCFFTMP_R2C, true, number_of_ffts, comm, grid_in, grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  rocfftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   ROCFFTMP_C2R, false, number_of_ffts, comm, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Ensure the 2D device index maps are built and uploaded.
 ******************************************************************************/
static bool rocfftmp_ensure_maps(rocfftmp_plan_entry *e,
                                 const int number_of_ffts,
                                 const bool consumed_dim1,
                                 const bool produced_dim1,
                                 const size_t in_elems, const size_t out_elems,
                                 const size_t max_elems, const hipStream_t s) {
  if (e->dev_map_elems < max_elems) {
    if (e->dev_map != NULL) {
      /* Previous executions drained their stream under execute_lock before
       * releasing it, so no stream still references the old index maps. */
      if (!rocfftmp_report_hip(hipFree(e->dev_map), "hipFree (map)"))
        return false;
      e->dev_map = NULL;
      e->dev_map_elems = 0;
    }
    if (!rocfftmp_report_hip(
            hipMalloc((void **)&e->dev_map, 2 * max_elems * sizeof(int)),
            "hipMalloc")) {
      e->maps_uploaded = false;
      return false;
    }
    e->dev_map_elems = max_elems;
    e->maps_uploaded = false;
  }
  int *dev_map_in = e->dev_map;
  int *dev_map_out = e->dev_map + max_elems;
  if (!e->maps_uploaded || e->map_number_of_ffts != number_of_ffts) {
    /* The per-batch maps only differ by a constant offset, so build them once
     * (batch 0) and add the batch index inside the gather/scatter kernels. */
    int *map = (int *)malloc(max_elems * sizeof(int));
    cp_assert(map != NULL);
    if (consumed_dim1) {
      fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                 e->layout.seg_out, e->layout.host_last_out, 0,
                                 number_of_ffts, false);
    } else {
      fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                 e->layout.seg_in, e->layout.host_last_in, 0,
                                 number_of_ffts, false);
    }
    if (!rocfftmp_report_hip(
            hipMemcpyAsync(dev_map_in, map, in_elems * sizeof(int),
                           hipMemcpyHostToDevice, s),
            "hipMemcpyAsync (map in)")) {
      free(map);
      e->maps_uploaded = false;
      return false;
    }

    if (produced_dim1) {
      fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                 e->layout.seg_out, e->layout.host_last_out, 0,
                                 number_of_ffts, false);
    } else {
      fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                 e->layout.seg_in, e->layout.host_last_in, 0,
                                 number_of_ffts, false);
    }
    if (!rocfftmp_report_hip(
            hipMemcpyAsync(dev_map_out, map, out_elems * sizeof(int),
                           hipMemcpyHostToDevice, s),
            "hipMemcpyAsync (map out)")) {
      free(map);
      e->maps_uploaded = false;
      return false;
    }
    /* Wait for the async copies before freeing the host map. */
    if (!rocfftmp_report_hip(hipStreamSynchronize(s),
                             "hipStreamSynchronize (map upload)")) {
      free(map);
      e->maps_uploaded = false;
      return false;
    }
    free(map);
    e->map_number_of_ffts = number_of_ffts;
    e->maps_uploaded = true;
  }
  return true;
}

/*******************************************************************************
 * \brief Copy the consumed device buffer into rocFFT's brick layout.
 ******************************************************************************/
static bool rocfftmp_pack_device_input(
    rocfftmp_plan_entry *e, const int npts_global[3], const bool dim3,
    const bool consumed_dim1, const bool consumed_direct, const int consumed_ed,
    const int *dev_map_in, const size_t in_elems, const int batch,
    const void *dev_in, const hipStream_t s) {
  if (dim3) {
    if (consumed_direct) {
      /* already in the layout rocFFT expects */
    } else if (consumed_dim1) {
      cp_assert(consumed_ed == 2);
      if (e->fast_c2c_layout) {
        /* Host layout [l1][n0][seg] -> rocFFT layout [n0][seg][l1]. */
        const int64_t ac = (int64_t)e->layout.n0 * (int64_t)e->layout.seg_out;
        fft_gpu_launch_transpose_2d((const double *)dev_in, (double *)e->dev_in,
                                    (int)ac, e->layout.local1, ac,
                                    e->layout.local1, 2, s);
      } else {
        fft_gpu_launch_packed_block_transpose(
            (const double *)dev_in, (double *)e->dev_in, e->layout.n0,
            e->layout.local1, e->layout.seg_out, e->layout.host_last_out,
            e->layout.seg_out, 0, s);
      }
    } else if (e->type == ROCFFTMP_R2C) {
      /* The distributed-FFT driver hands us the real-space grid in CP2K
       * (x,y,z) order with the distributed axis (z) last, whereas rocFFT
       * expects the transposed (z,y,x) brick with x contiguous.  The C2C
       * path is already transposed by the caller, but the real forward
       * transform is not, so permute the axes here just like cuFFTMp. */
      const int nx = npts_global[2];
      const int ny = npts_global[1];
      fft_gpu_launch_transpose_xyz2zyx(
          (const double *)dev_in, (double *)e->dev_in, nx, ny, e->layout.local0,
          ny, e->layout.local0, ny, nx, 1, s);
    } else if (e->layout.seg_in > 0 && e->layout.local0 > 0 &&
               e->layout.n1 > 0) {
      const size_t esize = (size_t)consumed_ed * sizeof(double);
      if (!rocfftmp_report_hip(
              hipMemcpy2DAsync(e->dev_in, (size_t)e->layout.seg_in * esize,
                               dev_in, (size_t)e->layout.host_last_in * esize,
                               (size_t)e->layout.seg_in * esize,
                               (size_t)e->layout.local0 * (size_t)e->layout.n1,
                               hipMemcpyDeviceToDevice, s),
              "hipMemcpy2DAsync (in)"))
        return false;
    }
  } else {
    fft_gpu_launch_gather_index_ed((const double *)dev_in, (double *)e->dev_in,
                                   dev_map_in, in_elems, 1.0, false,
                                   consumed_ed, batch, s);
  }
  return true;
}

/*******************************************************************************
 * \brief Copy the produced buffer from rocFFT's brick layout back to
 *        the caller's device buffer.
 ******************************************************************************/
static bool rocfftmp_unpack_device_output(
    rocfftmp_plan_entry *e, const int npts_global[3], const bool dim3,
    const bool produced_dim1, const bool produced_direct,
    const int produced_ed, const int *dev_map_out, const size_t out_elems,
    const int batch, void *dev_out, const hipStream_t s) {
  if (dim3) {
    if (produced_direct) {
      /* rocFFT wrote directly into the caller's buffer */
    } else if (produced_dim1) {
      cp_assert(produced_ed == 2);
      if (e->fast_c2c_layout) {
        /* rocFFT layout [n0][seg][l1] -> host layout [l1][n0][seg]. */
        const int64_t ac = (int64_t)e->layout.n0 * (int64_t)e->layout.seg_out;
        fft_gpu_launch_transpose_2d((const double *)e->dev_out,
                                    (double *)dev_out, e->layout.local1,
                                    (int)ac, e->layout.local1, ac, 2, s);
      } else {
        fft_gpu_launch_packed_block_transpose(
            (const double *)e->dev_out, (double *)dev_out, e->layout.n0,
            e->layout.local1, e->layout.seg_out, e->layout.seg_out,
            e->layout.host_last_out, 1, s);
      }
    } else if (e->type == ROCFFTMP_C2R) {
      /* Inverse of the real forward input permutation: rocFFT produces the
       * transposed (z,y,x) brick with x contiguous, while the driver
       * expects CP2K (x,y,z) order with the distributed z axis last. */
      const int nx = npts_global[2];
      const int ny = npts_global[1];
      fft_gpu_launch_transpose_xyz2zyx((const double *)e->dev_out,
                                       (double *)dev_out, e->layout.local0, ny,
                                       nx, ny, nx, ny, e->layout.local0, 1, s);
    } else if (e->layout.seg_in > 0 && e->layout.local0 > 0 &&
               e->layout.n1 > 0) {
      const size_t esize = (size_t)produced_ed * sizeof(double);
      if (!rocfftmp_report_hip(
              hipMemcpy2DAsync(dev_out, (size_t)e->layout.host_last_in * esize,
                               e->dev_out, (size_t)e->layout.seg_in * esize,
                               (size_t)e->layout.seg_in * esize,
                               (size_t)e->layout.local0 * (size_t)e->layout.n1,
                               hipMemcpyDeviceToDevice, s),
              "hipMemcpy2DAsync (out)"))
        return false;
    }
  } else {
    fft_gpu_launch_scatter_index_ed(
        (const double *)e->dev_out, (double *)dev_out, dev_map_out,
        out_elems, 1.0, false, produced_ed, batch, s);
  }
  return true;
}

/*******************************************************************************
 * \brief Execute a (possibly batched, possibly R2C/C2R) distributed FFT
 *        directly on device buffers.
 ******************************************************************************/
static void
rocfftmp_execute_device(const int rank, const int npts_global[3],
                        const rocfftmp_type type, const bool direction,
                        const int number_of_ffts, const cp_mpi_comm_t comm,
                        const void *dev_in, void *dev_out, void *stream) {
  if (npts_global[0] == 0 || npts_global[1] == 0 ||
      (rank == 3 && npts_global[2] == 0) || number_of_ffts == 0)
    return;

  /* Hold the operation lock until the caller's stream has drained: the
   * shared staging buffers and cached device maps must not be reused while
   * any kernel of this transform is still in flight. */
  fft_gpu_mpi_lock_acquire(&execute_lock);
  rocfftmp_plan_entry *e =
      rocfftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return; /* idle rank: owns no data in this transform */
  }
  bool ok = true;
  const hipStream_t s = (hipStream_t)stream;

  const int consumed_ed = (type == ROCFFTMP_R2C) ? 1 : 2;
  const int produced_ed = (type == ROCFFTMP_C2R) ? 1 : 2;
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
  /* For a 3D C2C transform the caller's buffer is already in rocFFT's brick
   * order when the distributed axis is the outermost one (input of a forward
   * transform, output of a backward transform).  Hand that buffer directly to
   * rocFFT instead of copying it into a staging buffer, and don't allocate
   * the staging buffer that the direct path makes unnecessary. */
  const bool consumed_direct =
      dim3 && e->type == ROCFFTMP_C2C && !consumed_dim1;
  const bool produced_direct =
      dim3 && e->type == ROCFFTMP_C2C && !produced_dim1;
  if (!consumed_direct) {
    e->dev_in = rocfftmp_ensure_staging_dev(
        &rocfftmp_staging_dev_in, &rocfftmp_staging_dev_in_bytes, in_bytes,
        &ok);
    if (ok)
      e->dev_in_bytes = rocfftmp_staging_dev_in_bytes;
    e->uses_shared_staging = true;
  }
  if (ok && !produced_direct) {
    e->dev_out = rocfftmp_ensure_staging_dev(
        &rocfftmp_staging_dev_out, &rocfftmp_staging_dev_out_bytes, out_bytes,
        &ok);
    if (ok)
      e->dev_out_bytes = rocfftmp_staging_dev_out_bytes;
    e->uses_shared_staging = true;
  }

  int *dev_map_in = e->dev_map;
  int *dev_map_out = e->dev_map;

  if (ok && !dim3) {
    if (!rocfftmp_ensure_maps(e, number_of_ffts, consumed_dim1, produced_dim1,
                              in_elems, out_elems, max_elems, s)) {
      ok = false;
    } else {
      dev_map_in = e->dev_map;
      dev_map_out = e->dev_map + max_elems;
    }
  }

  if (ok && !rocfftmp_report(
                rocfft_execution_info_set_stream(e->exec_info, (void *)stream),
                "rocfft_execution_info_set_stream"))
    ok = false;

  for (int b = 0; ok && b < number_of_ffts; b++) {
    if (!rocfftmp_pack_device_input(e, npts_global, dim3, consumed_dim1,
                                    consumed_direct, consumed_ed, dev_map_in,
                                    in_elems, b, dev_in, s)) {
      ok = false;
      break;
    }

    void *inbuf[1] = {consumed_direct ? (void *)dev_in : e->dev_in};
    void *outbuf[1] = {produced_direct ? dev_out : e->dev_out};
    /* rocFFTMp does not order its first phase after the execution-info
     * stream.  Waiting here is required for correctness for every batch: it
     * orders the preceding pack kernels (and any caller kernels on s when the
     * input is consumed directly) before rocFFT reads the input.  Hoisting
     * this wait out of the batch loop is not possible with a single shared
     * staging buffer. */
    if (!rocfftmp_report_hip(hipStreamSynchronize(s),
                             "hipStreamSynchronize (before execute)")) {
      ok = false;
      break;
    }
    if (!rocfftmp_report(rocfft_execute(e->plan, inbuf, outbuf, e->exec_info),
                         "rocfft_execute")) {
      ok = false;
      break;
    }

    if (!rocfftmp_unpack_device_output(e, npts_global, dim3, produced_dim1,
                                       produced_direct, produced_ed,
                                       dev_map_out, out_elems, b, dev_out,
                                       s)) {
      ok = false;
      break;
    }
  }
  if (ok && !rocfftmp_report_hip(hipStreamSynchronize(s),
                                 "hipStreamSynchronize (execute)"))
    ok = false;
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "rocFFTMp device execution failed.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed_device(const bool direction,
                                       const int npts_global[3],
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream) {
  rocfftmp_execute_device(3, npts_global, ROCFFTMP_C2C, direction, 1, comm,
                          dev_in, dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  rocfftmp_execute_device(3, npts_global, ROCFFTMP_R2C, true, 1, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream) {
  rocfftmp_execute_device(3, npts_global, ROCFFTMP_C2R, false, 1, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out, void *stream) {
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_C2C, direction, number_of_ffts, comm, dev_in,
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
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_R2C, true, number_of_ffts, comm, dev_in,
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
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_C2R, false, number_of_ffts, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction, const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  rocfftmp_execute(3, npts_global, ROCFFTMP_C2C, direction, 1, comm, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  rocfftmp_execute(3, npts_global, ROCFFTMP_R2C, true, 1, comm, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  rocfftmp_execute(3, npts_global, ROCFFTMP_C2R, false, 1, comm, grid_in,
                   grid_out);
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
  return rocfftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      false, comm, local_n0, local_n0_start, local_n1, local_n1_start);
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
  return rocfftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      true, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D C2C FFT.
 * \return Return value.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start) {
  return rocfftmp_sizes_impl(3, npts_global, 1, false, comm, local_n0,
                             local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D R2C FFT.
 * \return Return value.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(3, npts_global, 1, true, comm, local_n0,
                             local_n0_start, local_n1, local_n1_start);
}

#endif /* __ROCFFTMP && !__CUFFTMP */

/* EOF */
