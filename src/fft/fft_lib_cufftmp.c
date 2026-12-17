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
 * All distributed operations (plan lookup/creation, shared staging buffer use,
 * and execution) are serialized by a reentrant per-process OpenMP lock.  The
 * cache-miss decision is synchronized across the communicator because creation
 * may enter collectives.  Cache entries are keyed by the parent communicator's
 * MPI_Group (handles may be reused after MPI_Comm_free) and own a duplicated
 * communicator so a cached plan outlives the parent.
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

/* cuFFTMp accepts arbitrary per-rank boxes through cufftXtSetDistribution, and
 * this backend keeps FFTW-MPI's ceil-block distribution so that its local sizes
 * match the FFTW distributed backend.  The plan layout and the
 * *_distributed_sizes queries must use this same policy so CP2K and cuFFTMp
 * agree on the data distribution; non-divisible grid sizes are covered by the
 * distributed tests when a CUDA/cuFFTMp build is available. */
static const bool cufftmp_even_distribution = false;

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
  /* False on ranks that own no data in at least one distributed dimension.
   * Such ranks keep a cached placeholder so their plan-cache lookups stay in
   * lockstep with active ranks, but they never create a cuFFTMp plan and skip
   * execution. */
  bool active;
  int rank;
  int npts_global[3];
  cufftmp_type type;
  bool direction;
  /* Group of the parent communicator, used as a cache key.  Communicator
   * handles (and their Fortran values) may be reused after MPI_Comm_free, but
   * a group stays valid and identifies the participating ranks. */
  MPI_Group group;
  /* Parent communicator handle that created this plan entry, used to release
   * only plans belonging to the communicator being torn down even when
   * another live communicator has the same rank group. */
  cp_mpi_comm_t parent_comm;
  cp_mpi_comm_t comm;
  cufftHandle plan;
  bool has_plan;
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

/* Serialize plan-cache access/collectives, staging buffers and executions. */
static fft_gpu_mpi_lock execute_lock;

/*******************************************************************************
 * \brief Report a cuFFT(Mp) error without aborting; returns true on success.
 ******************************************************************************/
static bool cufftmp_report(const cufftResult result, const char *what) {
  if (result == CUFFT_SUCCESS)
    return true;
  fft_log_printf("cuFFTMp error %d in %s\n", (int)result, what);
  return false;
}

/*******************************************************************************
 * \brief Report an MPI error without aborting; returns true on success.
 ******************************************************************************/
static bool cufftmp_report_mpi(const int result, const char *what) {
  if (result == MPI_SUCCESS)
    return true;
  fft_log_printf("MPI error %d in %s\n", result, what);
  return false;
}

/*******************************************************************************
 * \brief Check cuFFT(Mp) return codes.
 ******************************************************************************/
static void cufftmp_check(const cufftResult result, const char *what) {
  if (!cufftmp_report(result, what))
    cp_assert(0 && "cuFFTMp call failed.");
}

/*******************************************************************************
 * \brief Check MPI return codes.
 ******************************************************************************/
static void cufftmp_check_mpi(const int result, const char *what) {
  if (!cufftmp_report_mpi(result, what))
    cp_assert(0 && "MPI call failed.");
}

/*******************************************************************************
 * \brief Report a CUDA runtime error without aborting; returns true on success.
 ******************************************************************************/
static bool cufftmp_report_cuda(const cudaError_t result, const char *what) {
  if (result == cudaSuccess)
    return true;
  fft_log_printf("CUDA error %d (%s) in %s\n", (int)result,
                 cudaGetErrorString(result), what);
  return false;
}

/*******************************************************************************
 * \brief Bind a cuFFT plan to a stream, reporting a failure without aborting.
 *
 * cuFFTMp versions differ in whether cufftSetStream() is supported for
 * multi-rank plans.  When binding succeeds, all cuFFT work is ordered on the
 * requested stream.  Otherwise callers fall back to explicit device-wide
 * synchronization around cufftXtExecDescriptor().  Returns true if bound.
 ******************************************************************************/
static bool cufftmp_bind_stream(cufftHandle plan, const cudaStream_t s,
                                const char *where) {
  const cufftResult result = cufftSetStream(plan, s);
  if (result == CUFFT_SUCCESS)
    return true;
  fft_log_printf("cuFFTMp warning: cufftSetStream failed (%d) in %s; using "
                 "device-synchronized fallback\n",
                 (int)result, where);
  return false;
}

/*******************************************************************************
 * \brief Agree on a local success flag across a communicator.
 *
 * Creation errors can occur on a subset of ranks.  Every rank must reach the
 * same decision before returning or aborting; otherwise peers could enter the
 * next collective while another rank unwinds, causing a hang.
 ******************************************************************************/
static bool cufftmp_agree_ok(const cp_mpi_comm_t comm, const bool local_ok,
                             const char *what) {
  int local = local_ok ? 1 : 0;
  int global = 0;
  if (!cufftmp_report_mpi(
          MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, comm), what))
    return false;
  return global != 0;
}

/*******************************************************************************
 * \brief Number of leading ranks with a non-empty ceil-block slice.
 *
 * cuFFTMp keeps FFTW-MPI's ceil-block distribution: block = ceil(n / P), so
 * trailing ranks beyond ceil(n / block) receive an empty local box.  Only
 * that non-empty prefix participates in the cuFFTMp plan communicator.
 ******************************************************************************/
static int cufftmp_nonempty_prefix(const int n, const int P) {
  if (n <= 0 || P <= 0)
    return 0;
  const int block = n / P + (n % P != 0);
  if (block <= 0)
    return 0;
  const int nonempty = n / block + (n % block != 0);
  return nonempty < P ? nonempty : P;
}

/*******************************************************************************
 * \brief Number of ranks that participate in a cuFFTMp plan.
 ******************************************************************************/
static int cufftmp_effective_ranks(const int rank, const int npts_global[3],
                                   const cufftmp_type type, const int P) {
  int n_out;
  if (rank == 3) {
    n_out = npts_global[1];
  } else if (type == CUFFTMP_C2C) {
    n_out = npts_global[1];
  } else {
    n_out = npts_global[1] / 2 + 1;
  }
  int p = P;
  const int p0 = cufftmp_nonempty_prefix(npts_global[0], P);
  const int p1 = cufftmp_nonempty_prefix(n_out, P);
  if (p0 < p)
    p = p0;
  if (p1 < p)
    p = p1;
  return p > 0 ? p : 1;
}

/*******************************************************************************
 * \brief Map backend transform types to cuFFT transform types.
 ******************************************************************************/
static cufftType cufftmp_fft_type(const cufftmp_type type) {
  switch (type) {
  case CUFFTMP_C2C:
    return CUFFT_Z2Z;
  case CUFFTMP_R2C:
    return CUFFT_D2Z;
  case CUFFTMP_C2R:
    return CUFFT_Z2D;
  }
  cp_assert(0 && "Unknown cuFFTMp transform type");
  return CUFFT_Z2Z;
}

/*******************************************************************************
 * \brief Fill the layout of the transposed pencil decomposition.
 ******************************************************************************/
static void cufftmp_compute_layout(const int proc, const int P,
                                   const int npts_global[3],
                                   const cufftmp_type type,
                                   const bool direction,
                                   cufftmp_layout *layout) {
  const int common_type =
      (type == CUFFTMP_C2C)
          ? FFT_GPU_MPI_C2C
          : ((type == CUFFTMP_R2C) ? FFT_GPU_MPI_R2C : FFT_GPU_MPI_C2R);
  fft_gpu_mpi_layout base;
  fft_gpu_mpi_compute_layout(npts_global, common_type, direction, P, proc,
                             cufftmp_even_distribution, &base);

  layout->rank = base.rank;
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

  if (base.rank == 3) {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;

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
}

/*******************************************************************************
 * \brief Release the resources owned by a plan cache entry.
 ******************************************************************************/
static void cufftmp_free_entry(void *entry) {
  cufftmp_plan_entry *e = (cufftmp_plan_entry *)entry;
  if (!e->used)
    return;
  /* The shared 2D index maps are only valid for the entry recorded as their
   * owner.  The cache slot may be reused for a different plan (and even have
   * the same address), so invalidate the maps when the owner is destroyed. */
  if (cufftmp_dev_map_owner == (const void *)e) {
    cufftmp_dev_map_owner = NULL;
    cufftmp_dev_map_number_of_ffts = 0;
  }
  /* Plan eviction/cleanup always runs under execute_lock, and every execution
   * drains its stream before releasing that lock, so no work still references
   * this plan.  Unwind all resources even if one destroy call fails. */
  bool ok = true;
  if (!e->uses_shared_staging && e->ro != NULL)
    offload_host_free(e->ro);
  if (e->has_plan &&
      !cufftmp_report(cufftDestroy(e->plan), "cufftDestroy"))
    ok = false;
  e->has_plan = false;
  e->plan = 0;
  if (e->comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&e->comm);
  if (e->group != MPI_GROUP_NULL &&
      !cufftmp_report_mpi(MPI_Group_free(&e->group), "MPI_Group_free"))
    ok = false;
  cp_assert(ok && "cuFFTMp plan destruction failed.");
}

/*******************************************************************************
 * \brief Whether a plan cache entry matches the given transform.
 ******************************************************************************/
typedef struct {
  int rank;
  const int *npts_global;
  cufftmp_type type;
  bool direction;
  MPI_Group group;
  cp_mpi_comm_t comm;
  int proc;
  int P;
  int P_eff;
  bool active;
} cufftmp_plan_ctx;

static bool cufftmp_plan_matches(const void *entry, void *ctx) {
  const cufftmp_plan_entry *e = (const cufftmp_plan_entry *)entry;
  const cufftmp_plan_ctx *key = (const cufftmp_plan_ctx *)ctx;
  if (!e->used || e->rank != key->rank || e->type != key->type)
    return false;
  if (key->type == CUFFTMP_C2C && e->direction != key->direction)
    return false;
  int group_cmp = 0;
  cufftmp_check_mpi(MPI_Group_compare(e->group, key->group, &group_cmp),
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
    .entry_size = sizeof(cufftmp_plan_entry),
    .capacity = FFT_GPU_MPI_PLAN_CACHE_SIZE,
    .matches = cufftmp_plan_matches,
    .destroy = cufftmp_free_entry,
};

/*******************************************************************************
 * \brief Create (or participate in creating) the cuFFTMp plan entry.
 ******************************************************************************/
static void cufftmp_create_entry(void *entry_ptr, void *ctx_ptr,
                                 const bool participate_only) {
  cufftmp_plan_entry *e = (cufftmp_plan_entry *)entry_ptr;
  cufftmp_plan_ctx *ctx = (cufftmp_plan_ctx *)ctx_ptr;
  const int rank = ctx->rank;
  const int npts_global[3] = {ctx->npts_global[0], ctx->npts_global[1],
                              ctx->npts_global[2]};
  const cp_mpi_comm_t comm = ctx->comm;
  const int proc = ctx->proc;
  const int P = ctx->P;
  const int P_eff = ctx->P_eff;
  const bool active = ctx->active;

  if (!participate_only) {
    e->used = true;
    e->active = active;
    e->rank = rank;
    for (int d = 0; d < rank; d++)
      e->npts_global[d] = npts_global[d];
    e->type = ctx->type;
    e->direction = ctx->direction;
    /* Take ownership of the group copy so it survives a free of the parent
     * communicator. */
    e->group = ctx->group;
    e->parent_comm = comm;
  }

  bool ok = true;
  bool plan_created = false;
  cufftHandle plan = 0;
  cp_mpi_comm_t plan_comm = cp_mpi_get_comm_null();
  bool plan_comm_stored = false;
  cufftmp_layout layout;

  /* The plan must outlive the parent communicator, which the caller may free
   * and whose handle may then be reused, so every plan gets a private
   * communicator.  If ceil-block splitting would give trailing ranks an empty
   * box, drop them from the cuFFTMp communicator via MPI_Comm_split; all ranks
   * (active or idle, real or dummy participation) must enter this collective
   * together. */
  if (P_eff < P) {
    if (!cufftmp_report_mpi(
            MPI_Comm_split(comm, active ? 0 : MPI_UNDEFINED, proc, &plan_comm),
            "MPI_Comm_split"))
      ok = false;
  } else {
    if (!cufftmp_report_mpi(MPI_Comm_dup(comm, &plan_comm), "MPI_Comm_dup"))
      ok = false;
  }
  if (!participate_only && active) {
    e->comm = plan_comm;
    plan_comm_stored = (plan_comm != cp_mpi_get_comm_null());
  }
  ok = cufftmp_agree_ok(comm, ok, "MPI_Allreduce (cuFFTMp comm setup)");
  if (!ok)
    goto create_cleanup;

  if (active) {
    cufftmp_compute_layout(proc, P_eff, npts_global, ctx->type,
                           ctx->direction, &layout);
    cp_assert(layout.local0 > 0 && layout.local1 > 0 &&
              "cuFFTMp active rank must own a non-empty pencil");
    if (!participate_only) {
      e->layout = layout;
      e->rank = layout.rank;
      e->fft_type = cufftmp_fft_type(ctx->type);
    }
    if (offload_get_chosen_device() >= 0)
      offload_activate_chosen_device();
    if (!cufftmp_report(cufftCreate(&plan), "cufftCreate")) {
      ok = false;
    } else {
      plan_created = true;
      cp_mpi_comm_t *attach_comm =
          (plan_comm_stored ? &e->comm : &plan_comm);
      if (!cufftmp_report(
              cufftMpAttachComm(plan, CUFFT_COMM_MPI, (void *)attach_comm),
              "cufftMpAttachComm") ||
          !cufftmp_report(
              cufftXtSetDistribution(
                  plan, layout.rank, layout.lower_in, layout.upper_in,
                  layout.lower_out, layout.upper_out, layout.strides_in,
                  layout.strides_out),
              "cufftXtSetDistribution")) {
        ok = false;
      }
    }
  }
  /* All ranks (including idle ones) must agree before entering the collective
   * cuFFT plan creation calls. */
  ok = cufftmp_agree_ok(comm, ok, "MPI_Allreduce (cuFFTMp plan setup)");
  if (!ok)
    goto create_cleanup;

  if (active) {
    size_t workspace = 0;
    if (layout.rank == 3) {
      if (!cufftmp_report(
              cufftMakePlan3d(plan, npts_global[0], npts_global[1],
                              npts_global[2], cufftmp_fft_type(ctx->type),
                              &workspace),
              "cufftMakePlan3d")) {
        ok = false;
      }
    } else if (!cufftmp_report(
                   cufftMakePlan2d(plan, npts_global[0], npts_global[1],
                                   cufftmp_fft_type(ctx->type), &workspace),
                   "cufftMakePlan2d")) {
      ok = false;
    }
  }
  if (participate_only && plan_created) {
    /* The dummy plan only existed to participate in the creation collective.
     * Destroy it before the final agreement so cleanup errors are visible to
     * all ranks as well. */
    if (!cufftmp_report(cufftDestroy(plan), "cufftDestroy (dummy)"))
      ok = false;
    plan_created = false;
    plan = 0;
  }
  ok = cufftmp_agree_ok(comm, ok, "MPI_Allreduce (cuFFTMp plan creation)");
  if (!ok)
    goto create_cleanup;

  /* Success: the real entry takes ownership of the plan and plan_comm. */
  if (!participate_only) {
    e->plan = plan;
    e->has_plan = plan_created;
  } else {
    if (plan_comm != cp_mpi_get_comm_null())
      cp_mpi_comm_free(&plan_comm);
  }
  if (!plan_comm_stored && plan_comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&plan_comm);
  return;

create_cleanup:
  if (plan_created) {
    if (!cufftmp_report(cufftDestroy(plan), "cufftDestroy"))
      ok = false;
    plan_created = false;
  }
  if (!participate_only) {
    if (plan_comm_stored && e->comm != cp_mpi_get_comm_null())
      cp_mpi_comm_free(&e->comm);
    else if (plan_comm != cp_mpi_get_comm_null())
      cp_mpi_comm_free(&plan_comm);
    e->comm = cp_mpi_get_comm_null();
    if (e->group != MPI_GROUP_NULL) {
      if (!cufftmp_report_mpi(MPI_Group_free(&e->group), "MPI_Group_free"))
        ok = false;
      e->group = MPI_GROUP_NULL;
    }
    e->has_plan = false;
    e->plan = 0;
    e->used = false;
  } else if (plan_comm != cp_mpi_get_comm_null()) {
    cp_mpi_comm_free(&plan_comm);
  }
  cp_assert(0 && "cuFFTMp plan creation failed.");
}

static cufftmp_plan_entry *cufftmp_get_plan(const int rank,
                                            const int npts_global[3],
                                            const cufftmp_type type,
                                            const bool direction,
                                            const cp_mpi_comm_t comm) {
  fft_gpu_mpi_lock_acquire(&execute_lock);
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);
  const int P_eff = cufftmp_effective_ranks(rank, npts_global, type, P);
  const bool active = (proc < P_eff);

  /* Identify the parent communicator by its group rather than by its handle:
   * handles are process-local and may be reused after MPI_Comm_free, which
   * would otherwise make the plan cache diverge between ranks. */
  MPI_Group cur_group = MPI_GROUP_NULL;
  cufftmp_check_mpi(MPI_Comm_group(comm, &cur_group), "MPI_Comm_group");

  cufftmp_plan_ctx ctx = {.rank = rank,
                          .npts_global = npts_global,
                          .type = type,
                          .direction = direction,
                          .group = cur_group,
                          .comm = comm,
                          .proc = proc,
                          .P = P,
                          .P_eff = P_eff,
                          .active = active};
  cufftmp_plan_entry *e = (cufftmp_plan_entry *)fft_gpu_mpi_get_or_create_plan(
      &plan_cache_obj, comm, cufftmp_create_entry, &ctx);
  /* On a miss the entry took ownership of cur_group; on a hit it is ours to
   * release. */
  if (e->group != cur_group)
    cufftmp_check_mpi(MPI_Group_free(&cur_group), "MPI_Group_free");
  fft_gpu_mpi_lock_release(&execute_lock);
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

  /* Hold the operation lock across staging setup, execution, and unpacking:
   * the staging buffer and plan-cache state are process-global. */
  fft_gpu_mpi_lock_acquire(&execute_lock);
  cufftmp_plan_entry *e =
      cufftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return; /* idle rank: owns no data in this transform */
  }
  bool ok = true;
  cudaLibXtDesc *desc = NULL;
  const bool exec_on_stream = cufftmp_bind_stream(e->plan, 0, "host");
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

  /* Allocate one descriptor and reuse it for every batch instead of
   * allocating/freeing a descriptor per batch. */
  if (!cufftmp_report(cufftXtMalloc(e->plan, &desc, consumed_format),
                      "cufftXtMalloc")) {
    ok = false;
    goto execute_cleanup;
  }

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

    if (!cufftmp_report(
            cufftXtMemcpy(e->plan, (void *)desc, ro,
                          CUFFT_COPY_HOST_TO_DEVICE),
            "cufftXtMemcpy (H2D)")) {
      ok = false;
      goto execute_cleanup;
    }
    if (!exec_on_stream &&
        !cufftmp_report_cuda(cudaDeviceSynchronize(),
                             "cudaDeviceSynchronize (before execute)")) {
      ok = false;
      goto execute_cleanup;
    }
    if (!cufftmp_report(
            cufftXtExecDescriptor(e->plan, desc, desc, fft_direction),
            "cufftXtExecDescriptor")) {
      ok = false;
      goto execute_cleanup;
    }
    /* The execution is enqueued on the stream bound above (or on internal
     * streams when binding failed); wait before the synchronous D2H copy. */
    if (exec_on_stream) {
      if (!cufftmp_report_cuda(cudaStreamSynchronize(0),
                               "cudaStreamSynchronize (host execute)")) {
        ok = false;
        goto execute_cleanup;
      }
    } else if (!cufftmp_report_cuda(cudaDeviceSynchronize(),
                                    "cudaDeviceSynchronize (host execute)")) {
      ok = false;
      goto execute_cleanup;
    }
    if (!cufftmp_report(
            cufftXtMemcpy(e->plan, ro, (void *)desc,
                          CUFFT_COPY_DEVICE_TO_HOST),
            "cufftXtMemcpy (D2H)")) {
      ok = false;
      goto execute_cleanup;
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

execute_cleanup:
  if (desc != NULL) {
    if (!ok)
      (void)cudaDeviceSynchronize();
    if (!cufftmp_report(cufftXtFree(desc), "cufftXtFree"))
      ok = false;
  }
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "cuFFTMp host execution failed.");
}

/*******************************************************************************
 * \brief Common implementation of the distributed sizes routines.
 ******************************************************************************/
static ptrdiff_t cufftmp_sizes_impl(const int rank, const int npts_global[3],
                              const int number_of_ffts, const bool r2c,
                              const cp_mpi_comm_t comm, int *local_n0,
                              int *local_n0_start, int *local_n1,
                              int *local_n1_start) {
  const int P = cp_mpi_comm_size(comm);
  const cufftmp_type type =
      (rank == 3) ? CUFFTMP_C2C : (r2c ? CUFFTMP_R2C : CUFFTMP_C2C);
  const int P_eff = cufftmp_effective_ranks(rank, npts_global, type, P);
  return fft_gpu_mpi_sizes_impl(rank, npts_global, number_of_ffts, r2c, comm,
                                P_eff, cufftmp_even_distribution, local_n0,
                                local_n0_start, local_n1, local_n1_start);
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
  fft_gpu_mpi_lock_init(&execute_lock);
  /* Clear rather than reset in case initialization is repeated: destroy pins
   * any leftover plans/communicators/groups before zeroing the entries. */
  fft_gpu_mpi_plan_cache_clear(&plan_cache_obj);
  nvshmem_finalize_pending = true;
  return 0;
}

/*******************************************************************************
 * \brief Finalize the distributed GPU FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {
  fft_gpu_mpi_lock_acquire(&execute_lock);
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
  fft_gpu_mpi_lock_release(&execute_lock);
  fft_gpu_mpi_lock_destroy(&execute_lock);
  if (nvshmem_finalize_pending && nvshmemx_host_finalize != NULL) {
    /* cuFFTMp itself uses the NULL/NULL form for its own cleanup paths.
     * NVSHMEM ignores the call if initialization has already been finalized. */
    nvshmemx_host_finalize(NULL, NULL);
  }
  nvshmem_finalize_pending = false;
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
    cufftmp_plan_entry *e = (cufftmp_plan_entry *)entry;
    if (!e->used || e->parent_comm != comm)
      continue;
    cufftmp_free_entry(entry);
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

  /* Hold the operation lock until the caller's stream has drained: the
   * shared staging buffer, index maps, and plan cache must stay stable while
   * work using them is in flight. */
  fft_gpu_mpi_lock_acquire(&execute_lock);
  cufftmp_plan_entry *e =
      cufftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return; /* idle rank: owns no data in this transform */
  }
  bool ok = true;
  cudaLibXtDesc *desc = NULL;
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
      /* Previous executions drained their stream under execute_lock before
       * releasing it, and cudaFree itself synchronizes before reclaiming the
       * old map. */
      if (cufftmp_dev_map != NULL) {
        if (!cufftmp_report_cuda(cudaFree(cufftmp_dev_map),
                                 "cudaFree (index maps)")) {
          ok = false;
          goto execute_cleanup;
        }
        cufftmp_dev_map = NULL;
        cufftmp_dev_map_elems = 0;
        cufftmp_dev_map_owner = NULL;
      }
      if (!cufftmp_report_cuda(
              cudaMalloc((void **)&cufftmp_dev_map,
                         2 * max_elems * sizeof(int)),
              "cudaMalloc (index maps)")) {
        ok = false;
        goto execute_cleanup;
      }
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
      if (!cufftmp_report_cuda(
              cudaMemcpy(dev_map_in, map, in_elems * sizeof(int),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy (map in)")) {
        free(map);
        ok = false;
        goto execute_cleanup;
      }

      if (produced_dim1) {
        fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                   e->layout.seg_out, e->layout.host_last_out,
                                   0, number_of_ffts, dim3);
      } else {
        fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                   e->layout.seg_in, e->layout.host_last_in, 0,
                                   number_of_ffts, dim3);
      }
      if (!cufftmp_report_cuda(
              cudaMemcpy(dev_map_out, map, out_elems * sizeof(int),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy (map out)")) {
        free(map);
        ok = false;
        goto execute_cleanup;
      }
      free(map);
      cufftmp_dev_map_owner = e;
      cufftmp_dev_map_number_of_ffts = number_of_ffts;
    }
  }

  const bool exec_on_stream = cufftmp_bind_stream(e->plan, s, "device");
  /* A single descriptor (hence a single device data buffer) is reused for
   * all batches: pack batch b, execute in place, unpack, then the next
   * batch.  All operations are stream-ordered on s, so this loses no
   * simultaneity compared to allocating a chunk of descriptors alive at
   * once, but bounds the descriptor footprint to one buffer per rank. */
  if (!cufftmp_report(cufftXtMalloc(e->plan, &desc, consumed_format),
                      "cufftXtMalloc")) {
    ok = false;
    goto execute_cleanup;
  }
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
        if (!cufftmp_report_cuda(
                cudaMemcpy2DAsync(desc_data,
                                  (size_t)e->layout.seg_in * esize, dev_in,
                                  (size_t)e->layout.host_last_in * esize,
                                  (size_t)e->layout.seg_in * esize,
                                  (size_t)e->layout.local0 *
                                      (size_t)e->layout.n1,
                                  cudaMemcpyDeviceToDevice, s),
                "cudaMemcpy2DAsync (input pack)")) {
          ok = false;
          goto execute_cleanup;
        }
      }
    } else {
      fft_gpu_launch_gather_index_ed(
          (const double *)dev_in, (double *)desc_data, dev_map_in,
          in_elems, 1.0, false, consumed_ed, b, s);
    }
    if (!exec_on_stream &&
        !cufftmp_report_cuda(cudaStreamSynchronize(s),
                             "cudaStreamSynchronize (before execute)")) {
      ok = false;
      goto execute_cleanup;
    }

    if (!cufftmp_report(
            cufftXtExecDescriptor(e->plan, desc, desc, fft_direction),
            "cufftXtExecDescriptor")) {
      ok = false;
      goto execute_cleanup;
    }
    if (!exec_on_stream &&
        !cufftmp_report_cuda(cudaDeviceSynchronize(),
                             "cudaDeviceSynchronize (after execute)")) {
      ok = false;
      goto execute_cleanup;
    }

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
        if (!cufftmp_report_cuda(
                cudaMemcpy2DAsync(dev_out,
                                  (size_t)e->layout.host_last_in * esize,
                                  desc_data, (size_t)e->layout.seg_in * esize,
                                  (size_t)e->layout.seg_in * esize,
                                  (size_t)e->layout.local0 *
                                      (size_t)e->layout.n1,
                                  cudaMemcpyDeviceToDevice, s),
                "cudaMemcpy2DAsync (output unpack)")) {
          ok = false;
          goto execute_cleanup;
        }
      }
    } else {
      fft_gpu_launch_scatter_index_ed(
          (const double *)desc_data, (double *)dev_out, dev_map_out,
          out_elems, 1.0, false, produced_ed, b, s);
    }
  }
  if (!cufftmp_report_cuda(cudaStreamSynchronize(s),
                           "cudaStreamSynchronize (execute)")) {
    ok = false;
    goto execute_cleanup;
  }

execute_cleanup:
  if (desc != NULL) {
    if (!ok)
      (void)cudaStreamSynchronize(s);
    if (!cufftmp_report(cufftXtFree(desc), "cufftXtFree"))
      ok = false;
  }
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "cuFFTMp device execution failed.");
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
  fft_gpu_mpi_lock_acquire(&execute_lock);
  cufftmp_plan_entry *e =
      cufftmp_get_plan(3, npts_global, CUFFTMP_R2C, true, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return;
  }
  bool ok = true;
  cudaLibXtDesc *desc = NULL;
  const int nx = npts_global[2];
  const int ny = npts_global[1];
  const int nz = e->layout.local0;
  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const size_t in_bytes = e->layout.consumed_elems * sizeof(double);
  const size_t out_bytes = e->layout.produced_elems * 2 * sizeof(double);

  if (!cufftmp_report(cufftXtMalloc(e->plan, &desc, consumed_format),
                      "cufftXtMalloc")) {
    ok = false;
    goto r2c_cleanup;
  }
  cp_assert(desc->descriptor->size[0] >= in_bytes);
  cp_assert(desc->descriptor->size[0] >= out_bytes);

  const bool exec_on_stream = cufftmp_bind_stream(e->plan, s, "device r2c");
  /* Pack the natural real-space layout into the distributed input format:
   * (x,y,z) -> (z,y,x). */
  fft_gpu_launch_transpose_xyz2zyx((const double *)dev_in,
                                   (double *)desc->descriptor->data[0], nx, ny,
                                   nz, ny, nz, ny, nx, 1, s);
  if (!exec_on_stream &&
      !cufftmp_report_cuda(cudaStreamSynchronize(s),
                           "cudaStreamSynchronize (r2c before execute)")) {
    ok = false;
    goto r2c_cleanup;
  }

  if (!cufftmp_report(
          cufftXtExecDescriptor(e->plan, desc, desc, CUFFT_FORWARD),
          "cufftXtExecDescriptor")) {
    ok = false;
    goto r2c_cleanup;
  }
  if (!exec_on_stream &&
      !cufftmp_report_cuda(cudaDeviceSynchronize(),
                           "cudaDeviceSynchronize (r2c after execute)")) {
    ok = false;
    goto r2c_cleanup;
  }

  cp_assert(e->layout.produced_elems ==
            (size_t)e->layout.n0 * e->layout.local1 * e->layout.seg_out);
  fft_gpu_launch_packed_block_transpose(
      (const double *)desc->descriptor->data[0], (double *)dev_out,
      e->layout.n0, e->layout.local1, e->layout.seg_out, e->layout.seg_out,
      e->layout.host_last_out, 1, s);
  if (!cufftmp_report_cuda(cudaStreamSynchronize(s),
                           "cudaStreamSynchronize (r2c execute)")) {
    ok = false;
    goto r2c_cleanup;
  }

r2c_cleanup:
  if (desc != NULL) {
    if (!ok)
      (void)cudaStreamSynchronize(s);
    if (!cufftmp_report(cufftXtFree(desc), "cufftXtFree"))
      ok = false;
  }
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "cuFFTMp R2C device execution failed.");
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
  fft_gpu_mpi_lock_acquire(&execute_lock);
  cufftmp_plan_entry *e =
      cufftmp_get_plan(3, npts_global, CUFFTMP_C2R, false, comm);
  if (!e->active) {
    fft_gpu_mpi_lock_release(&execute_lock);
    return;
  }
  bool ok = true;
  cudaLibXtDesc *desc = NULL;
  const int nx = npts_global[2];
  const int ny = npts_global[1];
  const int nz = e->layout.local0;
  const cufftXtSubFormat consumed_format =
      e->layout.consumed_is_output ? CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
                                   : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT;
  const size_t in_bytes = e->layout.consumed_elems * 2 * sizeof(double);
  const size_t out_bytes = e->layout.produced_elems * sizeof(double);

  if (!cufftmp_report(cufftXtMalloc(e->plan, &desc, consumed_format),
                      "cufftXtMalloc")) {
    ok = false;
    goto c2r_cleanup;
  }
  cp_assert(desc->descriptor->size[0] >= in_bytes);
  cp_assert(desc->descriptor->size[0] >= out_bytes);

  const bool exec_on_stream = cufftmp_bind_stream(e->plan, s, "device c2r");
  /* Pack the native g-space layout into the distributed output format. */
  fft_gpu_launch_packed_block_transpose(
      (const double *)dev_in, (double *)desc->descriptor->data[0], e->layout.n0,
      e->layout.local1, e->layout.seg_out, e->layout.host_last_out,
      e->layout.seg_out, 0, s);
  if (!exec_on_stream &&
      !cufftmp_report_cuda(cudaStreamSynchronize(s),
                           "cudaStreamSynchronize (c2r before execute)")) {
    ok = false;
    goto c2r_cleanup;
  }

  if (!cufftmp_report(
          cufftXtExecDescriptor(e->plan, desc, desc, CUFFT_INVERSE),
          "cufftXtExecDescriptor")) {
    ok = false;
    goto c2r_cleanup;
  }
  if (!exec_on_stream &&
      !cufftmp_report_cuda(cudaDeviceSynchronize(),
                           "cudaDeviceSynchronize (c2r after execute)")) {
    ok = false;
    goto c2r_cleanup;
  }

  /* Unpack the real-space result and apply the inverse axis permutation:
   * (z,y,x) -> (x,y,z). */
  fft_gpu_launch_transpose_xyz2zyx((const double *)desc->descriptor->data[0],
                                   (double *)dev_out, nz, ny, nx, ny, nx, ny,
                                   nz, 1, s);
  if (!cufftmp_report_cuda(cudaStreamSynchronize(s),
                           "cudaStreamSynchronize (c2r execute)")) {
    ok = false;
    goto c2r_cleanup;
  }

c2r_cleanup:
  if (desc != NULL) {
    if (!ok)
      (void)cudaStreamSynchronize(s);
    if (!cufftmp_report(cufftXtFree(desc), "cufftXtFree"))
      ok = false;
  }
  fft_gpu_mpi_lock_release(&execute_lock);
  cp_assert(ok && "cuFFTMp C2R device execution failed.");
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
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes(const int npts_global[2],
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
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes_r2c(const int npts_global[2],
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
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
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
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return cufftmp_sizes_impl(3, npts_global, 1, true, comm, local_n0,
                            local_n0_start, local_n1, local_n1_start);
}

#endif /* __CUFFTMP && __parallel */

// EOF
