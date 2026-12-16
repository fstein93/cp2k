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
 * Plan creation is serialized by an internal lock in rocfftmp_get_plan();
 * the cache-miss decision is synchronized across the communicator because
 * creation contains collectives (MPI_Comm_split/MPI_Comm_dup).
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
 * \brief Check rocFFT return codes.
 ******************************************************************************/
static void rocfftmp_check(const rocfft_status result, const char *what) {
  if (result != rocfft_status_success) {
    fprintf(stderr, "rocFFT error %d in %s\n", (int)result, what);
    fflush(stderr);
    fft_log_printf("rocFFT error %d in %s\n", (int)result, what);
    cp_assert(0 && "rocFFT call failed.");
  }
}

/*******************************************************************************
 * \brief Check HIP return codes.
 ******************************************************************************/
static void rocfftmp_check_hip(const hipError_t result, const char *what) {
  if (result != hipSuccess) {
    fprintf(stderr, "HIP error %d (%s) in %s\n", (int)result,
            hipGetErrorString(result), what);
    fflush(stderr);
    fft_log_printf("HIP error %d (%s) in %s\n", (int)result,
                   hipGetErrorString(result), what);
    cp_assert(0 && "HIP call failed.");
  }
}

/*******************************************************************************
 * \brief Check MPI return codes.
 ******************************************************************************/
static void rocfftmp_check_mpi(const int result, const char *what) {
  if (result != MPI_SUCCESS) {
    fprintf(stderr, "MPI error %d in %s\n", result, what);
    fflush(stderr);
    fft_log_printf("MPI error %d in %s\n", result, what);
    cp_assert(0 && "MPI call failed.");
  }
}

/*******************************************************************************
 * \brief Grow a cached device buffer to at least the given size in bytes.
 ******************************************************************************/
static void rocfftmp_ensure_buffer(void **buffer, size_t *buffer_bytes,
                                   const size_t bytes) {
  if (*buffer_bytes >= bytes)
    return;
  if (*buffer != NULL)
    hipFree(*buffer);
  rocfftmp_check_hip(hipMalloc(buffer, bytes), "hipMalloc");
  *buffer_bytes = bytes;
}

/*******************************************************************************
 * \brief Fill the layout of the transposed pencil decomposition.
 ******************************************************************************/
static void rocfftmp_compute_layout(const int proc, const int P,
                                    const int npts_global[3],
                                    const rocfftmp_type type,
                                    const bool direction,
                                    rocfftmp_layout *layout) {
  const int rank = (npts_global[2] > 0) ? 3 : 2;
  layout->rank = rank;
  layout->dim_with_batch = (size_t)rank + 1;

  int local0_start, local0, local1_start, local1;
  fft_gpu_mpi_block_dist(npts_global[0], P, proc, &local0_start, &local0, true);

  size_t in_elems, out_elems;

  if (rank == 3) {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;
    const int seg = (type == ROCFFTMP_C2C) ? n2 : n2c;

    fft_gpu_mpi_block_dist(n1, P, proc, &local1_start, &local1, true);
    in_elems = (size_t)local0 * n1 * n2;
    out_elems = (size_t)n0 * local1 * (size_t)seg;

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
    const int n1_out = (type == ROCFFTMP_C2C) ? n1 : (n1 / 2 + 1);

    fft_gpu_mpi_block_dist(n1_out, P, proc, &local1_start, &local1, true);
    in_elems = (size_t)local0 * n1;
    out_elems = (size_t)n0 * local1;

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

  (void)direction;
  layout->local0 = local0;
  layout->local1 = local1;

  layout->n0 = npts_global[0];
  layout->n1 = npts_global[1];
  layout->is_r2c = (type != ROCFFTMP_C2C);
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
  if (type == ROCFFTMP_C2C) {
    if (direction) {
      layout->consumed_elems = in_elems;
      layout->produced_elems = out_elems;
      layout->consumed_is_output = false;
    } else {
      layout->consumed_elems = out_elems;
      layout->produced_elems = in_elems;
      layout->consumed_is_output = true;
    }
  } else if (type == ROCFFTMP_R2C) {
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
static void rocfftmp_free_entry(void *entry, void *ctx) {
  rocfftmp_plan_entry *e = (rocfftmp_plan_entry *)entry;
  (void)ctx;
  if (!e->used)
    return;
  if (e->exec_info != NULL)
    rocfft_execution_info_destroy(e->exec_info);
  if (e->plan != NULL)
    rocfft_plan_destroy(e->plan);
  if (e->comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&e->comm);
  rocfftmp_check_mpi(MPI_Group_free(&e->group), "MPI_Group_free");
  if (!e->uses_shared_staging) {
    if (e->ro != NULL)
      offload_host_free(e->ro);
    if (e->dev_in != NULL)
      hipFree(e->dev_in);
    if (e->dev_out != NULL)
      hipFree(e->dev_out);
  }
  if (e->dev_map != NULL)
    hipFree(e->dev_map);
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

static void *rocfftmp_ensure_staging_dev(void **shared, size_t *shared_bytes,
                                         const size_t bytes) {
  if (*shared_bytes >= bytes)
    return *shared;
  /* No execution may be in flight on the old buffer when it is freed. */
  rocfftmp_check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  if (*shared != NULL) {
    rocfftmp_check_hip(hipFree(*shared), "hipFree (staging buffer)");
    *shared = NULL;
    *shared_bytes = 0;
  }
  rocfftmp_check_hip(hipMalloc(shared, bytes), "hipMalloc (staging buffer)");
  *shared_bytes = bytes;
  return *shared;
}

/*******************************************************************************
 * \brief Find or create the rocFFT plan for the given transform.
 *
 * The caller (rocfftmp_get_plan) serializes this via an OpenMP critical
 * region.  The cache-miss
 * decision is synchronized across the communicator because creation enters
 * collectives: a rank that hits must still take part in a peer's creation
 * collectives instead of returning early.
 ******************************************************************************/
static rocfftmp_plan_entry *rocfftmp_get_plan_locked(const int rank,
                                                     const int npts_global[3],
                                                     const rocfftmp_type type,
                                                     const bool direction,
                                                     const cp_mpi_comm_t comm) {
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
                           .group = cur_group};
  plan_cache_obj.ctx = &ctx;
  const bool local_hit = fft_gpu_mpi_plan_cache_probe(&plan_cache_obj);
  int global_miss = local_hit ? 0 : 1;
  cp_mpi_max_int(&global_miss, 1, comm);
  rocfftmp_plan_entry *e = fft_gpu_mpi_plan_cache_lookup(&plan_cache_obj);
  if (e->used) {
    if (global_miss) {
      /* A peer missed and will enter the creation collectives below; take
       * part in them here (discarding the duplicated communicator) so the
       * collective matching cannot diverge between ranks. */
      cp_mpi_comm_t dummy_comm = cp_mpi_get_comm_null();
      if (P_eff < P)
        rocfftmp_check_mpi(
            MPI_Comm_split(comm, active ? 0 : MPI_UNDEFINED, proc, &dummy_comm),
            "MPI_Comm_split");
      else
        rocfftmp_check_mpi(MPI_Comm_dup(comm, &dummy_comm), "MPI_Comm_dup");
      if (dummy_comm != cp_mpi_get_comm_null())
        cp_mpi_comm_free(&dummy_comm);
    }
    rocfftmp_check_mpi(MPI_Group_free(&cur_group), "MPI_Group_free");
    return e;
  }
  e->used = true;
  e->active = active;
  e->rank = rank;
  for (int d = 0; d < rank; d++)
    e->npts_global[d] = npts_global[d];
  e->type = type;
  e->direction = direction;
  /* Take ownership of the group copy so it survives a free of the parent
   * communicator. */
  e->group = cur_group;
  cur_group = MPI_GROUP_NULL;

  /* The plan must outlive the parent communicator, which the caller may free
   * and whose handle may then be reused, so it always gets its own
   * communicator.  When some ranks would own an empty pencil, reduce it to the
   * ranks that own data: MPI_Comm_split is collective over the full
   * communicator, so every rank (active or idle) takes part here, in the same
   * cache-miss order, and idle ranks receive a null communicator.  Otherwise
   * the parent communicator is duplicated by all ranks. */
  cp_mpi_comm_t plan_comm = cp_mpi_get_comm_null();
  if (P_eff < P)
    rocfftmp_check_mpi(
        MPI_Comm_split(comm, active ? 0 : MPI_UNDEFINED, proc, &plan_comm),
        "MPI_Comm_split");
  else
    rocfftmp_check_mpi(MPI_Comm_dup(comm, &plan_comm), "MPI_Comm_dup");
  e->comm = plan_comm;

  /* Idle ranks own no data in at least one distributed dimension.  They keep
   * the placeholder entry so that future lookups stay in lockstep, but they
   * do not build bricks or a plan. */
  if (!active)
    return e;

  rocfftmp_compute_layout(proc, P_eff, npts_global, type, direction,
                          &e->layout);
  e->rank = e->layout.rank;
  e->fast_c2c_layout = (e->rank == 3 && type == ROCFFTMP_C2C);

  int dev = offload_get_chosen_device();
  if (dev < 0)
    dev = 0;

  /* Lengths are given in rocFFT order: dimension 0 is CP2K's last
   * (fastest) axis. */
  size_t lengths[3];
  if (rank == 3) {
    lengths[0] = (size_t)npts_global[2];
    lengths[1] = (size_t)npts_global[1];
    lengths[2] = (size_t)npts_global[0];
  } else {
    lengths[0] = (size_t)npts_global[1];
    lengths[1] = (size_t)npts_global[0];
  }

  rocfft_plan_description desc = NULL;
  rocfftmp_check(rocfft_plan_description_create(&desc),
                 "rocfft_plan_description_create");
  rocfftmp_check(
      rocfft_plan_description_set_comm(desc, rocfft_comm_mpi, (void *)&e->comm),
      "rocfft_plan_description_set_comm");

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
  rocfftmp_check(
      rocfft_plan_description_set_data_layout(desc, in_type, out_type, NULL,
                                              NULL, 0, NULL, 0, 0, NULL, 0),
      "rocfft_plan_description_set_data_layout");

  /* Whichever layout this transform consumes is the input field; the other
   * one is the output field. */
  const size_t *cons_lower =
      e->layout.consumed_is_output ? e->layout.out_lower : e->layout.in_lower;
  const size_t *cons_upper =
      e->layout.consumed_is_output ? e->layout.out_upper : e->layout.in_upper;
  const size_t *cons_stride =
      e->layout.consumed_is_output ? e->layout.out_stride : e->layout.in_stride;
  const size_t *prod_lower =
      e->layout.consumed_is_output ? e->layout.in_lower : e->layout.out_lower;
  const size_t *prod_upper =
      e->layout.consumed_is_output ? e->layout.in_upper : e->layout.out_upper;
  const size_t *prod_stride =
      e->layout.consumed_is_output ? e->layout.in_stride : e->layout.out_stride;

  rocfft_field infield = NULL, outfield = NULL;
  rocfft_brick inbrick = NULL, outbrick = NULL;
  rocfftmp_check(rocfft_field_create(&infield), "rocfft_field_create");
  rocfftmp_check(rocfft_field_create(&outfield), "rocfft_field_create");
  rocfftmp_check(rocfft_brick_create(&inbrick, cons_lower, cons_upper,
                                     cons_stride, e->layout.dim_with_batch,
                                     dev),
                 "rocfft_brick_create");
  rocfftmp_check(rocfft_brick_create(&outbrick, prod_lower, prod_upper,
                                     prod_stride, e->layout.dim_with_batch,
                                     dev),
                 "rocfft_brick_create");
  rocfftmp_check(rocfft_field_add_brick(infield, inbrick),
                 "rocfft_field_add_brick");
  rocfftmp_check(rocfft_field_add_brick(outfield, outbrick),
                 "rocfft_field_add_brick");
  rocfftmp_check(rocfft_plan_description_add_infield(desc, infield),
                 "rocfft_plan_description_add_infield");
  rocfftmp_check(rocfft_plan_description_add_outfield(desc, outfield),
                 "rocfft_plan_description_add_outfield");

  switch (type) {
  case ROCFFTMP_C2C:
    e->transform_type = direction ? rocfft_transform_type_complex_forward
                                  : rocfft_transform_type_complex_inverse;
    break;
  case ROCFFTMP_R2C:
    e->transform_type = rocfft_transform_type_real_forward;
    break;
  case ROCFFTMP_C2R:
    e->transform_type = rocfft_transform_type_real_inverse;
    break;
  }

  rocfftmp_check(rocfft_plan_create(&e->plan, rocfft_placement_notinplace,
                                    e->transform_type, rocfft_precision_double,
                                    (size_t)rank, lengths, 1, desc),
                 "rocfft_plan_create");
  rocfftmp_check(rocfft_execution_info_create(&e->exec_info),
                 "rocfft_execution_info_create");

  rocfft_brick_destroy(inbrick);
  rocfft_brick_destroy(outbrick);
  rocfft_field_destroy(infield);
  rocfft_field_destroy(outfield);
  rocfft_plan_description_destroy(desc);

  return e;
}

static rocfftmp_plan_entry *rocfftmp_get_plan(const int rank,
                                              const int npts_global[3],
                                              const rocfftmp_type type,
                                              const bool direction,
                                              const cp_mpi_comm_t comm) {
  rocfftmp_plan_entry *e = NULL;
#pragma omp critical(rocfftmp_plan_cache)
  {
    e = rocfftmp_get_plan_locked(rank, npts_global, type, direction, comm);
  }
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

  rocfftmp_plan_entry *e =
      rocfftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active)
    return; /* idle rank: owns no data in this transform */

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
      &rocfftmp_staging_dev_in, &rocfftmp_staging_dev_in_bytes, in_bytes);
  e->dev_in_bytes = rocfftmp_staging_dev_in_bytes;
  e->dev_out = rocfftmp_ensure_staging_dev(
      &rocfftmp_staging_dev_out, &rocfftmp_staging_dev_out_bytes, out_bytes);
  e->dev_out_bytes = rocfftmp_staging_dev_out_bytes;
  e->uses_shared_staging = true;

  /* Run on the default stream; the synchronous D2H copy below orders the
   * unpack with the transform. */
  rocfftmp_check(rocfft_execution_info_set_stream(e->exec_info, NULL),
                 "rocfft_execution_info_set_stream");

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

    rocfftmp_check_hip(
        hipMemcpy(e->dev_in, ro, in_bytes, hipMemcpyHostToDevice),
        "hipMemcpy (H2D)");
    void *inbuf[1] = {e->dev_in};
    void *outbuf[1] = {e->dev_out};
    rocfftmp_check(rocfft_execute(e->plan, inbuf, outbuf, e->exec_info),
                   "rocfft_execute");
    rocfftmp_check_hip(
        hipMemcpy(ro, e->dev_out, out_bytes, hipMemcpyDeviceToHost),
        "hipMemcpy (D2H)");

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
}

/*******************************************************************************
 * \brief Common implementation of the distributed sizes routines.
 ******************************************************************************/
static int rocfftmp_sizes_impl(const int rank, const int npts_global[3],
                               const int number_of_ffts, const bool r2c,
                               const cp_mpi_comm_t comm, int *local_n0,
                               int *local_n0_start, int *local_n1,
                               int *local_n1_start) {
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);
  const rocfftmp_type type =
      (rank == 3) ? ROCFFTMP_C2C : (r2c ? ROCFFTMP_R2C : ROCFFTMP_C2C);
  const int P_eff = rocfftmp_effective_ranks(rank, npts_global, type, P);

  int l0_start = 0, l0 = 0, l1_start = 0, l1 = 0;
  if (proc < P_eff) {
    fft_gpu_mpi_block_dist(npts_global[0], P_eff, proc, &l0_start, &l0, true);
    if (rank == 3) {
      fft_gpu_mpi_block_dist(npts_global[1], P_eff, proc, &l1_start, &l1, true);
    } else if (r2c) {
      fft_gpu_mpi_block_dist(npts_global[1] / 2 + 1, P_eff, proc, &l1_start,
                             &l1, true);
    } else {
      fft_gpu_mpi_block_dist(npts_global[1], P_eff, proc, &l1_start, &l1, true);
    }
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
  fft_gpu_mpi_plan_cache_reset(&plan_cache_obj);
  return 0;
}

/*******************************************************************************
 * \brief Finalize the rocFFT distributed FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {
  fft_gpu_mpi_plan_cache_clear(&plan_cache_obj);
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
  rocfft_cleanup();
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
static void rocfftmp_ensure_maps(rocfftmp_plan_entry *e,
                                 const int number_of_ffts,
                                 const bool consumed_dim1,
                                 const bool produced_dim1,
                                 const size_t in_elems, const size_t out_elems,
                                 const size_t max_elems, const hipStream_t s) {
  if (e->dev_map_elems < max_elems) {
    if (e->dev_map != NULL)
      hipFree(e->dev_map);
    rocfftmp_check_hip(
        hipMalloc((void **)&e->dev_map, 2 * max_elems * sizeof(int)),
        "hipMalloc");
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
    rocfftmp_check_hip(hipMemcpyAsync(dev_map_in, map, in_elems * sizeof(int),
                                      hipMemcpyHostToDevice, s),
                       "hipMemcpyAsync (map in)");

    if (produced_dim1) {
      fft_gpu_mpi_build_map_dim1(map, e->layout.n0, e->layout.local1,
                                 e->layout.seg_out, e->layout.host_last_out, 0,
                                 number_of_ffts, false);
    } else {
      fft_gpu_mpi_build_map_dim0(map, e->layout.local0, e->layout.n1,
                                 e->layout.seg_in, e->layout.host_last_in, 0,
                                 number_of_ffts, false);
    }
    rocfftmp_check_hip(hipMemcpyAsync(dev_map_out, map, out_elems * sizeof(int),
                                      hipMemcpyHostToDevice, s),
                       "hipMemcpyAsync (map out)");
    /* Wait for the async copies before freeing the host map. */
    rocfftmp_check_hip(hipStreamSynchronize(s), "hipStreamSynchronize");
    free(map);
    e->map_number_of_ffts = number_of_ffts;
    e->maps_uploaded = true;
  }
}

/*******************************************************************************
 * \brief Copy the consumed device buffer into rocFFT's brick layout.
 ******************************************************************************/
static void rocfftmp_pack_device_input(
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
      rocfftmp_check_hip(
          hipMemcpy2DAsync(e->dev_in, (size_t)e->layout.seg_in * esize, dev_in,
                           (size_t)e->layout.host_last_in * esize,
                           (size_t)e->layout.seg_in * esize,
                           (size_t)e->layout.local0 * (size_t)e->layout.n1,
                           hipMemcpyDeviceToDevice, s),
          "hipMemcpy2DAsync (in)");
    }
  } else {
    fft_gpu_launch_gather_index_ed((const double *)dev_in, (double *)e->dev_in,
                                   dev_map_in, (int)in_elems, 1.0, false,
                                   consumed_ed, batch, s);
  }
}

/*******************************************************************************
 * \brief Copy the produced buffer from rocFFT's brick layout back to
 *        the caller's device buffer.
 ******************************************************************************/
static void rocfftmp_unpack_device_output(
    rocfftmp_plan_entry *e, const int npts_global[3], const bool dim3,
    const bool produced_dim1, const bool produced_direct, const int produced_ed,
    const int *dev_map_out, const size_t out_elems, const int batch,
    void *dev_out, const hipStream_t s) {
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
      rocfftmp_check_hip(
          hipMemcpy2DAsync(dev_out, (size_t)e->layout.host_last_in * esize,
                           e->dev_out, (size_t)e->layout.seg_in * esize,
                           (size_t)e->layout.seg_in * esize,
                           (size_t)e->layout.local0 * (size_t)e->layout.n1,
                           hipMemcpyDeviceToDevice, s),
          "hipMemcpy2DAsync (out)");
    }
  } else {
    fft_gpu_launch_scatter_index_ed(
        (const double *)e->dev_out, (double *)dev_out, dev_map_out,
        (int)out_elems, 1.0, false, produced_ed, batch, s);
  }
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

  rocfftmp_plan_entry *e =
      rocfftmp_get_plan(rank, npts_global, type, direction, comm);
  if (!e->active)
    return; /* idle rank: owns no data in this transform */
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
        &rocfftmp_staging_dev_in, &rocfftmp_staging_dev_in_bytes, in_bytes);
    e->dev_in_bytes = rocfftmp_staging_dev_in_bytes;
    e->uses_shared_staging = true;
  }
  if (!produced_direct) {
    e->dev_out = rocfftmp_ensure_staging_dev(
        &rocfftmp_staging_dev_out, &rocfftmp_staging_dev_out_bytes, out_bytes);
    e->dev_out_bytes = rocfftmp_staging_dev_out_bytes;
    e->uses_shared_staging = true;
  }

  int *dev_map_in = e->dev_map;
  int *dev_map_out = e->dev_map;

  if (!dim3) {
    rocfftmp_ensure_maps(e, number_of_ffts, consumed_dim1, produced_dim1,
                         in_elems, out_elems, max_elems, s);
    dev_map_in = e->dev_map;
    dev_map_out = e->dev_map + max_elems;
  }

  rocfftmp_check(rocfft_execution_info_set_stream(e->exec_info, (void *)stream),
                 "rocfft_execution_info_set_stream");

  for (int b = 0; b < number_of_ffts; b++) {
    rocfftmp_pack_device_input(e, npts_global, dim3, consumed_dim1,
                               consumed_direct, consumed_ed, dev_map_in,
                               in_elems, b, dev_in, s);

    void *inbuf[1] = {consumed_direct ? (void *)dev_in : e->dev_in};
    void *outbuf[1] = {produced_direct ? dev_out : e->dev_out};
    /* rocFFTMp does not order its first phase after the execution-info
     * stream, so wait for the pack kernels above to finish writing the
     * staging buffer before handing it to rocFFT. */
    rocfftmp_check_hip(hipStreamSynchronize(s), "hipStreamSynchronize");
    rocfftmp_check(rocfft_execute(e->plan, inbuf, outbuf, e->exec_info),
                   "rocfft_execute");

    rocfftmp_unpack_device_output(e, npts_global, dim3, produced_dim1,
                                  produced_direct, produced_ed, dev_map_out,
                                  out_elems, b, dev_out, s);
  }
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
int fft_gpu_mpi_2d_distributed_sizes(const int npts_global[2],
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
int fft_gpu_mpi_2d_distributed_sizes_r2c(const int npts_global[2],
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
int fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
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
int fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(3, npts_global, 1, true, comm, local_n0,
                             local_n0_start, local_n1, local_n1_start);
}

#endif /* __ROCFFTMP && !__CUFFTMP */

/* EOF */
