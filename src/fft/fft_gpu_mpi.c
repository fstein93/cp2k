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
 */

#include "fft_gpu_mpi.h"

#include "../base/cp_assert.h"
#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "fft_log.h"
#include "gpu/fft_gpu_kernels.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ROCFFTMP) && defined(__parallel) && !defined(__CUFFTMP)

#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

#define ROCFFTMP_CACHE_SIZE 64

typedef enum { ROCFFTMP_C2C, ROCFFTMP_R2C, ROCFFTMP_C2R } rocfftmp_type;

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
  /* Sizes of the consumed (input) and produced (output) local buffers for a
   * single transform, and which descriptor layout is consumed. */
  size_t consumed_elems;
  size_t produced_elems;
  bool consumed_is_output;
  /* For 3D C2C transforms the rocFFT g-space brick uses the distributed axis
   * as the fastest (contiguous) dimension, which avoids a very slow
   * uncoalesced kernel on large cubic grids.  The host layout keeps the
   * conventional CP2K ordering instead, so the two are bridged by a 2D
   * transpose. */
  bool fast_c2c_layout;
  /* Layout information needed to pack/unpack the FFTW-style host layout. */
  int n0, n1, l0, l1;
  int seg_in, seg_out;
  int host_last_in, host_last_out;
  bool is_r2c;
  /* Reusable host staging buffer. */
  char *ro;
  size_t ro_size;
  /* Reusable device staging buffers for the device interface. */
  void *dev_in;
  size_t dev_in_bytes;
  void *dev_out;
  size_t dev_out_bytes;
  int *dev_map;
  size_t dev_map_elems;
  /* Number of transforms baked into the cached 2D maps, and whether the maps
   * have already been uploaded to the device. */
  int map_number_of_ffts;
  bool maps_uploaded;
} rocfftmp_plan_entry;

static rocfftmp_plan_entry plan_cache[ROCFFTMP_CACHE_SIZE];
static int cache_oldest = 0;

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
 * \brief Partition n elements over P ranks as evenly as possible.
 *
 * Unlike FFTW's ceil-block distribution, this hands the remainder to the
 * leading ranks instead of rounding every block up.  As a result no rank is
 * left without elements as long as n >= P.  rocFFT's multi-GPU all-to-all
 * requires every rank to contribute a brick to both the input and the output
 * field, so an empty pencil is not an option; using an even split keeps small
 * grids distributable.  The same routine drives both the CP2K layout (via the
 * *_distributed_sizes queries) and the rocFFT brick description, so pack,
 * unpack and plan stay consistent.
 ******************************************************************************/
static void block_dist(const int n, const int P, const int proc, int *start,
                       int *length) {
  const int base = n / P;
  const int rem = n % P;
  const int s = proc * base + (proc < rem ? proc : rem);
  *length = base + (proc < rem ? 1 : 0);
  *start = (*length == 0) ? 0 : s;
}

/*******************************************************************************
 * \brief Check rocFFT return codes.
 ******************************************************************************/
static void rocfftmp_check(const rocfft_status result, const char *what) {
  if (result != rocfft_status_success) {
    fft_log_printf("rocFFT error %d in %s\n", (int)result, what);
    cp_assert(0 && "rocFFT call failed.");
  }
}

/*******************************************************************************
 * \brief Check HIP return codes.
 ******************************************************************************/
static void rocfftmp_check_hip(const hipError_t result, const char *what) {
  if (result != hipSuccess) {
    fft_log_printf("HIP error %d (%s) in %s\n", (int)result,
                   hipGetErrorString(result), what);
    cp_assert(0 && "HIP call failed.");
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
  size_t consumed_elems;
  size_t produced_elems;
  bool consumed_is_output;
} rocfftmp_layout;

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
  block_dist(npts_global[0], P, proc, &local0_start, &local0);

  size_t in_elems, out_elems;

  if (rank == 3) {
    const int n0 = npts_global[0];
    const int n1 = npts_global[1];
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;
    const int seg = (type == ROCFFTMP_C2C) ? n2 : n2c;

    block_dist(n1, P, proc, &local1_start, &local1);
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

    block_dist(n1_out, P, proc, &local1_start, &local1);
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
static void rocfftmp_free_entry(rocfftmp_plan_entry *e) {
  if (e->exec_info != NULL)
    rocfft_execution_info_destroy(e->exec_info);
  if (e->plan != NULL)
    rocfft_plan_destroy(e->plan);
  if (e->comm != cp_mpi_get_comm_null())
    cp_mpi_comm_free(&e->comm);
  MPI_Group_free(&e->group);
  if (e->ro != NULL)
    offload_host_free(e->ro);
  if (e->dev_in != NULL)
    hipFree(e->dev_in);
  if (e->dev_out != NULL)
    hipFree(e->dev_out);
  if (e->dev_map != NULL)
    hipFree(e->dev_map);
  memset(e, 0, sizeof(*e));
}

/*******************************************************************************
 * \brief Find or create the rocFFT plan for the given transform.
 ******************************************************************************/
static rocfftmp_plan_entry *
rocfftmp_get_plan(const int rank, const int npts_global[3],
                  const rocfftmp_type type, const bool direction,
                  const cp_mpi_comm_t comm) {
  const int P = cp_mpi_comm_size(comm);
  const int proc = cp_mpi_comm_rank(comm);
  const int P_eff = rocfftmp_effective_ranks(rank, npts_global, type, P);
  const bool active = (proc < P_eff);

  /* Identify the parent communicator by its group rather than by its handle:
   * handles are process-local and may be reused after MPI_Comm_free, which
   * would otherwise make the plan cache diverge between ranks. */
  MPI_Group cur_group = MPI_GROUP_NULL;
  MPI_Comm_group(comm, &cur_group);

  for (int i = 0; i < ROCFFTMP_CACHE_SIZE; i++) {
    rocfftmp_plan_entry *e = &plan_cache[i];
    if (!e->used)
      continue;
    if (e->rank != rank || e->type != type)
      continue;
    if (type == ROCFFTMP_C2C && e->direction != direction)
      continue;
    int group_cmp = 0;
    MPI_Group_compare(e->group, cur_group, &group_cmp);
    if (group_cmp != MPI_IDENT)
      continue;
    bool same = true;
    for (int d = 0; d < rank; d++) {
      if (e->npts_global[d] != npts_global[d])
        same = false;
    }
    if (same) {
      MPI_Group_free(&cur_group);
      return e;
    }
  }

  rocfftmp_plan_entry *e = &plan_cache[cache_oldest];
  cache_oldest = (cache_oldest + 1) % ROCFFTMP_CACHE_SIZE;
  if (e->used)
    rocfftmp_free_entry(e);
  memset(e, 0, sizeof(*e));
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
    MPI_Comm_split(comm, active ? 0 : MPI_UNDEFINED, proc, &plan_comm);
  else
    MPI_Comm_dup(comm, &plan_comm);
  e->comm = plan_comm;

  /* Idle ranks own no data in at least one distributed dimension.  They keep
   * the placeholder entry so that future lookups stay in lockstep, but they
   * do not build bricks or a plan. */
  if (!active)
    return e;

  rocfftmp_layout layout;
  rocfftmp_compute_layout(proc, P_eff, npts_global, type, direction, &layout);
  e->rank = layout.rank;
  e->l0 = layout.local0;
  e->l1 = layout.local1;
  e->consumed_elems = layout.consumed_elems;
  e->produced_elems = layout.produced_elems;
  e->consumed_is_output = layout.consumed_is_output;
  e->fast_c2c_layout = (e->rank == 3 && type == ROCFFTMP_C2C);
  e->n0 = npts_global[0];
  e->n1 = npts_global[1];
  e->is_r2c = (type != ROCFFTMP_C2C);
  if (e->rank == 3) {
    const int n2 = npts_global[2];
    const int n2c = n2 / 2 + 1;
    e->seg_in = n2;
    e->seg_out = e->is_r2c ? n2c : n2;
    e->host_last_in = e->is_r2c ? 2 * n2c : n2;
    e->host_last_out = e->seg_out;
  } else {
    e->seg_in = 1;
    e->seg_out = 1;
    e->host_last_in = e->is_r2c ? 2 * (npts_global[1] / 2 + 1) : npts_global[1];
    e->host_last_out = 1;
  }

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
  rocfftmp_check(rocfft_plan_description_set_comm(desc, rocfft_comm_mpi,
                                                  (void *)&e->comm),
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
  rocfftmp_check(rocfft_plan_description_set_data_layout(
                     desc, in_type, out_type, NULL, NULL, 0, NULL, 0, 0, NULL,
                     0),
                 "rocfft_plan_description_set_data_layout");

  /* Whichever layout this transform consumes is the input field; the other
   * one is the output field. */
  const size_t *cons_lower =
      e->consumed_is_output ? layout.out_lower : layout.in_lower;
  const size_t *cons_upper =
      e->consumed_is_output ? layout.out_upper : layout.in_upper;
  const size_t *cons_stride =
      e->consumed_is_output ? layout.out_stride : layout.in_stride;
  const size_t *prod_lower =
      e->consumed_is_output ? layout.in_lower : layout.out_lower;
  const size_t *prod_upper =
      e->consumed_is_output ? layout.in_upper : layout.out_upper;
  const size_t *prod_stride =
      e->consumed_is_output ? layout.in_stride : layout.out_stride;

  rocfft_field infield = NULL, outfield = NULL;
  rocfft_brick inbrick = NULL, outbrick = NULL;
  rocfftmp_check(rocfft_field_create(&infield), "rocfft_field_create");
  rocfftmp_check(rocfft_field_create(&outfield), "rocfft_field_create");
  rocfftmp_check(rocfft_brick_create(&inbrick, cons_lower, cons_upper,
                                     cons_stride, layout.dim_with_batch, dev),
                 "rocfft_brick_create");
  rocfftmp_check(rocfft_brick_create(&outbrick, prod_lower, prod_upper,
                                     prod_stride, layout.dim_with_batch, dev),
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

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by rocFFT (dim 0 distributed).
 ******************************************************************************/
static void pack_dim0(char *restrict ro, const char *restrict host,
                      const int l0, const int n1, const int seg,
                      const int host_last, const int H, const bool dim3,
                      const size_t esize, const int b, const bool to_ro) {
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
 *        contiguous row-major layout expected by rocFFT (dim 1 distributed).
 ******************************************************************************/
static void pack_dim1(char *restrict ro, const char *restrict host,
                      const int n0, const int l1, const int seg,
                      const int host_last, const int H, const bool dim3,
                      const bool fast_layout, const size_t esize, const int b,
                      const bool to_ro) {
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
 * \brief Execute a (possibly batched) distributed FFT through rocFFT using
 *        host buffers.
 ******************************************************************************/
static void rocfftmp_execute(const int rank, const int npts_global[3],
                             const rocfftmp_type type, const bool direction,
                             const int number_of_ffts,
                             const cp_mpi_comm_t comm, void *grid_in,
                             void *grid_out) {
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

  const bool consumed_dim1 = e->consumed_is_output;
  const bool produced_dim1 = !e->consumed_is_output;
  const bool dim3 = (e->rank == 3);

  const size_t max_elems = (e->consumed_elems > e->produced_elems)
                               ? e->consumed_elems
                               : e->produced_elems;
  const size_t ro_bytes = max_elems * sizeof(double complex);
  if (e->ro_size < ro_bytes) {
    if (e->ro != NULL)
      offload_host_free(e->ro);
    void *pinned = NULL;
    if (offload_get_chosen_device() >= 0)
      offload_activate_chosen_device();
    offload_host_malloc(&pinned, ro_bytes);
    e->ro = (char *)pinned;
    cp_assert(e->ro != NULL);
    e->ro_size = ro_bytes;
  }
  char *ro = e->ro;

  const size_t in_bytes =
      e->consumed_elems * ((type == ROCFFTMP_R2C) ? 1u : 2u) * sizeof(double);
  const size_t out_bytes =
      e->produced_elems * ((type == ROCFFTMP_C2R) ? 1u : 2u) * sizeof(double);
  rocfftmp_ensure_buffer(&e->dev_in, &e->dev_in_bytes, in_bytes);
  rocfftmp_ensure_buffer(&e->dev_out, &e->dev_out_bytes, out_bytes);

  for (int b = 0; b < number_of_ffts; b++) {
    if (consumed_dim1) {
      pack_dim1(ro, (const char *)grid_in, e->n0, e->l1, e->seg_out,
                e->host_last_out, number_of_ffts, dim3, e->fast_c2c_layout,
                consumed_esize, b, true);
    } else {
      pack_dim0(ro, (const char *)grid_in, e->l0, e->n1, e->seg_in,
                e->host_last_in, number_of_ffts, dim3, consumed_esize, b,
                true);
    }

    rocfftmp_check_hip(hipMemcpy(e->dev_in, ro, in_bytes, hipMemcpyHostToDevice),
                       "hipMemcpy (H2D)");
    void *inbuf[1] = {e->dev_in};
    void *outbuf[1] = {e->dev_out};
    rocfftmp_check(rocfft_execute(e->plan, inbuf, outbuf, NULL),
                   "rocfft_execute");
    rocfftmp_check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    rocfftmp_check_hip(hipMemcpy(ro, e->dev_out, out_bytes,
                                 hipMemcpyDeviceToHost),
                       "hipMemcpy (D2H)");

    if (produced_dim1) {
      pack_dim1(ro, (char *)grid_out, e->n0, e->l1, e->seg_out,
                e->host_last_out, number_of_ffts, dim3, e->fast_c2c_layout,
                produced_esize, b, false);
    } else {
      pack_dim0(ro, (char *)grid_out, e->l0, e->n1, e->seg_in,
                e->host_last_in, number_of_ffts, dim3, produced_esize, b,
                false);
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
    block_dist(npts_global[0], P_eff, proc, &l0_start, &l0);
    if (rank == 3) {
      block_dist(npts_global[1], P_eff, proc, &l1_start, &l1);
    } else if (r2c) {
      block_dist(npts_global[1] / 2 + 1, P_eff, proc, &l1_start, &l1);
    } else {
      block_dist(npts_global[1], P_eff, proc, &l1_start, &l1);
    }
  }

  *local_n0 = l0;
  *local_n0_start = l0_start;
  *local_n1 = l1;
  *local_n1_start = l1_start;

  /* The real input of an R2C transform is padded like an FFTW in-place
   * transform (leading dimension 2*(n/2+1)).  The returned size is in units of
   * complex elements. */
  size_t in_elems, out_elems;
  if (rank == 3) {
    const int n2c = npts_global[2] / 2 + 1;
    if (r2c) {
      in_elems = (size_t)l0 * npts_global[1] * n2c;
      out_elems = (size_t)npts_global[0] * l1 * n2c;
    } else {
      in_elems = (size_t)l0 * npts_global[1] * npts_global[2];
      out_elems = (size_t)npts_global[0] * l1 * npts_global[2];
    }
  } else {
    if (r2c) {
      in_elems = (size_t)l0 * (npts_global[1] / 2 + 1);
      out_elems = (size_t)npts_global[0] * l1;
    } else {
      in_elems = (size_t)l0 * npts_global[1];
      out_elems = (size_t)npts_global[0] * l1;
    }
  }
  const size_t per_fft = (in_elems > out_elems) ? in_elems : out_elems;
  return (int)((size_t)number_of_ffts * per_fft);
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
  memset(plan_cache, 0, sizeof(plan_cache));
  cache_oldest = 0;
  return 0;
}

/*******************************************************************************
 * \brief Finalize the rocFFT distributed FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {
  for (int i = 0; i < ROCFFTMP_CACHE_SIZE; i++) {
    if (plan_cache[i].used)
      rocfftmp_free_entry(&plan_cache[i]);
  }
  rocfft_cleanup();
  cache_oldest = 0;
}

/*******************************************************************************
 * \brief Register a distributed 2D C2C FFT.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_2d_distributed(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double complex *restrict grid_in,
    double complex *restrict grid_out) {
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  rocfftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                    ROCFFTMP_C2C, direction, comm);
}

/*******************************************************************************
 * \brief Register a distributed 2D R2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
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
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_2d_c2r_distributed(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double complex *restrict grid_in,
    double *restrict grid_out) {
  (void)number_of_ffts;
  (void)grid_in;
  (void)grid_out;
  rocfftmp_get_plan(2, (const int[3]){npts_global[0], npts_global[1], 0},
                    ROCFFTMP_C2R, false, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D C2C FFT.
 * \param direction
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_3d_distributed(
    const bool direction, const int npts_global[3], const cp_mpi_comm_t comm,
    double complex *restrict grid_in, double complex *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  rocfftmp_get_plan(3, npts_global, ROCFFTMP_C2C, direction, comm);
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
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
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_3d_c2r_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double complex *restrict grid_in, double *restrict grid_out) {
  (void)grid_in;
  (void)grid_out;
  rocfftmp_get_plan(3, npts_global, ROCFFTMP_C2R, false, comm);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction,
                                const int npts_global[2],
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
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  rocfftmp_execute(2, (const int[3]){npts_global[0], npts_global[1], 0},
                   ROCFFTMP_R2C, true, number_of_ffts, comm, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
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
 * \brief Build map dim0.
 * \param map
 * \param l0
 * \param n1
 * \param seg
 * \param host_last
 * \param b
 * \param H
 * \param dim3
 ******************************************************************************/
static void build_map_dim0(int *map, const int l0, const int n1,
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
 * \brief Build map dim1.
 * \param map
 * \param n0
 * \param l1
 * \param seg
 * \param host_last
 * \param b
 * \param H
 * \param dim3
 ******************************************************************************/
static void build_map_dim1(int *map, const int n0, const int l1,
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
 * \brief Ensure the 2D device index maps are built and uploaded.
 ******************************************************************************/
static void rocfftmp_ensure_maps(rocfftmp_plan_entry *e,
                                 const int number_of_ffts,
                                 const bool consumed_dim1,
                                 const bool produced_dim1,
                                 const size_t in_elems,
                                 const size_t out_elems,
                                 const size_t max_elems) {
  if (e->dev_map_elems < max_elems) {
    if (e->dev_map != NULL)
      hipFree(e->dev_map);
    rocfftmp_check_hip(hipMalloc((void **)&e->dev_map,
                                 2 * max_elems * sizeof(int)),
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
      build_map_dim1(map, e->n0, e->l1, e->seg_out, e->host_last_out, 0,
                     number_of_ffts, false);
    } else {
      build_map_dim0(map, e->l0, e->n1, e->seg_in, e->host_last_in, 0,
                     number_of_ffts, false);
    }
    rocfftmp_check_hip(hipMemcpy(dev_map_in, map, in_elems * sizeof(int),
                                 hipMemcpyHostToDevice),
                       "hipMemcpy (map in)");

    if (produced_dim1) {
      build_map_dim1(map, e->n0, e->l1, e->seg_out, e->host_last_out, 0,
                     number_of_ffts, false);
    } else {
      build_map_dim0(map, e->l0, e->n1, e->seg_in, e->host_last_in, 0,
                     number_of_ffts, false);
    }
    rocfftmp_check_hip(hipMemcpy(dev_map_out, map, out_elems * sizeof(int),
                                 hipMemcpyHostToDevice),
                       "hipMemcpy (map out)");
    free(map);
    e->map_number_of_ffts = number_of_ffts;
    e->maps_uploaded = true;
  }
}

/*******************************************************************************
 * \brief Copy the consumed device buffer into rocFFT's brick layout.
 ******************************************************************************/
static void rocfftmp_pack_device_input(rocfftmp_plan_entry *e,
                                       const int npts_global[3],
                                       const bool dim3,
                                       const bool consumed_dim1,
                                       const bool consumed_direct,
                                       const int consumed_ed,
                                       const int *dev_map_in,
                                       const size_t in_elems,
                                       const int batch,
                                       const void *dev_in,
                                       const hipStream_t s) {
  if (dim3) {
    if (consumed_direct) {
      /* already in the layout rocFFT expects */
    } else if (consumed_dim1) {
      cp_assert(consumed_ed == 2);
      if (e->fast_c2c_layout) {
        /* Host layout [l1][n0][seg] -> rocFFT layout [n0][seg][l1]. */
        const int64_t ac = (int64_t)e->n0 * (int64_t)e->seg_out;
        fft_gpu_launch_transpose_2d((const double *)dev_in,
                                    (double *)e->dev_in, (int)ac, e->l1, ac,
                                    e->l1, 2, s);
      } else {
        fft_gpu_launch_packed_block_transpose(
            (const double *)dev_in, (double *)e->dev_in, e->n0, e->l1,
            e->seg_out, e->host_last_out, e->seg_out, 0, s);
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
          (const double *)dev_in, (double *)e->dev_in, nx, ny, e->l0, ny,
          e->l0, ny, nx, 1, s);
    } else if (e->seg_in > 0 && e->l0 > 0 && e->n1 > 0) {
      const size_t esize = (size_t)consumed_ed * sizeof(double);
      rocfftmp_check_hip(
          hipMemcpy2DAsync(e->dev_in, (size_t)e->seg_in * esize, dev_in,
                           (size_t)e->host_last_in * esize,
                           (size_t)e->seg_in * esize,
                           (size_t)e->l0 * (size_t)e->n1,
                           hipMemcpyDeviceToDevice, s),
          "hipMemcpy2DAsync (in)");
    }
  } else {
    fft_gpu_launch_gather_index_ed((const double *)dev_in,
                                   (double *)e->dev_in, dev_map_in,
                                   (int)in_elems, 1.0, false, consumed_ed,
                                   batch, s);
  }
}

/*******************************************************************************
 * \brief Copy the produced buffer from rocFFT's brick layout back to
 *        the caller's device buffer.
 ******************************************************************************/
static void rocfftmp_unpack_device_output(rocfftmp_plan_entry *e,
                                          const int npts_global[3],
                                          const bool dim3,
                                          const bool produced_dim1,
                                          const bool produced_direct,
                                          const int produced_ed,
                                          const int *dev_map_out,
                                          const size_t out_elems,
                                          const int batch,
                                          void *dev_out,
                                          const hipStream_t s) {
  if (dim3) {
    if (produced_direct) {
      /* rocFFT wrote directly into the caller's buffer */
    } else if (produced_dim1) {
      cp_assert(produced_ed == 2);
      if (e->fast_c2c_layout) {
        /* rocFFT layout [n0][seg][l1] -> host layout [l1][n0][seg]. */
        const int64_t ac = (int64_t)e->n0 * (int64_t)e->seg_out;
        fft_gpu_launch_transpose_2d((const double *)e->dev_out,
                                    (double *)dev_out, e->l1, (int)ac,
                                    e->l1, ac, 2, s);
      } else {
        fft_gpu_launch_packed_block_transpose(
            (const double *)e->dev_out, (double *)dev_out, e->n0, e->l1,
            e->seg_out, e->seg_out, e->host_last_out, 1, s);
      }
    } else if (e->type == ROCFFTMP_C2R) {
      /* Inverse of the real forward input permutation: rocFFT produces the
       * transposed (z,y,x) brick with x contiguous, while the driver
       * expects CP2K (x,y,z) order with the distributed z axis last. */
      const int nx = npts_global[2];
      const int ny = npts_global[1];
      fft_gpu_launch_transpose_xyz2zyx(
          (const double *)e->dev_out, (double *)dev_out, e->l0, ny, nx, ny,
          nx, ny, e->l0, 1, s);
    } else if (e->seg_in > 0 && e->l0 > 0 && e->n1 > 0) {
      const size_t esize = (size_t)produced_ed * sizeof(double);
      rocfftmp_check_hip(
          hipMemcpy2DAsync(dev_out, (size_t)e->host_last_in * esize,
                           e->dev_out, (size_t)e->seg_in * esize,
                           (size_t)e->seg_in * esize,
                           (size_t)e->l0 * (size_t)e->n1,
                           hipMemcpyDeviceToDevice, s),
          "hipMemcpy2DAsync (out)");
    }
  } else {
    fft_gpu_launch_scatter_index_ed((const double *)e->dev_out,
                                    (double *)dev_out, dev_map_out,
                                    (int)out_elems, 1.0, false, produced_ed,
                                    batch, s);
  }
}

/*******************************************************************************
 * \brief Execute a (possibly batched, possibly R2C/C2R) distributed FFT
 *        directly on device buffers.
 ******************************************************************************/
static void rocfftmp_execute_device(const int rank, const int npts_global[3],
                                    const rocfftmp_type type,
                                    const bool direction,
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    const void *dev_in, void *dev_out,
                                    void *stream) {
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
  const size_t in_bytes = e->consumed_elems * (size_t)consumed_ed *
                          sizeof(double);
  const size_t out_bytes = e->produced_elems * (size_t)produced_ed *
                           sizeof(double);
  const size_t in_elems = e->consumed_elems;
  const size_t out_elems = e->produced_elems;
  const size_t max_elems = in_elems > out_elems ? in_elems : out_elems;

  rocfftmp_ensure_buffer(&e->dev_in, &e->dev_in_bytes, in_bytes);
  rocfftmp_ensure_buffer(&e->dev_out, &e->dev_out_bytes, out_bytes);
  const bool consumed_dim1 = e->consumed_is_output;
  const bool produced_dim1 = !e->consumed_is_output;
  const bool dim3 = (e->rank == 3);
  /* For a 3D C2C transform the caller's buffer is already in rocFFT's brick
   * order when the distributed axis is the outermost one (input of a forward
   * transform, output of a backward transform).  Hand that buffer directly to
   * rocFFT instead of copying it into a staging buffer. */
  const bool consumed_direct =
      dim3 && e->type == ROCFFTMP_C2C && !consumed_dim1;
  const bool produced_direct =
      dim3 && e->type == ROCFFTMP_C2C && !produced_dim1;

  int *dev_map_in = e->dev_map;
  int *dev_map_out = e->dev_map + max_elems;

  if (!dim3) {
    rocfftmp_ensure_maps(e, number_of_ffts, consumed_dim1, produced_dim1,
                         in_elems, out_elems, max_elems);
    dev_map_in = e->dev_map;
    dev_map_out = e->dev_map + max_elems;
  }

  rocfftmp_check(
      rocfft_execution_info_set_stream(e->exec_info, (void *)stream),
      "rocfft_execution_info_set_stream");

  for (int b = 0; b < number_of_ffts; b++) {
    rocfftmp_pack_device_input(e, npts_global, dim3, consumed_dim1,
                               consumed_direct, consumed_ed, dev_map_in,
                               in_elems, b, dev_in, s);

    void *inbuf[1] = {consumed_direct ? (void *)dev_in : e->dev_in};
    void *outbuf[1] = {produced_direct ? dev_out : e->dev_out};
    rocfftmp_check(rocfft_execute(e->plan, inbuf, outbuf, e->exec_info),
                   "rocfft_execute");

    rocfftmp_unpack_device_output(e, npts_global, dim3, produced_dim1,
                                  produced_direct, produced_ed, dev_map_out,
                                  out_elems, b, dev_out, s);
  }
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT directly on device buffers.
 * \param direction
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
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
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(
    const int npts_global[3], const cp_mpi_comm_t comm, const void *dev_in,
    void *dev_out, void *stream) {
  rocfftmp_execute_device(3, npts_global, ROCFFTMP_R2C, true, 1, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT directly on device buffers.
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(
    const int npts_global[3], const cp_mpi_comm_t comm, const void *dev_in,
    void *dev_out, void *stream) {
  rocfftmp_execute_device(3, npts_global, ROCFFTMP_C2R, false, 1, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT directly on device buffers.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(const bool direction,
                                       const int npts_global[2],
                                       const int number_of_ffts,
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream) {
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_C2C, direction, number_of_ffts, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT directly on device buffers.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed_device(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out,
    void *stream) {
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_R2C, true, number_of_ffts, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT directly on device buffers.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed_device(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out,
    void *stream) {
  rocfftmp_execute_device(2, (const int[3]){npts_global[0], npts_global[1], 0},
                          ROCFFTMP_C2R, false, number_of_ffts, comm, dev_in,
                          dev_out, stream);
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT.
 * \param direction
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction,
                                const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  rocfftmp_execute(3, npts_global, ROCFFTMP_C2C, direction, 1, comm, grid_in,
                   grid_out);
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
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
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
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
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, int *local_n0, int *local_n0_start,
    int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      false, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 2D R2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes_r2c(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, int *local_n0, int *local_n0_start,
    int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(
      2, (const int[3]){npts_global[0], npts_global[1], 0}, number_of_ffts,
      true, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D C2C FFT.
 * \param npts_global
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm,
                                     int *local_n0, int *local_n0_start,
                                     int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(3, npts_global, 1, false, comm, local_n0,
                             local_n0_start, local_n1, local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes_r2c(
    const int npts_global[3], const cp_mpi_comm_t comm, int *local_n0,
    int *local_n0_start, int *local_n1, int *local_n1_start) {
  return rocfftmp_sizes_impl(3, npts_global, 1, true, comm, local_n0,
                             local_n0_start, local_n1, local_n1_start);
}

#elif defined(__ROCFFTMP) && !defined(__CUFFTMP)

/* Stubs so that the shared driver can reference the distributed GPU FFT
 * dispatch targets in rocFFT-MPI builds without MPI parallelism.  They are
 * never called in that case.  (In cuFFTMp builds the cuFFTMp backend provides
 * the implementation, and in builds without either backend it provides the
 * stubs, so neither must be compiled here.) */

/*******************************************************************************
 * \brief Initialize the rocFFT distributed FFT backend.
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_init_lib(void) { return 1; }
/*******************************************************************************
 * \brief Finalize the rocFFT distributed FFT backend and release all plans.
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void) {}

/*******************************************************************************
 * \brief Register a distributed 2D C2C FFT.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_2d_distributed(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double complex *restrict grid_in,
    double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 2D R2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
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
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 2D C2R FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_2d_c2r_distributed(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, double complex *restrict grid_in,
    double *restrict grid_out) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D C2C FFT.
 * \param direction
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_3d_distributed(
    const bool direction, const int npts_global[3], const cp_mpi_comm_t comm,
    double complex *restrict grid_in, double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_3d_r2c_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double *restrict grid_in, double complex *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Register a distributed 3D C2R FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_register_3d_c2r_distributed(
    const int npts_global[3], const cp_mpi_comm_t comm,
    double complex *restrict grid_in, double *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction,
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
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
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
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param grid_in
 * \param grid_out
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
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT.
 * \param direction
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction,
                                const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out) {
  (void)direction;
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT.
 * \param npts_global
 * \param comm
 * \param grid_in
 * \param grid_out
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out) {
  (void)npts_global;
  (void)comm;
  (void)grid_in;
  (void)grid_out;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2C FFT directly on device buffers.
 * \param direction
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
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
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D R2C FFT directly on device buffers.
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(
    const int npts_global[3], const cp_mpi_comm_t comm, const void *dev_in,
    void *dev_out, void *stream) {
  (void)npts_global;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 3D C2R FFT directly on device buffers.
 * \param npts_global
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(
    const int npts_global[3], const cp_mpi_comm_t comm, const void *dev_in,
    void *dev_out, void *stream) {
  (void)npts_global;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2C FFT directly on device buffers.
 * \param direction
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(const bool direction,
                                       const int npts_global[2],
                                       const int number_of_ffts,
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream) {
  (void)direction;
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D R2C FFT directly on device buffers.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed_device(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out,
    void *stream) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Perform a distributed 2D C2R FFT directly on device buffers.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param dev_in
 * \param dev_out
 * \param stream
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed_device(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out,
    void *stream) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)dev_in;
  (void)dev_out;
  (void)stream;
  cp_assert(0 && "rocFFT backend not compiled in.");
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 2D C2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, int *local_n0, int *local_n0_start,
    int *local_n1, int *local_n1_start) {
  (void)npts_global;
  (void)number_of_ffts;
  (void)comm;
  (void)local_n0;
  (void)local_n0_start;
  (void)local_n1;
  (void)local_n1_start;
  cp_assert(0 && "rocFFT backend not compiled in.");
  return -1;
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 2D R2C FFT.
 * \param npts_global
 * \param number_of_ffts
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_2d_distributed_sizes_r2c(
    const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, int *local_n0, int *local_n0_start,
    int *local_n1, int *local_n1_start) {
  return fft_gpu_mpi_2d_distributed_sizes(
      npts_global, number_of_ffts, comm, local_n0, local_n0_start, local_n1,
      local_n1_start);
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D C2C FFT.
 * \param npts_global
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm,
                                     int *local_n0, int *local_n0_start,
                                     int *local_n1, int *local_n1_start) {
  (void)npts_global;
  (void)comm;
  (void)local_n0;
  (void)local_n0_start;
  (void)local_n1;
  (void)local_n1_start;
  cp_assert(0 && "rocFFT backend not compiled in.");
  return -1;
}

/*******************************************************************************
 * \brief Return the local buffer sizes of a distributed 3D R2C FFT.
 * \param npts_global
 * \param comm
 * \param local_n0
 * \param local_n0_start
 * \param local_n1
 * \param local_n1_start
 * \return Return value.
 ******************************************************************************/
int fft_gpu_mpi_3d_distributed_sizes_r2c(
    const int npts_global[3], const cp_mpi_comm_t comm, int *local_n0,
    int *local_n0_start, int *local_n1, int *local_n1_start) {
  return fft_gpu_mpi_3d_distributed_sizes(
      npts_global, comm, local_n0, local_n0_start, local_n1, local_n1_start);
}

#endif /* __ROCFFTMP && !__CUFFTMP */

/* EOF */
