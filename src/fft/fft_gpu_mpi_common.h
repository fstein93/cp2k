/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_GPU_MPI_COMMON_H
#define FFT_GPU_MPI_COMMON_H

#include <stdbool.h>
#include <stddef.h>

/*******************************************************************************
 * \brief Partition n elements over P ranks.
 *
 * With even_distribution, the remainder is handed to the leading ranks
 * instead of rounding every block up, so no rank ends up empty as long as
 * n >= P.  The rocFFTMp backend uses this distribution because rocFFT's
 * multi-rank all-to-all requires every rank to contribute a brick to both
 * the input and the output field.  Otherwise FFTW's ceil-block distribution
 * is used, which keeps the local sizes identical to the FFTW-MPI backend;
 * the cuFFTMp backend uses this distribution.
 * \param n Number of elements to partition.
 * \param P Number of ranks.
 * \param proc Rank of the calling process.
 * \param start Start index of this rank's block (0 if the block is empty).
 * \param length Length of this rank's block.
 * \param even_distribution Use the even (remainder-to-leading-ranks)
 *        distribution instead of FFTW's ceil-block distribution.
 ******************************************************************************/
void fft_gpu_mpi_block_dist(const int n, const int P, const int proc,
                            int *start, int *length,
                            const bool even_distribution);

/*******************************************************************************
 * \brief Arguments of fft_gpu_mpi_pack_dim0(): staging/host buffers (ro,
 *        host), local/global extents (l0, n1), innermost extents in the
 *        staging and host layouts (seg, host_last), number of batched
 *        transforms (H), 3D flag (dim3), element size in bytes (esize),
 *        batch index (b), and copy direction (to_ro: host -> staging if
 *        true, staging -> host otherwise).
 ******************************************************************************/
typedef struct {
  char *ro;
  const char *host;
  int l0, n1;
  int seg, host_last;
  int H;
  bool dim3;
  size_t esize;
  int b;
  bool to_ro;
} fft_gpu_mpi_pack_dim0_params;

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 0 distributed).
 * \param params Pack parameters.
 ******************************************************************************/
void fft_gpu_mpi_pack_dim0(const fft_gpu_mpi_pack_dim0_params *params);

/*******************************************************************************
 * \brief Arguments of fft_gpu_mpi_pack_dim1(): staging/host buffers (ro,
 *        host), global/local extents (n0, l1), innermost extents in the
 *        staging and host layouts (seg, host_last), number of batched
 *        transforms (H), 3D flag (dim3), fast-layout flag (fast_layout: use
 *        [n0][seg][l1] staging ordering with the distributed axis
 *        contiguous instead of [n0][l1][seg], used by the rocFFTMp 3D C2C
 *        fast layout), element size in bytes (esize), batch index (b), and
 *        copy direction (to_ro: host -> staging if true, staging -> host
 *        otherwise).
 ******************************************************************************/
typedef struct {
  char *ro;
  const char *host;
  int n0, l1;
  int seg, host_last;
  int H;
  bool dim3;
  bool fast_layout;
  size_t esize;
  int b;
  bool to_ro;
} fft_gpu_mpi_pack_dim1_params;

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 1 distributed).
 * \param params Pack parameters.
 ******************************************************************************/
void fft_gpu_mpi_pack_dim1(const fft_gpu_mpi_pack_dim1_params *params);

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 0 distributed
 *        2D transforms.
 * \param map Index map to fill, in staging layout order.
 * \param l0 Local extent along the distributed axis 0.
 * \param n1 Global extent along axis 1.
 * \param seg Innermost extent in the staging layout.
 * \param host_last Innermost extent in the host layout.
 * \param b Batch offset baked into the map.
 * \param H Number of batched transforms.
 * \param dim3 Whether this is a 3D transform.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim0(int *map, const int l0, const int n1,
                                const int seg, const int host_last, const int b,
                                const int H, const bool dim3);

/*******************************************************************************
 * \brief Build the device gather/scatter index map for dim 1 distributed
 *        2D transforms.
 * \param map Index map to fill, in staging layout order.
 * \param n0 Global extent along axis 0.
 * \param l1 Local extent along the distributed axis 1.
 * \param seg Innermost extent in the staging layout.
 * \param host_last Innermost extent in the host layout.
 * \param b Batch offset baked into the map.
 * \param H Number of batched transforms.
 * \param dim3 Whether this is a 3D transform.
 ******************************************************************************/
void fft_gpu_mpi_build_map_dim1(int *map, const int n0, const int l1,
                                const int seg, const int host_last, const int b,
                                const int H, const bool dim3);

/*******************************************************************************
 * \brief Size of the local buffer of a distributed FFT.
 *
 * The real input of an R2C transform is padded like an FFTW in-place
 * transform (leading dimension 2*(n/2+1)).  The returned size is in units of
 * complex elements.
 * \param rank Number of transform dimensions (2 or 3).
 * \param npts_global Global grid sizes.
 * \param number_of_ffts Number of batched transforms.
 * \param r2c Whether this is an R2C (or C2R) transform.
 * \param local0 Local extent along axis 0.
 * \param local1 Local extent along the distributed output axis 1.
 * \return Required buffer size in complex elements.
 ******************************************************************************/
int fft_gpu_mpi_distributed_size(const int rank, const int npts_global[3],
                                 const int number_of_ffts, const bool r2c,
                                 const int local0, const int local1);

/*******************************************************************************
 * \brief Ensure a reusable pinned host staging buffer has at least the
 *        given size in bytes.
 * \param buffer Staging buffer pointer.
 * \param buffer_bytes Current capacity of the buffer in bytes.
 * \param bytes Required size in bytes.
 ******************************************************************************/
void fft_gpu_mpi_ensure_host_buffer(char **buffer, size_t *buffer_bytes,
                                    const size_t bytes);

/*******************************************************************************
 * \brief Capacity of the distributed GPU FFT plan caches.
 ******************************************************************************/
#define FFT_GPU_MPI_PLAN_CACHE_SIZE 64

/*******************************************************************************
 * \brief Test whether a plan cache entry matches the lookup context.
 * \param entry Cache entry (backend-owned type, cast by the callback).
 * \param ctx Lookup context (backend-owned type, cast by the callback).
 * \return True if the entry is the one described by the context.
 ******************************************************************************/
typedef bool (*fft_gpu_mpi_plan_match_fn)(const void *entry, void *ctx);

/*******************************************************************************
 * \brief Release the resources owned by a plan cache entry.
 *
 * Called with entries that are not in use as well, so implementations must
 * return immediately for unused entries.  The common cache memsets the
 * entry after the callback returns.
 * \param entry Cache entry (backend-owned type, cast by the callback).
 * \param ctx Lookup context (may be ignored by the callback).
 ******************************************************************************/
typedef void (*fft_gpu_mpi_plan_destroy_fn)(void *entry, void *ctx);

/*******************************************************************************
 * \brief Round-robin plan cache shared by the distributed GPU FFT backends.
 *
 * The entry array and entry type are owned by the backend; this struct only
 * carries the cache state (round-robin victim index and most-recently-used
 * entry for the fast path) plus the backend's match/destroy callbacks.
 * Lookup contexts are passed through `ctx`, whose lifetime must cover the
 * lookup call.  Backend match callbacks must return false for unused
 * entries.
 ******************************************************************************/
typedef struct {
  char *entries;
  size_t entry_size;
  int capacity;
  int oldest;
  void *last;
  fft_gpu_mpi_plan_match_fn matches;
  fft_gpu_mpi_plan_destroy_fn destroy;
  void *ctx;
} fft_gpu_mpi_plan_cache;

/*******************************************************************************
 * \brief Look up a plan cache entry, evicting the oldest entry on a miss.
 *
 * On a hit (including the most-recently-used fast path) the matching entry
 * is returned.  On a miss the round-robin victim is destroyed and cleared
 * and returned with its `used` flag cleared for the caller to initialise.
 * \param cache Plan cache to look up.
 * \return The matching or freshly cleared entry.
 ******************************************************************************/
void *fft_gpu_mpi_plan_cache_lookup(fft_gpu_mpi_plan_cache *cache);

/*******************************************************************************
 * \brief Whether the cache already holds an entry matching the context.
 *
 * Unlike the lookup, this probe does not evict or modify the cache, so the
 * backends can synchronize the cache-miss decision across ranks before any
 * eviction or collective plan creation takes place.
 * \param cache Plan cache to probe.
 * \return True if a matching entry is cached.
 ******************************************************************************/
bool fft_gpu_mpi_plan_cache_probe(fft_gpu_mpi_plan_cache *cache);

/*******************************************************************************
 * \brief Reset a plan cache without releasing its entries.
 * \param cache Plan cache to reset.
 ******************************************************************************/
void fft_gpu_mpi_plan_cache_reset(fft_gpu_mpi_plan_cache *cache);

/*******************************************************************************
 * \brief Release all entries of a plan cache and reset it.
 * \param cache Plan cache to clear.
 ******************************************************************************/
void fft_gpu_mpi_plan_cache_clear(fft_gpu_mpi_plan_cache *cache);

#endif /* FFT_GPU_MPI_COMMON_H */
