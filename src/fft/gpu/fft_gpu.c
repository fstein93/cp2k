/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#include "fft_gpu.h"
#include "../../mpiwrap/cp_mpi.h"
#include "../../offload/offload_runtime.h"
#include "../fft_gpu_mpi.h"
#include "../fft_gpu_mpi_common.h"
#include "../fft_key.h"
#include "../fft_utils.h"

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
#include "../../offload/offload_fft.h"
#include "../../offload/offload_library.h"
#include "fft_gpu_kernels.h"
#endif

#include "../../base/cp_assert.h"
#include <limits.h>
#include <omp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)

/* cuFFT/hipFFT plan dimensions and the FFT plan cache key use int, so reject
 * local transform dimensions that would not fit before converting them. */
static inline int fft_gpu_checked_int(const size_t value) {
  cp_assert(value <= (size_t)INT_MAX &&
            "FFT dimension or batch count exceeds the backend int limit");
  return (int)value;
}

// GPU-resident buffers used by the distributed GPU FFT driver.
static double complex *driver_buffer_1 = NULL;
static double complex *driver_buffer_2 = NULL;
static size_t driver_buffer_size = 0;

// Device staging buffers owned by the host-facing driver wrappers.  They are
// kept separate from the internal driver buffers so that the device entry
// points can use the latter as scratch while the wrappers stage their inputs
// and outputs.
static double complex *io_buffer_1 = NULL;
static double complex *io_buffer_2 = NULL;
static size_t io_buffer_size = 0;

/* Cache of index/ray maps that have been uploaded to the device. The driver
 * reuses the same host-side index arrays for every transform, so uploading them
 * once per (host pointer, length) avoids repeatedly shipping hundreds of
 * megabytes of index data over PCIe.  An entry is only valid while the host
 * array is alive and unchanged: callers must invalidate the affected host
 * pointer range with fft_gpu_map_cache_invalidate_range() (or flush the whole
 * cache) whenever a mapped host array is freed, reallocated, or modified in
 * place.  In non-NDEBUG builds a content fingerprint is additionally verified
 * on every cache hit to catch violations of this contract. */
#define FFT_GPU_MAP_CACHE_SIZE 32
typedef struct {
  const int *host_ptr; // NULL while the slot is unused
  size_t n;            // number of int elements
  int *dev_ptr;
  size_t capacity;               // allocated capacity in elements
  offloadStream_t upload_stream; // stream that most recently used the map
#ifndef NDEBUG
  uint64_t fingerprint;
#endif
} map_cache_entry;
static map_cache_entry map_cache[FFT_GPU_MAP_CACHE_SIZE];
static int map_cache_count = 0;
static int map_cache_next = 0;
static omp_lock_t map_lock;

#ifndef NDEBUG
/*******************************************************************************
 * \brief Cheap content fingerprint used by debug map-cache validation.
 ******************************************************************************/
static uint64_t map_cache_fingerprint(const int *host_idx, const size_t n) {
  uint64_t hash = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) {
    hash ^= (uint32_t)host_idx[i];
    hash *= 1099511628211ull;
  }
  return hash;
}
#endif

/*******************************************************************************
 * \brief Static variables for retaining objects that are expensive to create.
 * \author Ole Schuett
 ******************************************************************************/
#define FFT_GPU_CACHE_SIZE 64

typedef struct {
  /* Per-thread scratch buffers. They are kept per thread so that concurrent
   * host threads never clobber each other's data movement. */
  double *dev_buffer_1, *dev_buffer_2;
  int *dev_map;
  int map_grid_id;
  size_t valid_map_entries;
  size_t buffer_size, map_size;
  bool initialized;
} gpu_thread_data;

static int number_of_gpu_threads = 1;
static gpu_thread_data *gpu_data = NULL;
static bool is_initialized = false;

/* Shared GPU execution context used by all OpenMP threads: a single stream and
 * a single cuFFT plan cache. Serializing all work on one stream avoids the
 * multi-stream contention seen with one stream per thread, and sharing plans
 * across threads avoids duplicate (expensive) plan creation. The plan cache is
 * protected by a single lock which is held for the whole lookup/create/exec
 * sequence so that a plan cannot be evicted while it is in use. */
static offloadStream_t gpu_stream;
static fft_key_t plan_keys[FFT_GPU_CACHE_SIZE];
static offload_fftHandle *plan_handles[FFT_GPU_CACHE_SIZE];
static int plan_count = 0;
static int plan_oldest = 0;
static omp_lock_t plan_lock;

/* Serializes operations that use the process-global driver/io buffers, the
 * shared stream, and the device index-map cache.  The lock is reentrant so
 * driver entry points can call one another and buffer helpers. */
static fft_gpu_mpi_lock driver_lock;

#define GPU_THREAD_ID omp_get_thread_num()
#define buffer_dev_1 (gpu_data[GPU_THREAD_ID].dev_buffer_1)
#define buffer_dev_2 (gpu_data[GPU_THREAD_ID].dev_buffer_2)
#define ghatmap_dev (gpu_data[GPU_THREAD_ID].dev_map)
#define allocated_buffer_size (gpu_data[GPU_THREAD_ID].buffer_size)
#define allocated_map_size (gpu_data[GPU_THREAD_ID].map_size)

/*******************************************************************************
 * \brief Initialize the per-thread GPU FFT data.
 * \param data Per-thread GPU data to initialize.
 ******************************************************************************/
static void init_thread_data(gpu_thread_data *data) {
  offload_activate_chosen_device();
  data->buffer_size = 1;
  data->map_size = 1;
  data->map_grid_id = -1;
  data->valid_map_entries = 0;
  offloadMalloc((void **)&data->dev_buffer_1, data->buffer_size);
  offloadMalloc((void **)&data->dev_buffer_2, data->buffer_size);
  offloadMalloc((void **)&data->dev_map, data->map_size);
  data->initialized = true;
}

// The index map is immutable for a grid's lifetime. Gather needs only the
// first column; a subsequent half-space scatter may need the second as well.
static void upload_grid_map(const int *map, const int grid_id,
                            const size_t bytes) {
  gpu_thread_data *data = &gpu_data[GPU_THREAD_ID];
  if (grid_id <= 0 || data->map_grid_id != grid_id) {
    data->map_grid_id = grid_id;
    data->valid_map_entries = 0;
  }
  const size_t start = data->valid_map_entries;
  const size_t count = bytes / sizeof(int);
  if (count > start) {
    offloadMemcpyAsyncHtoD(data->dev_map + start, map + start,
                           (count - start) * sizeof(int), gpu_stream);
    data->valid_map_entries = count;
  }
}

static gpu_thread_data *ensure_thread_data(void) {
  offload_activate_chosen_device();
  gpu_thread_data *data = &gpu_data[GPU_THREAD_ID];
  cp_assert(data->initialized);
  return data;
}
#endif

static bool gpu_mpi_initialized = false;

/*******************************************************************************
 * \brief Whether the current grid size is supported by the distributed GPU
 *        FFT backend.
 * \return Return value.
 ******************************************************************************/
bool fft_gpu_mpi_supported(const int npts_global[3], const int proc_grid[2],
                           const bool axis0_half_spectrum) {
#if __FFT_GPU_MPI_BACKEND && defined(__parallel)
  /* The backend calls use the two cartesian sub-communicators, of sizes
   * proc_grid[0] and proc_grid[1]: transforms on sub_comm[0] distribute
   * CP2K axes 2 and 1, transforms on sub_comm[1] distribute CP2K axes 1
   * and 0, where axis 0 is split by its half-spectrum (n/2 + 1 points) in
   * 2D R2C/C2R transforms.  Every rank of a sub-communicator needs a
   * non-empty local box along both axes it distributes. */
  const int limit0 =
      axis0_half_spectrum ? npts_global[0] / 2 + 1 : npts_global[0];
  if ((npts_global[0] > 0 && proc_grid[1] > limit0) ||
      (npts_global[1] > 0 && proc_grid[0] > npts_global[1]) ||
      (npts_global[1] > 0 && proc_grid[1] > npts_global[1]) ||
      (npts_global[2] > 0 && proc_grid[0] > npts_global[2])) {
    return false;
  }
  return true;
#else
  (void)npts_global;
  (void)proc_grid;
  (void)axis0_half_spectrum;
  return false;
#endif
}

/*******************************************************************************
 * \brief Whether the distributed GPU FFT backend is initialized by the GPU
 *        backend.
 * \return Return value.
 ******************************************************************************/
bool fft_gpu_mpi_is_initialized(void) { return gpu_mpi_initialized; }

/*******************************************************************************
 * \brief Initializes the fft_gpu library.
 * \author Ole Schuett
 ******************************************************************************/
int fft_gpu_init(const bool use_mpi) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (is_initialized) {
    return 0;
  }
#if __FFT_GPU_MPI_BACKEND && defined(__parallel)
  // cuFFTMp/rocFFTMp is the distributed FFT backend when an MPI backend is
  // requested (analogous to FFTW-MPI); initialize it here so the GPU driver
  // can use its device entry points without a separate init step.
  if (use_mpi) {
    if (fft_gpu_mpi_init_lib() != 0) {
      return 1;
    }
    gpu_mpi_initialized = true;
  }
#else
  (void)use_mpi;
#endif
  number_of_gpu_threads = omp_get_max_threads();
  if (number_of_gpu_threads < 1)
    number_of_gpu_threads = 1;
  plan_count = 0;
  plan_oldest = 0;
  omp_init_lock(&plan_lock);
  fft_gpu_mpi_lock_init(&driver_lock);
  memset(map_cache, 0, sizeof(map_cache));
  map_cache_count = 0;
  map_cache_next = 0;
  omp_init_lock(&map_lock);
  offload_activate_chosen_device();
  offloadStreamCreate(&gpu_stream);
  gpu_data = calloc(number_of_gpu_threads, sizeof(gpu_thread_data));
  for (int thread_id = 0; thread_id < number_of_gpu_threads; thread_id++) {
    init_thread_data(&gpu_data[thread_id]);
  }
  is_initialized = true;
  return 0;
#else
  (void)use_mpi;
  return 0;
#endif
}

/*******************************************************************************
 * \brief Releases resources held by the fft_gpu library.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_finalize(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (!is_initialized) {
    return;
  }
  fft_gpu_driver_lock();
  offload_activate_chosen_device();
  /* Drain all queued work before tearing down either backend. */
  offloadStreamSynchronize(gpu_stream);
  offloadDeviceSynchronize();
#if __FFT_GPU_MPI_BACKEND && defined(__parallel)
  if (gpu_mpi_initialized) {
    fft_gpu_mpi_finalize_lib();
    gpu_mpi_initialized = false;
  }
#endif
  for (int i = 0; i < plan_count; i++) {
    if (plan_handles[i] != NULL) {
      offload_fftDestroy(*plan_handles[i]);
      free(plan_handles[i]);
      plan_handles[i] = NULL;
    }
  }
  plan_count = 0;
  for (int i = 0; i < map_cache_count; i++) {
    if (map_cache[i].dev_ptr != NULL) {
      offloadFree(map_cache[i].dev_ptr);
      map_cache[i].dev_ptr = NULL;
    }
  }
  map_cache_count = 0;
  map_cache_next = 0;
  omp_destroy_lock(&map_lock);
  offloadStreamDestroy(gpu_stream);
  omp_destroy_lock(&plan_lock);
  for (int thread_id = 0; thread_id < number_of_gpu_threads; thread_id++) {
    gpu_thread_data *data = &gpu_data[thread_id];
    if (data->initialized) {
      offload_activate_chosen_device();
      offloadFree(data->dev_buffer_1);
      offloadFree(data->dev_buffer_2);
      offloadFree(data->dev_map);
    }
  }
  free(gpu_data);
  gpu_data = NULL;
  if (driver_buffer_1 != NULL) {
    offloadFree(driver_buffer_1);
    driver_buffer_1 = NULL;
  }
  if (driver_buffer_2 != NULL) {
    offloadFree(driver_buffer_2);
    driver_buffer_2 = NULL;
  }
  driver_buffer_size = 0;
  if (io_buffer_1 != NULL) {
    offloadFree(io_buffer_1);
    io_buffer_1 = NULL;
  }
  if (io_buffer_2 != NULL) {
    offloadFree(io_buffer_2);
    io_buffer_2 = NULL;
  }
  io_buffer_size = 0;
  is_initialized = false;
  fft_gpu_driver_unlock();
  fft_gpu_mpi_lock_destroy(&driver_lock);
#else
// Nothing to finalize
#endif
}

/*******************************************************************************
 * \brief Acquire the reentrant lock protecting the global GPU driver state.
 ******************************************************************************/
void fft_gpu_driver_lock(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  fft_gpu_mpi_lock_acquire(&driver_lock);
#endif
}

/*******************************************************************************
 * \brief Release the reentrant lock protecting the global GPU driver state.
 ******************************************************************************/
void fft_gpu_driver_unlock(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  fft_gpu_mpi_lock_release(&driver_lock);
#endif
}

/*******************************************************************************
 * \brief Checks size of device buffers and re-allocates them if necessary.
 * \param requested_buffer_size Requested device buffer size in elements.
 * \param requested_map_size Requested index-map size in elements.
 * \author Ole Schuett
 ******************************************************************************/
static void ensure_memory_sizes(const size_t requested_buffer_size,
                                const size_t requested_map_size) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  cp_assert(is_initialized);
  ensure_thread_data();
  if (requested_buffer_size > allocated_buffer_size ||
      requested_map_size > allocated_map_size) {
    /* Make sure no previously enqueued work still references the buffers
     * before they are freed and replaced. */
    offloadDeviceSynchronize();
  }
  if (requested_buffer_size > allocated_buffer_size) {
    offloadFree(buffer_dev_1);
    offloadFree(buffer_dev_2);
    offloadMalloc((void **)&buffer_dev_1, requested_buffer_size);
    offloadMalloc((void **)&buffer_dev_2, requested_buffer_size);
    allocated_buffer_size = requested_buffer_size;
  }
  if (requested_map_size > allocated_map_size) {
    offloadFree(ghatmap_dev);
    offloadMalloc((void **)&ghatmap_dev, requested_map_size);
    allocated_map_size = requested_map_size;
    gpu_data[GPU_THREAD_ID].valid_map_entries = 0;
  }
#else
  (void)requested_buffer_size;
  (void)requested_map_size;
#endif
}

/*******************************************************************************
 * \brief Checks the size of the GPU-resident driver buffers and re-allocates
 *        them if necessary.
 * \param size Requested buffer size in complex elements.
 * \author Frederick Stein
 ******************************************************************************/
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
/*******************************************************************************
 * \brief Ensure the GPU driver buffer can hold at least size elements.
 ******************************************************************************/
void fft_gpu_ensure_buffer_size(const size_t size) {
  cp_assert(is_initialized);
  fft_gpu_driver_lock();
  if (size > driver_buffer_size) {
    offload_activate_chosen_device();
    /* The driver buffers may still be referenced by queued kernels. */
    offloadDeviceSynchronize();
    if (driver_buffer_1 != NULL) {
      offloadFree(driver_buffer_1);
    }
    if (driver_buffer_2 != NULL) {
      offloadFree(driver_buffer_2);
    }
    const size_t bytes = size * sizeof(double complex);
    offloadMalloc((void **)&driver_buffer_1, bytes);
    offloadMalloc((void **)&driver_buffer_2, bytes);
    driver_buffer_size = size;
  }
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Get the first GPU-resident driver buffer.
 * \author Frederick Stein
 ******************************************************************************/
double complex *fft_gpu_get_buffer_1(void) { return driver_buffer_1; }

/*******************************************************************************
 * \brief Get the second GPU-resident driver buffer.
 * \author Frederick Stein
 ******************************************************************************/
double complex *fft_gpu_get_buffer_2(void) { return driver_buffer_2; }

/*******************************************************************************
 * \brief Return the current GPU driver buffer size.
 * \return Return value.
 ******************************************************************************/
size_t fft_gpu_get_buffer_size(void) { return driver_buffer_size; }

/*******************************************************************************
 * \brief Ensure the GPU IO buffers can hold at least size elements.
 ******************************************************************************/
void fft_gpu_ensure_io_buffer_size(const size_t size) {
  cp_assert(is_initialized);
  fft_gpu_driver_lock();
  if (size > io_buffer_size) {
    offload_activate_chosen_device();
    /* The IO buffers may be used on streams other than gpu_stream. */
    if (io_buffer_1 != NULL || io_buffer_2 != NULL)
      offloadDeviceSynchronize();
    if (io_buffer_1 != NULL) {
      offloadFree(io_buffer_1);
    }
    if (io_buffer_2 != NULL) {
      offloadFree(io_buffer_2);
    }
    const size_t bytes = size * sizeof(double complex);
    offloadMalloc((void **)&io_buffer_1, bytes);
    offloadMalloc((void **)&io_buffer_2, bytes);
    io_buffer_size = size;
  }
  fft_gpu_driver_unlock();
}

double complex *fft_gpu_get_io_buffer_1(void) { return io_buffer_1; }

double complex *fft_gpu_get_io_buffer_2(void) { return io_buffer_2; }

/*******************************************************************************
 * \brief Return the GPU driver stream.
 * \return Return value.
 ******************************************************************************/
void *fft_gpu_get_stream(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  ensure_thread_data();
  return (void *)gpu_stream;
#else
  return NULL;
#endif
}

#else
void fft_gpu_ensure_buffer_size(const size_t size) { (void)size; }

double complex *fft_gpu_get_buffer_1(void) { return NULL; }

double complex *fft_gpu_get_buffer_2(void) { return NULL; }

/*******************************************************************************
 * \brief Return the current GPU driver buffer size.
 * \return Return value.
 ******************************************************************************/
size_t fft_gpu_get_buffer_size(void) { return 0; }

void fft_gpu_ensure_io_buffer_size(const size_t size) { (void)size; }

double complex *fft_gpu_get_io_buffer_1(void) { return NULL; }

double complex *fft_gpu_get_io_buffer_2(void) { return NULL; }

/*******************************************************************************
 * \brief Return the GPU driver stream.
 * \return Return value.
 ******************************************************************************/
void *fft_gpu_get_stream(void) { return NULL; }
#endif

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
/*******************************************************************************
 * \brief Return the device index map for the given host indices.
 * \return Return value.
 ******************************************************************************/
int *fft_gpu_get_device_map(const int *host_idx, const size_t n,
                            void *stream) {
  cp_assert(is_initialized);
  if (n == 0) {
    return NULL; // Nothing to upload; matching kernels are no-ops.
  }
  cp_assert(host_idx != NULL);
  offload_activate_chosen_device();
  const offloadStream_t s = (offloadStream_t)stream;
  omp_set_lock(&map_lock);
  int slot = -1;
  for (int i = 0; i < map_cache_count; i++) {
    if (map_cache[i].host_ptr == host_idx && map_cache[i].n == n) {
      slot = i;
      break;
    }
  }
  if (slot >= 0) {
    map_cache_entry *entry = &map_cache[slot];
    /* The cached upload (and previous uses) ran on a possibly different
     * stream. Make it globally visible before reusing the map on this stream,
     * and remember this stream as the last possible consumer. */
    if (entry->upload_stream != s)
      offloadStreamSynchronize(entry->upload_stream);
    entry->upload_stream = s;
#ifndef NDEBUG
    cp_assert(entry->fingerprint == map_cache_fingerprint(host_idx, n) &&
              "FFT GPU map cache: host index map changed without invalidation");
#endif
    int *dev_ptr = entry->dev_ptr;
    omp_unset_lock(&map_lock);
    return dev_ptr;
  }

  slot = -1;
  for (int i = 0; i < map_cache_count; i++) {
    if (map_cache[i].host_ptr == NULL) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    if (map_cache_count < FFT_GPU_MAP_CACHE_SIZE) {
      slot = map_cache_count++;
    } else {
      slot = map_cache_next;
      map_cache_next = (map_cache_next + 1) % FFT_GPU_MAP_CACHE_SIZE;
      /* The victim may still be referenced by previously enqueued work on its
       * last consumer stream. Wait for that stream before recycling its
       * buffer. */
      if (map_cache[slot].upload_stream != NULL)
        offloadStreamSynchronize(map_cache[slot].upload_stream);
    }
  }
  map_cache_entry *entry = &map_cache[slot];
  if (n > entry->capacity) {
    if (entry->dev_ptr != NULL) {
      if (entry->upload_stream != NULL)
        offloadStreamSynchronize(entry->upload_stream);
      offloadFree(entry->dev_ptr);
      entry->dev_ptr = NULL;
    }
    offloadMalloc((void **)&entry->dev_ptr, n * sizeof(int));
    entry->capacity = n;
  }
  offloadMemcpyAsyncHtoD(entry->dev_ptr, host_idx, n * sizeof(int), s);
  entry->host_ptr = host_idx;
  entry->n = n;
  entry->upload_stream = s;
#ifndef NDEBUG
  entry->fingerprint = map_cache_fingerprint(host_idx, n);
#endif
  int *dev_ptr = entry->dev_ptr;
  omp_unset_lock(&map_lock);
  return dev_ptr;
}

/*******************************************************************************
 * \brief Drops cached device index maps inside a host array range.
 ******************************************************************************/
void fft_gpu_map_cache_invalidate_range(const int *base, const size_t n) {
  if (!is_initialized || base == NULL || n == 0) {
    return;
  }
  fft_gpu_driver_lock();
  offload_activate_chosen_device();
  omp_set_lock(&map_lock);
  const uintptr_t begin = (uintptr_t)base;
  const uintptr_t end = begin + n * sizeof(int);
  for (int i = 0; i < map_cache_count; i++) {
    map_cache_entry *entry = &map_cache[i];
    if (entry->host_ptr == NULL)
      continue;
    const uintptr_t ptr = (uintptr_t)entry->host_ptr;
    if (ptr < begin || ptr >= end)
      continue;
    if (entry->dev_ptr != NULL) {
      /* Drain only the stream that may still reference this map entry. */
      if (entry->upload_stream != NULL)
        offloadStreamSynchronize(entry->upload_stream);
      offloadFree(entry->dev_ptr);
    }
    entry->dev_ptr = NULL;
    entry->host_ptr = NULL;
    entry->n = 0;
    entry->capacity = 0;
    entry->upload_stream = NULL;
#ifndef NDEBUG
    entry->fingerprint = 0;
#endif
  }
  omp_unset_lock(&map_lock);
  fft_gpu_driver_unlock();
}

/*******************************************************************************
 * \brief Drops all cached device index maps.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_map_cache_flush(void) {
  if (!is_initialized) {
    return;
  }
  fft_gpu_driver_lock();
  offload_activate_chosen_device();
  omp_set_lock(&map_lock);
  for (int i = 0; i < map_cache_count; i++) {
    map_cache_entry *entry = &map_cache[i];
    if (entry->dev_ptr != NULL) {
      if (entry->upload_stream != NULL)
        offloadStreamSynchronize(entry->upload_stream);
      offloadFree(entry->dev_ptr);
    }
    entry->dev_ptr = NULL;
    entry->host_ptr = NULL;
    entry->n = 0;
    entry->capacity = 0;
    entry->upload_stream = NULL;
#ifndef NDEBUG
    entry->fingerprint = 0;
#endif
  }
  map_cache_count = 0;
  map_cache_next = 0;
  omp_unset_lock(&map_lock);
  fft_gpu_driver_unlock();
}
#else
/*******************************************************************************
 * \brief Return the device index map for the given host indices.
 * \return Return value.
 ******************************************************************************/
int *fft_gpu_get_device_map(const int *host_idx, const size_t n,
                            void *stream) {
  (void)host_idx;
  (void)n;
  (void)stream;
  return NULL;
}

/*******************************************************************************
 * \brief Invalidate a host range in the device index map cache.
 ******************************************************************************/
void fft_gpu_map_cache_invalidate_range(const int *base, const size_t n) {
  (void)base;
  (void)n;
}

/*******************************************************************************
 * \brief Flush the device index map cache.
 ******************************************************************************/
void fft_gpu_map_cache_flush(void) {}
#endif

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_allocate_double(const size_t length, double **buffer) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  cp_assert(is_initialized);
  offload_host_malloc((void **)buffer, length * sizeof(double));
#else
  cp_assert(0 && "FFT backend was compiled without GPU support!");
  (void)length;
  (void)buffer;
#endif
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param length Number of elements.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_allocate_complex(const size_t length, double complex **buffer) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  cp_assert(is_initialized);
  offload_host_malloc((void **)buffer, length * sizeof(double complex));
#else
  cp_assert(0 && "FFT backend was compiled without GPU support!");
  (void)length;
  (void)buffer;
#endif
}

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_free_double(double *buffer) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  cp_assert(is_initialized);
  offload_host_free(buffer);
#else
  cp_assert(0 && "FFT backend was compiled without GPU support!");
  (void)buffer;
#endif
}

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \param buffer Buffer pointer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_free_complex(double complex *buffer) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  cp_assert(is_initialized);
  offload_host_free(buffer);
#else
  cp_assert(0 && "FFT backend was compiled without GPU support!");
  (void)buffer;
#endif
}

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
/*******************************************************************************
 * \brief Fetches an fft plan from the cache. Returns NULL if not found.
 *        The caller must hold plan_lock.
 * \param key Encoded FFT key.
 * \author Ole Schuett
 ******************************************************************************/
static offload_fftHandle *lookup_plan_from_cache(const fft_key_t key) {
  cp_assert(is_initialized);
  for (int i = 0; i < plan_count; i++) {
    if (memcmp(key, plan_keys[i], sizeof(fft_key_t)) == 0)
      return plan_handles[i];
  }
  return NULL;
}

/*******************************************************************************
 * \brief Adds an fft plan to the cache. Assumes ownership of plan's memory.
 *        The caller must hold plan_lock.
 * \param key Encoded FFT key.
 * \param plan FFT plan handle.
 * \author Ole Schuett
 ******************************************************************************/
static void add_plan_to_cache(const fft_key_t key, offload_fftHandle *plan) {
  int slot;
  if (plan_count < FFT_GPU_CACHE_SIZE) {
    slot = plan_count++;
  } else {
    slot = plan_oldest;
    plan_oldest = (plan_oldest + 1) % FFT_GPU_CACHE_SIZE;
    /* Executions release plan_lock before their GPU work completes, so drain
     * the device before destroying an evicted plan. */
    offloadDeviceSynchronize();
    offload_fftDestroy(*plan_handles[slot]);
    free(plan_handles[slot]);
    plan_handles[slot] = NULL;
  }
  memcpy(plan_keys[slot], key, sizeof(fft_key_t));
  plan_handles[slot] = plan;
}

/*******************************************************************************
 * \brief Returns a plan to the cache. Plans stay in the shared cache for the
 *        whole lifetime of the library, so this is a no-op.
 * \param plan FFT plan handle.
 * \author Frederick Stein
 ******************************************************************************/
static void return_plan_to_cache(offload_fftHandle *plan) { (void)plan; }

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_1d(const int direction, const int n, const int m,
                                const bool transpose_in,
                                const bool transpose_out,
                                const int leading_dimension_in,
                                const int leading_dimension_out,
                                const bool inplace) {
  fft_key_t key;
  get_key_1d(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
             transpose_out, leading_dimension_in, leading_dimension_out,
             fft_team_size(), inplace, key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size, inembed, onembed;
    fetch_data_from_key_nd(key, &rank, &fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inpl, &inembed, &onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 1, &fft_size, &inembed, istride, idist, &onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, number_of_ffts);
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_r2c_1d(const int direction, const int n,
                                    const int m, const bool transpose_in,
                                    const bool transpose_out,
                                    const int leading_dimension_in,
                                    const int leading_dimension_out,
                                    const bool inplace) {
  fft_key_t key;
  get_key_1d_r2c(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
                 transpose_out, leading_dimension_in, leading_dimension_out,
                 fft_team_size(), inplace, key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size, inembed, onembed;
    fetch_data_from_key_nd(key, &rank, &fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inpl, &inembed, &onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    if (direction == OFFLOAD_FFT_FORWARD) {
      offload_fftPlanMany(plan, 1, &fft_size, &inembed, istride, idist,
                          &onembed, ostride, odist, OFFLOAD_FFT_D2Z,
                          number_of_ffts);
    } else {
      offload_fftPlanMany(plan, 1, &fft_size, &inembed, istride, idist,
                          &onembed, ostride, odist, OFFLOAD_FFT_Z2D,
                          number_of_ffts);
    }
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_2d(const int direction, const int n[2],
                                const int m, const bool transpose_in,
                                const bool transpose_out, const bool inplace) {
  fft_key_t key;
  const int leading_dimension =
      fft_gpu_checked_int((size_t)n[0] * (size_t)n[1]);
  get_key_2d(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
             transpose_out, transpose_in ? m : leading_dimension,
             transpose_out ? m : leading_dimension, fft_team_size(), inplace,
             key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[2], inembed[2], onembed[2];
    fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inpl, inembed, onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 2, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, number_of_ffts);
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex R2C/C2R-2D-FFT many times
 * on the GPU. Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_r2c_2d(const int direction, const int n[2],
                                    const int m, const bool transpose_in,
                                    const bool transpose_out,
                                    const bool inplace) {
  fft_key_t key;
  const size_t half = (size_t)n[1] / 2 + 1;
  const int input_leading_dimension = fft_gpu_checked_int(
      (size_t)n[0] * (direction == OFFLOAD_FFT_FORWARD
                          ? (inplace ? 2 * half : (size_t)n[1])
                          : half));
  const int output_leading_dimension = fft_gpu_checked_int(
      (size_t)n[0] * (direction == OFFLOAD_FFT_FORWARD
                          ? half
                          : (inplace ? 2 * half : (size_t)n[1])));
  get_key_2d_r2c(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
                 transpose_out,
                 transpose_in ? m : input_leading_dimension,
                 transpose_out ? m : output_leading_dimension,
                 fft_team_size(), inplace, key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[2], inembed[2], onembed[2];
    fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inpl, inembed, onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 2, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, dir ? OFFLOAD_FFT_D2Z : OFFLOAD_FFT_Z2D,
                        number_of_ffts);
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 3D-FFT on the GPU.
 *          Input/output is a DEVICE pointer (data).
 * \param direction FFT direction (forward or backward).
 * \param nx Transform size along x.
 * \param ny Transform size along y.
 * \param nz Transform size along z.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_3d(const int direction, const int nx, const int ny,
                                const int nz, const int number_of_ffts,
                                const bool transpose_in,
                                const bool transpose_out, const bool inplace) {
  fft_key_t key;
  get_key_3d(direction == OFFLOAD_FFT_FORWARD, (const int[]){nx, ny, nz},
             number_of_ffts, transpose_in, transpose_out, fft_team_size(),
             inplace, key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, threads, nffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[3], inembed[3], onembed[3];
    fetch_data_from_key_nd(key, &rank, fft_size, &nffts, &threads, &dir, &inpl,
                           inembed, onembed, &idist, &odist, &istride,
                           &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, rank, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, nffts);
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 3D-FFT on the GPU.
 *          Input/output is a DEVICE pointer (data).
 * \param direction FFT direction (forward or backward).
 * \param nx Transform size along x.
 * \param ny Transform size along y.
 * \param nz Transform size along z.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_register_r2c_3d(const int direction, const int nx,
                                    const int ny, const int nz,
                                    const int number_of_ffts,
                                    const bool transpose_in,
                                    const bool transpose_out,
                                    const bool inplace) {
  fft_key_t key;
  get_key_3d_r2c(direction == OFFLOAD_FFT_FORWARD, (const int[]){nx, ny, nz},
                 number_of_ffts, transpose_in, transpose_out, fft_team_size(),
                 inplace, key);

  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);
  if (plan == NULL) {
    int rank, threads, nffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[3], inembed[3], onembed[3];
    fetch_data_from_key_nd(key, &rank, fft_size, &nffts, &threads, &dir, &inpl,
                           inembed, onembed, &idist, &odist, &istride,
                           &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(
        plan, rank, fft_size, inembed, istride, idist, onembed, ostride, odist,
        direction == OFFLOAD_FFT_FORWARD ? OFFLOAD_FFT_D2Z : OFFLOAD_FFT_Z2D,
        nffts);
    offload_fftSetStream(*plan, gpu_stream);
    add_plan_to_cache(key, plan);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_1d(const int direction, const int n, const int m,
                       const bool transpose_in, const bool transpose_out,
                       const int leading_dimension_in,
                       const int leading_dimension_out, const double *data_in,
                       double *data_out, offloadStream_t stream) {
  fft_key_t key;
  get_key_1d(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
             transpose_out, leading_dimension_in, leading_dimension_out,
             fft_team_size(), data_in == data_out, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inplace;
    int fft_size, inembed, onembed;
    fetch_data_from_key_nd(key, &rank, &fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inplace, &inembed,
                           &onembed, &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 1, &fft_size, &inembed, istride, idist, &onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, number_of_ffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  offload_fftExecZ2Z(*plan, data_in, data_out, direction);
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_r2c_1d(const int direction, const int n, const int m,
                           const bool transpose_in, const bool transpose_out,
                           const int leading_dimension_in,
                           const int leading_dimension_out,
                           const double *data_in, double *data_out,
                           offloadStream_t stream) {
  fft_key_t key;
  get_key_1d_r2c(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
                 transpose_out, leading_dimension_in, leading_dimension_out,
                 fft_team_size(), data_in == data_out, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inplace;
    int fft_size, inembed, onembed;
    fetch_data_from_key_nd(key, &rank, &fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inplace, &inembed,
                           &onembed, &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 1, &fft_size, &inembed, istride, idist, &onembed,
                        ostride, odist, dir ? OFFLOAD_FFT_D2Z : OFFLOAD_FFT_Z2D,
                        number_of_ffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  if (direction == OFFLOAD_FFT_FORWARD) {
    offload_fftExecD2Z(*plan, data_in, data_out);
  } else {
    offload_fftExecZ2D(*plan, data_in, data_out);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 1D-FFT many times on
 *          the GPU.
 *          Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_2d(const int direction, const int n[2], const int m,
                       const bool transpose_in, const bool transpose_out,
                       const double *data_in, double *data_out,
                       offloadStream_t stream) {
  fft_key_t key;
  const int leading_dimension =
      fft_gpu_checked_int((size_t)n[0] * (size_t)n[1]);
  get_key_2d(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
             transpose_out, transpose_in ? m : leading_dimension,
             transpose_out ? m : leading_dimension, fft_team_size(),
             data_in == data_out, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inplace;
    int fft_size[2], inembed[2], onembed[2];
    fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inplace, inembed, onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 2, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, number_of_ffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  offload_fftExecZ2Z(*plan, data_in, data_out, direction);
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex R2C/C2R-2D-FFT many times
 * on the GPU. Input/output are DEVICE pointers (data_in, date_out).
 * \param direction FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_r2c_2d(const int direction, const int n[2], const int m,
                           const bool transpose_in, const bool transpose_out,
                           const double *data_in, double *data_out,
                           offloadStream_t stream) {
  fft_key_t key;
  const bool inplace = data_in == data_out;
  const size_t half = (size_t)n[1] / 2 + 1;
  const int input_leading_dimension = fft_gpu_checked_int(
      (size_t)n[0] * (direction == OFFLOAD_FFT_FORWARD
                          ? (inplace ? 2 * half : (size_t)n[1])
                          : half));
  const int output_leading_dimension = fft_gpu_checked_int(
      (size_t)n[0] * (direction == OFFLOAD_FFT_FORWARD
                          ? half
                          : (inplace ? 2 * half : (size_t)n[1])));
  get_key_2d_r2c(direction == OFFLOAD_FFT_FORWARD, n, m, transpose_in,
                 transpose_out,
                 transpose_in ? m : input_leading_dimension,
                 transpose_out ? m : output_leading_dimension,
                 fft_team_size(), inplace, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, number_of_threads, number_of_ffts, istride, ostride, idist, odist;
    bool dir, inplace;
    int fft_size[2], inembed[2], onembed[2];
    fetch_data_from_key_nd(key, &rank, fft_size, &number_of_ffts,
                           &number_of_threads, &dir, &inplace, inembed, onembed,
                           &idist, &odist, &istride, &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, 2, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, dir ? OFFLOAD_FFT_D2Z : OFFLOAD_FFT_Z2D,
                        number_of_ffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  if (direction == OFFLOAD_FFT_FORWARD) {
    offload_fftExecD2Z(*plan, data_in, data_out);
  } else {
    offload_fftExecZ2D(*plan, data_in, data_out);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 3D-FFT on the GPU.
 *          Input/output is a DEVICE pointer (data).
 * \param direction FFT direction (forward or backward).
 * \param nx Transform size along x.
 * \param ny Transform size along y.
 * \param nz Transform size along z.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_3d(const int direction, const int nx, const int ny,
                       const int nz, const int number_of_ffts,
                       const bool transpose_in, const bool transpose_out,
                       double *data_in, double *data_out,
                       offloadStream_t stream) {
  fft_key_t key;
  get_key_3d(direction == OFFLOAD_FFT_FORWARD, (const int[]){nx, ny, nz},
             number_of_ffts, transpose_in, transpose_out, fft_team_size(),
             data_in == data_out, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, threads, nffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[3], inembed[3], onembed[3];
    fetch_data_from_key_nd(key, &rank, fft_size, &nffts, &threads, &dir, &inpl,
                           inembed, onembed, &idist, &odist, &istride,
                           &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(plan, rank, fft_size, inembed, istride, idist, onembed,
                        ostride, odist, OFFLOAD_FFT_Z2Z, nffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  offload_fftExecZ2Z(*plan, data_in, data_out, direction);
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}

/*******************************************************************************
 * \brief   Performs a scaled double precision complex 3D-FFT on the GPU.
 *          Input/output is a DEVICE pointer (data).
 * \param direction FFT direction (forward or backward).
 * \param nx Transform size along x.
 * \param ny Transform size along y.
 * \param nz Transform size along z.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param data_in Input data buffer.
 * \param data_out Output data buffer.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_r2c_3d(const int direction, const int nx, const int ny,
                           const int nz, const int number_of_ffts,
                           const bool transpose_in, const bool transpose_out,
                           const double *data_in, double *data_out,
                           offloadStream_t stream) {
  fft_key_t key;
  get_key_3d_r2c(direction == OFFLOAD_FFT_FORWARD, (const int[]){nx, ny, nz},
                 number_of_ffts, transpose_in, transpose_out, fft_team_size(),
                 data_in == data_out, key);
  omp_set_lock(&plan_lock);
  offload_fftHandle *plan = lookup_plan_from_cache(key);

  if (plan == NULL) {
    int rank, threads, nffts, istride, ostride, idist, odist;
    bool dir, inpl;
    int fft_size[3], inembed[3], onembed[3];
    fetch_data_from_key_nd(key, &rank, fft_size, &nffts, &threads, &dir, &inpl,
                           inembed, onembed, &idist, &odist, &istride,
                           &ostride);
    plan = malloc(sizeof(offload_fftHandle));
    offload_fftPlanMany(
        plan, rank, fft_size, inembed, istride, idist, onembed, ostride, odist,
        direction == OFFLOAD_FFT_FORWARD ? OFFLOAD_FFT_D2Z : OFFLOAD_FFT_Z2D,
        nffts);
    offload_fftSetStream(*plan, stream);
    add_plan_to_cache(key, plan);
  }

  offload_fftSetStream(*plan, stream);
  if (direction == OFFLOAD_FFT_FORWARD) {
    offload_fftExecD2Z(*plan, data_in, data_out);
  } else {
    offload_fftExecZ2D(*plan, data_in, data_out);
  }
  omp_unset_lock(&plan_lock);
  return_plan_to_cache(plan);
}
#endif

/*******************************************************************************
 * \brief   Performs a (double precision complex) 3D-FFT on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param npts Transform grid dimensions.
 * \param inplace Whether the transform is performed in-place.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_3d_local(const bool dir, const int *npts,
                               const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in,
                               double complex *grid_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (npts[0] == 0 || npts[1] == 0 || npts[2] == 0 || number_of_ffts == 0) {
    return; // Nothing to do.
  }
  // Run FFT on the device.
  fft_gpu_register_3d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, npts[0],
                      npts[1], npts[2], number_of_ffts, transpose_in,
                      transpose_out, grid_in == grid_out);
#else
  (void)dir;
  (void)npts;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a 3D-R2C/C2R-FFT, on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param npts Transform grid dimensions.
 * \param inplace Whether the transform is performed in-place.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_3d_r2c_local(const bool dir, const int *npts,
                                   const bool inplace, const int number_of_ffts,
                                   const bool transpose_in,
                                   const bool transpose_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (npts[0] == 0 || npts[1] == 0 || npts[2] == 0 || number_of_ffts == 0) {
    return; // Nothing to do.
  }

  // Run FFT on the device.
  fft_gpu_register_r2c_3d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE,
                          npts[0], npts[1], npts[2], number_of_ffts,
                          transpose_in, transpose_out, inplace);
#else
  (void)dir;
  (void)npts;
  (void)inplace;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_1d_local(const bool dir, const int n, const size_t m,
                               const bool transpose_in,
                               const bool transpose_out,
                               const size_t leading_dimension_in,
                               const size_t leading_dimension_out,
                               double complex *grid_in,
                               double complex *grid_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n == 0 || m == 0) {
    return; // Nothing to do.
  }

  // Run FFT on the device.
  fft_gpu_register_1d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
                      fft_gpu_checked_int(m), transpose_in, transpose_out,
                      fft_gpu_checked_int(leading_dimension_in),
                      fft_gpu_checked_int(leading_dimension_out),
                      grid_in == grid_out);
#else
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)grid_in;
  (void)grid_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_1d_r2c_local(const int n, const size_t m,
                                   const bool transpose_in,
                                   const bool transpose_out,
                                   const size_t leading_dimension_in,
                                   const size_t leading_dimension_out,
                                   double *grid_in, double complex *grid_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n == 0 || m == 0) {
    return;
  }

  // Run FFT on the device.
  fft_gpu_register_r2c_1d(OFFLOAD_FFT_FORWARD, n, fft_gpu_checked_int(m),
                          transpose_in, transpose_out,
                          fft_gpu_checked_int(leading_dimension_in),
                          fft_gpu_checked_int(leading_dimension_out),
                          (void *)grid_in == (void *)grid_out);
#else
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)grid_in;
  (void)grid_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) C2R 1D-FFT on the GPU.
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param grid_in Input complex data.
 * \param grid_out Output real data.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_register_1d_c2r_local(const int n, const size_t m,
                                   const bool transpose_in,
                                   const bool transpose_out,
                                   const size_t leading_dimension_in,
                                   const size_t leading_dimension_out,
                                   double complex *grid_in, double *grid_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n == 0 || m == 0) {
    return;
  }

  // Run FFT on the device.
  fft_gpu_register_r2c_1d(OFFLOAD_FFT_INVERSE, n, fft_gpu_checked_int(m),
                          transpose_in, transpose_out,
                          fft_gpu_checked_int(leading_dimension_in),
                          fft_gpu_checked_int(leading_dimension_out),
                          (void *)grid_in == (void *)grid_out);
#else
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)grid_in;
  (void)grid_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 2D-FFT on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_register_2d_local(const bool dir, const int n[2], const size_t m,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in,
                               double complex *grid_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n[0] == 0 || n[1] == 0 || m == 0) {
    return;
  }

  // Run FFT on the device.
  fft_gpu_register_2d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
                      fft_gpu_checked_int(m), transpose_in, transpose_out,
                      grid_in == grid_out);
#else
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)grid_in;
  (void)grid_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C/C2R2D-FFT on the GPU.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param inplace Whether the transform is performed in-place.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_2d_r2c_local(const bool dir, const int n[2],
                                   const size_t m, const bool transpose_in,
                                   const bool transpose_out,
                                   const bool inplace) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n[0] == 0 || n[1] == 0 || m == 0) {
    return;
  }

  // Run FFT on the device.
  fft_gpu_register_r2c_2d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
                          fft_gpu_checked_int(m), transpose_in, transpose_out,
                          inplace);
#else
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)inplace;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 3D-FFT on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param npts Transform grid dimensions.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_3d_local(const bool dir, const int *npts, const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      const double complex *zin, double complex *zout) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (npts[0] == 0 || npts[1] == 0 || npts[2] == 0 || number_of_ffts == 0) {
    return; // Nothing to do.
  }

  // Allocate device memory.
  offload_activate_chosen_device();
  const size_t volume = (size_t)npts[0] * npts[1] * npts[2];
  const size_t buffer_size = 2 * sizeof(double) * volume * number_of_ffts;
  ensure_memory_sizes(buffer_size, 0);

  // Upload COMPLEX inputs to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, buffer_size, gpu_stream);

  // Run FFT on the device.
  fft_gpu_3d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, npts[0], npts[1],
             npts[2], number_of_ffts, transpose_in, transpose_out, buffer_dev_1,
             zin != zout ? buffer_dev_2 : buffer_dev_1, gpu_stream);

  // Download to host
  offloadMemcpyAsyncDtoH(zout, zin != zout ? buffer_dev_2 : buffer_dev_1,
                         buffer_size, gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)npts;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a 3D-R2C/C2R-FFT, on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param npts Transform grid dimensions.
 * \param number_of_ffts Number of independent (batched) transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_3d_r2c_local(const double *zin, double *zout, const bool dir,
                          const int *npts, const int number_of_ffts,
                          const bool transpose_in, const bool transpose_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (npts[0] == 0 || npts[1] == 0 || npts[2] == 0 || number_of_ffts == 0) {
    return; // Nothing to do.
  }

  // Allocate device memory. cuFFT halves the last dimension, and the
  // transform is done out-of-place so that neither side needs padding.
  offload_activate_chosen_device();
  const size_t complex_last = (size_t)npts[2] / 2 + 1;
  const size_t padded_last = 2 * complex_last;
  const size_t real_last = zin != zout ? (size_t)npts[2] : padded_last;
  const size_t real_size = sizeof(double) * (size_t)npts[0] * (size_t)npts[1] *
                           real_last * (size_t)number_of_ffts;
  const size_t complex_size =
      sizeof(double) * 2 * (size_t)npts[0] * (size_t)npts[1] * complex_last *
      (size_t)number_of_ffts;
  ensure_memory_sizes(complex_size > real_size ? complex_size : real_size, 0);

  // Upload inputs to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, dir ? real_size : complex_size,
                         gpu_stream);

  // Run FFT on the device.
  fft_gpu_r2c_3d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, npts[0],
                 npts[1], npts[2], number_of_ffts, transpose_in, transpose_out,
                 buffer_dev_1, zin != zout ? buffer_dev_2 : buffer_dev_1,
                 gpu_stream);

  // Download to host
  offloadMemcpyAsyncDtoH(zout, zin != zout ? buffer_dev_2 : buffer_dev_1,
                         dir ? complex_size : real_size, gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)npts;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_1d_local(const bool dir, const int n, const size_t m,
                      const bool transpose_in, const bool transpose_out,
                      const size_t leading_dimension_in,
                      const size_t leading_dimension_out,
                      const double complex *zin, double complex *zout) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n == 0 || m == 0) {
    return; // Nothing to do.
  }

  // Allocate device memory.
  offload_activate_chosen_device();
  const size_t input_elements =
      transpose_in ? (size_t)(n - 1) * leading_dimension_in + m
                   : (m - 1) * leading_dimension_in + (size_t)n;
  const size_t output_elements =
      transpose_out ? (size_t)(n - 1) * leading_dimension_out + m
                    : (m - 1) * leading_dimension_out + (size_t)n;
  const size_t input_size = 2 * sizeof(double) * input_elements;
  const size_t output_size = 2 * sizeof(double) * output_elements;
  ensure_memory_sizes(max_size_t(input_size, output_size), 0);

  // Upload COMPLEX input to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, input_size, gpu_stream);

  // Run FFT on the device.
  double *output_dev = zin != zout ? buffer_dev_2 : buffer_dev_1;
  fft_gpu_1d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
             fft_gpu_checked_int(m), transpose_in, transpose_out,
             fft_gpu_checked_int(leading_dimension_in),
             fft_gpu_checked_int(leading_dimension_out), buffer_dev_1,
             output_dev, gpu_stream);

  // Download only the valid (strided) results so that padding between
  // transforms in the host array is left untouched.
  const size_t element_size = 2 * sizeof(double);
  const size_t width = (size_t)(transpose_out ? m : n) * element_size;
  const size_t height = (size_t)(transpose_out ? n : m);
  const size_t pitch = (size_t)leading_dimension_out * element_size;
  offloadMemcpy2DAsync(zout, pitch, output_dev, pitch, width, height,
                       gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
static void fft_gpu_1d_r2c_impl(const double *zin, double *zout, const bool dir,
                                const int n, const size_t m,
                                const bool transpose_in,
                                const bool transpose_out,
                                const size_t leading_dimension_in,
                                const size_t leading_dimension_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n == 0 || m == 0) {
    return;
  }

  // Allocate device memory.
  offload_activate_chosen_device();
  const size_t padded_length = (size_t)2 * ((size_t)n / 2 + 1);
  const size_t input_extent =
      transpose_in ? (zin != zout && dir ? (size_t)n : padded_length)
                   : (dir ? m : (size_t)2 * m);
  const size_t output_extent =
      transpose_out ? (zin != zout && !dir ? (size_t)n : padded_length)
                    : (!dir ? m : (size_t)2 * m);
  const size_t input_size =
      sizeof(double) * leading_dimension_in * input_extent;
  const size_t output_size =
      sizeof(double) * leading_dimension_out * output_extent;
  ensure_memory_sizes(max_size_t(input_size, output_size), 0);

  // Upload COMPLEX input to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, input_size, gpu_stream);

  // Run FFT on the device.
  fft_gpu_r2c_1d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
                 fft_gpu_checked_int(m), transpose_in, transpose_out,
                 fft_gpu_checked_int(leading_dimension_in),
                 fft_gpu_checked_int(leading_dimension_out), buffer_dev_1,
                 zin != zout ? buffer_dev_2 : buffer_dev_1, gpu_stream);

  // Download COMPLEX results from device.
  offloadMemcpyAsyncDtoH(zout, zin != zout ? buffer_dev_2 : buffer_dev_1,
                         output_size, gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C 1D-FFT on the GPU.
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param zin Input real data.
 * \param zout Output complex data.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_r2c_local(const int n, const size_t m,
                          const bool transpose_in, const bool transpose_out,
                          const size_t leading_dimension_in,
                          const size_t leading_dimension_out, const double *zin,
                          double complex *zout) {
  fft_gpu_1d_r2c_impl(zin, (double *)zout, true, n, m, transpose_in,
                      transpose_out, leading_dimension_in,
                      leading_dimension_out);
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) C2R 1D-FFT on the GPU.
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \param leading_dimension_in Leading dimension of the input array.
 * \param leading_dimension_out Leading dimension of the output array.
 * \param zin Input complex data.
 * \param zout Output real data.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_c2r_local(const int n, const size_t m,
                          const bool transpose_in, const bool transpose_out,
                          const size_t leading_dimension_in,
                          const size_t leading_dimension_out,
                          const double complex *zin, double *zout) {
  fft_gpu_1d_r2c_impl((const double *)zin, zout, false, n, m, transpose_in,
                      transpose_out, leading_dimension_in,
                      leading_dimension_out);
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) 2D-FFT on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_2d_local(const bool dir, const int n[2], const size_t m,
                      const bool transpose_in, const bool transpose_out,
                      const double complex *zin, double complex *zout) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n[0] == 0 || n[1] == 0 || m == 0) {
    return;
  }

  // Allocate device memory.
  offload_activate_chosen_device();
  const size_t buffer_size =
      2 * sizeof(double) * (size_t)n[0] * (size_t)n[1] * m;
  ensure_memory_sizes(buffer_size, 0);

  // Upload COMPLEX input to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, buffer_size, gpu_stream);

  // Run FFT on the device.
  fft_gpu_2d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
             fft_gpu_checked_int(m), transpose_in, transpose_out, buffer_dev_1,
             zin != zout ? buffer_dev_2 : buffer_dev_1, gpu_stream);

  // Download COMPLEX results from device.
  offloadMemcpyAsyncDtoH(zout, zin != zout ? buffer_dev_2 : buffer_dev_1,
                         buffer_size, gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C/C2R2D-FFT on the GPU.
 * \param zin Input complex data.
 * \param zout Output complex data.
 * \param dir FFT direction (forward or backward).
 * \param n Transform length.
 * \param m Number of transforms.
 * \param transpose_in Whether the input array uses the transposed layout.
 * \param transpose_out Whether the output array uses the transposed layout.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_2d_r2c_local(const double *zin, double *zout, const bool dir,
                          const int n[2], const size_t m,
                          const bool transpose_in, const bool transpose_out) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  // Check inputs.
  if (n[0] == 0 || n[1] == 0 || m == 0) {
    return;
  }

  // Allocate device memory.
  offload_activate_chosen_device();
  const size_t padded_second = (size_t)2 * ((size_t)n[1] / 2 + 1);
  const size_t input_extent =
      zin != zout && dir ? (size_t)n[1] : padded_second;
  const size_t output_extent =
      zin != zout && !dir ? (size_t)n[1] : padded_second;
  const size_t input_size =
      sizeof(double) * (size_t)n[0] * input_extent * m;
  const size_t output_size =
      sizeof(double) * (size_t)n[0] * output_extent * m;
  ensure_memory_sizes(max_size_t(input_size, output_size), 0);

  // Upload COMPLEX input to device.
  offloadMemcpyAsyncHtoD(buffer_dev_1, zin, input_size, gpu_stream);

  // Run FFT on the device.
  fft_gpu_r2c_2d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
                 fft_gpu_checked_int(m), transpose_in, transpose_out,
                 buffer_dev_1, zin != zout ? buffer_dev_2 : buffer_dev_1,
                 gpu_stream);

  // Download COMPLEX results from device.
  offloadMemcpyAsyncDtoH(zout, zin != zout ? buffer_dev_2 : buffer_dev_1,
                         output_size, gpu_stream);
  offloadStreamSynchronize(gpu_stream);
#else
  (void)zin;
  (void)zout;
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
#endif
}

/*******************************************************************************
 * \brief   Performs a 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_local_device(const bool dir, const int n, const size_t m,
                             const bool transpose_in, const bool transpose_out,
                             const size_t leading_dimension_in,
                             const size_t leading_dimension_out,
                             const double complex *zin, double complex *zout,
                             void *stream) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (n == 0 || m == 0) {
    return;
  }
  offload_activate_chosen_device();
  fft_gpu_1d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
             fft_gpu_checked_int(m), transpose_in, transpose_out,
             fft_gpu_checked_int(leading_dimension_in),
             fft_gpu_checked_int(leading_dimension_out), (const double *)zin,
             (double *)zout, (offloadStream_t)stream);
#else
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)zin;
  (void)zout;
  (void)stream;
#endif
}

/*******************************************************************************
 * \brief   Performs an R2C 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_r2c_local_device(
    const int n, const size_t m, const bool transpose_in,
    const bool transpose_out, const size_t leading_dimension_in,
    const size_t leading_dimension_out, const double *zin,
    double complex *zout, void *stream) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (n == 0 || m == 0) {
    return;
  }
  offload_activate_chosen_device();
  fft_gpu_r2c_1d(OFFLOAD_FFT_FORWARD, n, fft_gpu_checked_int(m),
                 transpose_in, transpose_out,
                 fft_gpu_checked_int(leading_dimension_in),
                 fft_gpu_checked_int(leading_dimension_out), zin,
                 (double *)zout, (offloadStream_t)stream);
#else
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)zin;
  (void)zout;
  (void)stream;
#endif
}

/*******************************************************************************
 * \brief   Performs a C2R 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_c2r_local_device(
    const int n, const size_t m, const bool transpose_in,
    const bool transpose_out, const size_t leading_dimension_in,
    const size_t leading_dimension_out, const double complex *zin,
    double *zout, void *stream) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (n == 0 || m == 0) {
    return;
  }
  offload_activate_chosen_device();
  fft_gpu_r2c_1d(OFFLOAD_FFT_INVERSE, n, fft_gpu_checked_int(m),
                 transpose_in, transpose_out,
                 fft_gpu_checked_int(leading_dimension_in),
                 fft_gpu_checked_int(leading_dimension_out),
                 (const double *)zin, zout, (offloadStream_t)stream);
#else
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)leading_dimension_in;
  (void)leading_dimension_out;
  (void)zin;
  (void)zout;
  (void)stream;
#endif
}

/*******************************************************************************
 * \brief   Performs a 2D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_2d_local_device(const bool dir, const int n[2], const size_t m,
                             const bool transpose_in, const bool transpose_out,
                             const double complex *zin, double complex *zout,
                             void *stream) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (n[0] == 0 || n[1] == 0 || m == 0) {
    return;
  }
  offload_activate_chosen_device();
  fft_gpu_2d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, n,
             fft_gpu_checked_int(m), transpose_in, transpose_out,
             (const double *)zin, (double *)zout, (offloadStream_t)stream);
#else
  (void)dir;
  (void)n;
  (void)m;
  (void)transpose_in;
  (void)transpose_out;
  (void)zin;
  (void)zout;
  (void)stream;
#endif
}

/*******************************************************************************
 * \brief   Performs a 3D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_3d_local_device(const bool dir, const int *npts,
                             const int number_of_ffts, const bool transpose_in,
                             const bool transpose_out,
                             const double complex *zin, double complex *zout,
                             void *stream) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  if (npts[0] == 0 || npts[1] == 0 || npts[2] == 0 || number_of_ffts == 0) {
    return;
  }
  offload_activate_chosen_device();
  fft_gpu_3d(dir ? OFFLOAD_FFT_FORWARD : OFFLOAD_FFT_INVERSE, npts[0], npts[1],
             npts[2], number_of_ffts, transpose_in, transpose_out,
             (double *)zin, (double *)zout, (offloadStream_t)stream);
#else
  (void)dir;
  (void)npts;
  (void)number_of_ffts;
  (void)transpose_in;
  (void)transpose_out;
  (void)zin;
  (void)zout;
  (void)stream;
#endif
}

// EOF
