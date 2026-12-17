/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#include <complex.h>
#include <stdbool.h>
#include <stddef.h>

/*******************************************************************************
 * \brief Initializes the fft_gpu library.
 * \author Ole Schuett
 ******************************************************************************/
int fft_gpu_init(const bool use_mpi);

/*******************************************************************************
 * \brief Releases resources held by the fft_gpu library.
 * \author Ole Schuett
 ******************************************************************************/
void fft_gpu_finalize(void);

/*******************************************************************************
 * \brief Whether the current grid size is supported by the distributed GPU
 *        FFT backend.
 ******************************************************************************/
bool fft_gpu_mpi_supported(const int npts_global[3], const int proc_grid[2],
                           const bool axis0_half_spectrum);

/*******************************************************************************
 * \brief Whether the distributed GPU FFT backend is initialized by the GPU
 *        backend.
 ******************************************************************************/
bool fft_gpu_mpi_is_initialized(void);

/*******************************************************************************
 * \brief Checks the size of the GPU-resident driver buffers and re-allocates
 *        them if necessary.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_ensure_buffer_size(const size_t size);

/*******************************************************************************
 * \brief Get the first GPU-resident driver buffer.
 * \author Frederick Stein
 ******************************************************************************/
double complex *fft_gpu_get_buffer_1(void);

/*******************************************************************************
 * \brief Get the second GPU-resident driver buffer.
 * \author Frederick Stein
 ******************************************************************************/
double complex *fft_gpu_get_buffer_2(void);

/*******************************************************************************
 * \brief Get the size of the GPU-resident driver buffers in elements.
 * \author Frederick Stein
 ******************************************************************************/
size_t fft_gpu_get_buffer_size(void);

/*******************************************************************************
 * \brief Checks the size of the host-wrapper staging device buffers and
 *        re-allocates them if necessary.
 ******************************************************************************/
void fft_gpu_ensure_io_buffer_size(const size_t size);

/*******************************************************************************
 * \brief Get the first host-wrapper staging device buffer.
 ******************************************************************************/
double complex *fft_gpu_get_io_buffer_1(void);

/*******************************************************************************
 * \brief Get the second host-wrapper staging device buffer.
 ******************************************************************************/
double complex *fft_gpu_get_io_buffer_2(void);

/*******************************************************************************
 * \brief Returns a device buffer holding a copy of the given host-side index
 *        map, uploading it only if it is not already cached.
 *
 * The caller must hold fft_gpu_driver_lock() across the use of the returned
 * pointer so that concurrent map-cache eviction or invalidation cannot free
 * it.  Cache entries are keyed by (host_idx, n) and assume the host array is
 * immutable for its lifetime; callers must invalidate the cache with
 * fft_gpu_map_cache_invalidate_range() before freeing, reallocating, or
 * modifying a host index array in place.  In validation builds the cache also
 * stores a fingerprint of the host contents and verifies it on every hit.
 * \author Frederick Stein
 ******************************************************************************/
int *fft_gpu_get_device_map(const int *host_idx, const size_t n, void *stream);

/*******************************************************************************
 * \brief Drops cached device index maps whose host pointer lies inside the
 *        given host array range [base, base + n).
 *
 * The range form is required because some callers upload interior pointers of
 * a larger host-side map array.  Only the affected cache entries are freed,
 * and their last consumer stream is drained instead of the whole device, so
 * rebuilding unrelated grids does not stall all GPU work.
 * \param base First element of the host array being invalidated.
 * \param n Number of int elements in the host array.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_map_cache_invalidate_range(const int *base, const size_t n);

/*******************************************************************************
 * \brief Drops all cached device index maps.  Must be called before any host
 *        index array that may have been passed to fft_gpu_get_device_map() is
 *        freed, reallocated, or modified in place.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_map_cache_flush(void);

/*******************************************************************************
 * \brief Serialize access to the process-global GPU driver buffers, stream,
 *        map cache, and cached device plans.  The lock is reentrant per OpenMP
 *        thread; callers using the buffer/map getters must hold it for the
 *        entire operation.
 ******************************************************************************/
void fft_gpu_driver_lock(void);
void fft_gpu_driver_unlock(void);

/*******************************************************************************
 * \brief Get the GPU stream used by the FFT backend on the current thread.
 * \author Frederick Stein
 ******************************************************************************/
void *fft_gpu_get_stream(void);

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_allocate_double(const size_t length, double **buffer);

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_allocate_complex(const size_t length, double complex **buffer);

/*******************************************************************************
 * \brief Allocate buffer of type double.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_free_double(double *buffer);

/*******************************************************************************
 * \brief Allocate buffer of type double complex.
 * \author Frederick Stein
 ******************************************************************************/
void fft_gpu_free_complex(double complex *buffer);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_1d_local(const bool dir, const int n, const size_t m,
                               const bool transpose_in,
                               const bool transpose_out,
                               const size_t leading_dimension_in,
                               const size_t leading_dimension_out,
                               double complex *grid_in,
                               double complex *grid_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C 1D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_1d_r2c_local(const int n, const size_t m,
                                   const bool transpose_in,
                                   const bool transpose_out,
                                   const size_t leading_dimension_in,
                                   const size_t leading_dimension_out,
                                   double *grid_in, double complex *grid_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) C2R 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_register_1d_c2r_local(const int n, const size_t m,
                                   const bool transpose_in,
                                   const bool transpose_out,
                                   const size_t leading_dimension_in,
                                   const size_t leading_dimension_out,
                                   double complex *grid_in, double *grid_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_register_2d_local(const bool dir, const int n[2], const size_t m,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in,
                               double complex *grid_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_register_2d_r2c_local(const bool dir, const int n[2],
                                   const size_t m, const bool transpose_in,
                                   const bool transpose_out,
                                   const bool inplace);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 3D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_3d_local(const bool dir, const int *npts,
                               const int number_of_ffts,
                               const bool transpose_in,
                               const bool transpose_out,
                               double complex *grid_in,
                               double complex *grid_out);

/*******************************************************************************
 * \brief   Performs a 3D-R2C/C2R-FFT, on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_register_3d_r2c_local(const bool dir, const int *npts,
                                   const bool inplace, const int number_of_ffts,
                                   const bool transpose_in,
                                   const bool transpose_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_1d_local(const bool dir, const int n, const size_t m,
                      const bool transpose_in, const bool transpose_out,
                      const size_t leading_dimension_in,
                      const size_t leading_dimension_out,
                      const double complex *zin, double complex *zout);

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C 1D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_1d_r2c_local(const int n, const size_t m,
                          const bool transpose_in, const bool transpose_out,
                          const size_t leading_dimension_in,
                          const size_t leading_dimension_out, const double *zin,
                          double complex *zout);

/*******************************************************************************
 * \brief   Performs a (double precision complex) C2R 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_c2r_local(const int n, const size_t m,
                          const bool transpose_in, const bool transpose_out,
                          const size_t leading_dimension_in,
                          const size_t leading_dimension_out,
                          const double complex *zin, double *zout);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_2d_local(const bool dir, const int n[2], const size_t m,
                      const bool transpose_in, const bool transpose_out,
                      const double complex *zin, double complex *zout);

/*******************************************************************************
 * \brief   Performs a (double precision complex) R2C 1D-FFT on the GPU.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_2d_r2c_local(const double *zin, double *zout, const bool dir,
                          const int n[2], const size_t m,
                          const bool transpose_in, const bool transpose_out);

/*******************************************************************************
 * \brief   Performs a (double precision complex) 3D-FFT on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_3d_local(const bool dir, const int *npts, const int number_of_ffts,
                      const bool transpose_in, const bool transpose_out,
                      const double complex *zin, double complex *zout);

/*******************************************************************************
 * \brief   Performs a 3D-R2C/C2R-FFT, on the GPU.
 * \author  Andreas Gloess, Ole Schuett
 ******************************************************************************/
void fft_gpu_3d_r2c_local(const double *zin, double *zout, const bool dir,
                          const int *npts, const int number_of_ffts,
                          const bool transpose_in, const bool transpose_out);

/*******************************************************************************
 * \brief   Performs a 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_local_device(const bool dir, const int n, const size_t m,
                             const bool transpose_in, const bool transpose_out,
                             const size_t leading_dimension_in,
                             const size_t leading_dimension_out,
                             const double complex *zin, double complex *zout,
                             void *stream);

/*******************************************************************************
 * \brief   Performs an R2C 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_r2c_local_device(
    const int n, const size_t m, const bool transpose_in,
    const bool transpose_out, const size_t leading_dimension_in,
    const size_t leading_dimension_out, const double *zin,
    double complex *zout, void *stream);

/*******************************************************************************
 * \brief   Performs a C2R 1D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_1d_c2r_local_device(
    const int n, const size_t m, const bool transpose_in,
    const bool transpose_out, const size_t leading_dimension_in,
    const size_t leading_dimension_out, const double complex *zin, double *zout,
    void *stream);

/*******************************************************************************
 * \brief   Performs a 2D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_2d_local_device(const bool dir, const int n[2], const size_t m,
                             const bool transpose_in, const bool transpose_out,
                             const double complex *zin, double complex *zout,
                             void *stream);

/*******************************************************************************
 * \brief   Performs a 3D-FFT on the GPU using GPU-resident buffers.
 * \author  Frederick Stein
 ******************************************************************************/
void fft_gpu_3d_local_device(const bool dir, const int *npts,
                             const int number_of_ffts, const bool transpose_in,
                             const bool transpose_out,
                             const double complex *zin, double complex *zout,
                             void *stream);

// EOF
