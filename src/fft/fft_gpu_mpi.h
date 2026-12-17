/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_GPU_MPI_H
#define FFT_GPU_MPI_H

#include "../mpiwrap/cp_mpi.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>

/* Whether a distributed GPU FFT backend (cuFFTMp or rocFFTMp) is compiled
 * in.  The shared FFT drivers use this macro instead of testing the backend
 * macros directly.  CMake defines it when a backend is compiled in; the
 * fallback below keeps the macro always defined. */
#ifndef __FFT_GPU_MPI_BACKEND
#if defined(__CUFFTMP) || defined(__ROCFFTMP)
#define __FFT_GPU_MPI_BACKEND 1
#else
#define __FFT_GPU_MPI_BACKEND 0
#endif
#endif

/*******************************************************************************
 * \brief Initialize the distributed GPU FFT backend.
 * \author CP2K developers
 ******************************************************************************/
int fft_gpu_mpi_init_lib(void);

/*******************************************************************************
 * \brief Finalize the distributed GPU FFT backend and release all plans.
 * \author CP2K developers
 ******************************************************************************/
void fft_gpu_mpi_finalize_lib(void);

/*******************************************************************************
 * \brief Release cached distributed plans associated with a communicator.
 *
 * Called when a grid layout is destroyed so that the plan cache does not keep
 * duplicated communicators, plans, and workspaces alive for the whole process
 * lifetime.  Plans are keyed by the communicator's rank group, so this drops
 * every cached plan created for that group (including idle-rank placeholder
 * entries) on the calling rank.  It is safe to call from all ranks when the
 * grid communicator is freed; the cache-miss protocol synchronizes any later
 * recreation across ranks even if cache states temporarily differ.
 * \param comm Communicator whose cached plans should be released.
 ******************************************************************************/
void fft_gpu_mpi_release_comm_plans(const cp_mpi_comm_t comm);

/*******************************************************************************
 * \brief Register (create) a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_distributed(const bool direction,
                                         const int npts_global[2],
                                         const int number_of_ffts,
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out);

/*******************************************************************************
 * \brief Register (create) a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_r2c_distributed(const int npts_global[2],
                                             const int number_of_ffts,
                                             const cp_mpi_comm_t comm,
                                             double *restrict grid_in,
                                             double complex *restrict grid_out);

/*******************************************************************************
 * \brief Register (create) a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_2d_c2r_distributed(const int npts_global[2],
                                             const int number_of_ffts,
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out);

/*******************************************************************************
 * \brief Register (create) a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_distributed(const bool direction,
                                         const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         double complex *restrict grid_in,
                                         double complex *restrict grid_out);

/*******************************************************************************
 * \brief Register (create) a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_r2c_distributed(const int npts_global[3],
                                             const cp_mpi_comm_t comm,
                                             double *restrict grid_in,
                                             double complex *restrict grid_out);

/*******************************************************************************
 * \brief Register (create) a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_register_3d_c2r_distributed(const int npts_global[3],
                                             const cp_mpi_comm_t comm,
                                             double complex *restrict grid_in,
                                             double *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 2D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed(const bool direction, const int npts_global[2],
                                const int number_of_ffts,
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 2D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 2D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed(const int npts_global[2],
                                    const int number_of_ffts,
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 3D C2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed(const bool direction, const int npts_global[3],
                                const cp_mpi_comm_t comm,
                                double complex *restrict grid_in,
                                double complex *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 3D R2C FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double *restrict grid_in,
                                    double complex *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 3D C2R FFT.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed(const int npts_global[3],
                                    const cp_mpi_comm_t comm,
                                    double complex *restrict grid_in,
                                    double *restrict grid_out);

/*******************************************************************************
 * \brief Performs a distributed 3D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_distributed_device(const bool direction,
                                       const int npts_global[3],
                                       const cp_mpi_comm_t comm,
                                       const void *dev_in, void *dev_out,
                                       void *stream);

/*******************************************************************************
 * \brief Performs a distributed 3D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_r2c_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream);

/*******************************************************************************
 * \brief Performs a distributed 3D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_3d_c2r_distributed_device(const int npts_global[3],
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream);

/*******************************************************************************
 * \brief Performs a distributed 2D C2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_distributed_device(
    const bool direction, const int npts_global[2], const int number_of_ffts,
    const cp_mpi_comm_t comm, const void *dev_in, void *dev_out, void *stream);

/*******************************************************************************
 * \brief Performs a distributed 2D R2C FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_r2c_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream);

/*******************************************************************************
 * \brief Performs a distributed 2D C2R FFT directly on device buffers.
 ******************************************************************************/
void fft_gpu_mpi_2d_c2r_distributed_device(const int npts_global[2],
                                           const int number_of_ffts,
                                           const cp_mpi_comm_t comm,
                                           const void *dev_in, void *dev_out,
                                           void *stream);

/*******************************************************************************
 * \brief Sizes of the local buffers of a distributed 2D C2C FFT.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes(const int npts_global[2],
                                     const int number_of_ffts,
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start);

/*******************************************************************************
 * \brief Sizes of the local buffers of a distributed 2D R2C FFT.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_2d_distributed_sizes_r2c(const int npts_global[2],
                                         const int number_of_ffts,
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start);

/*******************************************************************************
 * \brief Sizes of the local buffers of a distributed 3D C2C FFT.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes(const int npts_global[3],
                                     const cp_mpi_comm_t comm, int *local_n0,
                                     int *local_n0_start, int *local_n1,
                                     int *local_n1_start);

/*******************************************************************************
 * \brief Sizes of the local buffers of a distributed 3D R2C FFT.
 ******************************************************************************/
ptrdiff_t fft_gpu_mpi_3d_distributed_sizes_r2c(const int npts_global[3],
                                         const cp_mpi_comm_t comm,
                                         int *local_n0, int *local_n0_start,
                                         int *local_n1, int *local_n1_start);

#endif /* FFT_GPU_MPI_H */
