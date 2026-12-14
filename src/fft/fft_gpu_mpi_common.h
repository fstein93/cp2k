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
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 0 distributed).
 * \param ro Staging buffer in the contiguous layout.
 * \param host Buffer in the FFTW transposed layout.
 * \param l0 Local extent along the distributed axis 0.
 * \param n1 Global extent along axis 1.
 * \param seg Innermost extent in the staging layout.
 * \param host_last Innermost extent in the host layout.
 * \param H Number of batched transforms.
 * \param dim3 Whether this is a 3D transform.
 * \param esize Size of one element in bytes.
 * \param b Batch index.
 * \param to_ro Copy direction: host -> staging if true, staging -> host
 *        otherwise.
 ******************************************************************************/
void fft_gpu_mpi_pack_dim0(char *restrict ro, const char *restrict host,
                           const int l0, const int n1, const int seg,
                           const int host_last, const int H, const bool dim3,
                           const size_t esize, const int b, const bool to_ro);

/*******************************************************************************
 * \brief Copy one batch between the host (FFTW transposed layout) and the
 *        contiguous row-major layout expected by the distributed backend
 *        (dim 1 distributed).
 * \param ro Staging buffer in the contiguous layout.
 * \param host Buffer in the FFTW transposed layout.
 * \param n0 Global extent along axis 0.
 * \param l1 Local extent along the distributed axis 1.
 * \param seg Innermost extent in the staging layout.
 * \param host_last Innermost extent in the host layout.
 * \param H Number of batched transforms.
 * \param dim3 Whether this is a 3D transform.
 * \param fast_layout If true, the staging buffer of a 3D transform uses
 *        [n0][seg][l1] ordering with the distributed axis contiguous instead
 *        of [n0][l1][seg] (used by the rocFFTMp 3D C2C fast layout).
 * \param esize Size of one element in bytes.
 * \param b Batch index.
 * \param to_ro Copy direction: host -> staging if true, staging -> host
 *        otherwise.
 ******************************************************************************/
void fft_gpu_mpi_pack_dim1(char *restrict ro, const char *restrict host,
                           const int n0, const int l1, const int seg,
                           const int host_last, const int H, const bool dim3,
                           const bool fast_layout, const size_t esize,
                           const int b, const bool to_ro);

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
                                const int seg, const int host_last,
                                const int b, const int H, const bool dim3);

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
                                const int seg, const int host_last,
                                const int b, const int H, const bool dim3);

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

#endif /* FFT_GPU_MPI_COMMON_H */
