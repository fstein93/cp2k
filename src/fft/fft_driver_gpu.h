/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_DRIVER_GPU_H
#define FFT_DRIVER_GPU_H

#include "../mpiwrap/cp_mpi.h"
#include "fft_redistribution.h"

#include <complex.h>
#include <stdbool.h>

/*******************************************************************************
 * \brief Registers all FFTs using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_blocked(const int npts_global[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int (*proc2local_gs)[3][2], cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Registers all FFTs using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_r2c_blocked(const int npts_global[3],
                                     const int npts_global_gspace[3],
                                     int (*proc2local_rs)[3][2],
                                     int (*proc2local_ms)[3][2],
                                     int (*proc2local_gs)[3][2],
                                     cp_mpi_comm_t comm,
                                     const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_ray(const int npts_global[3],
                             int (*proc2local_rs)[3][2],
                             int (*proc2local_ms)[3][2], int *rays_per_process,
                             cp_mpi_comm_t comm,
                             const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Registers all FFTs using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_register_3d_gpu_r2c_ray(const int npts_global[3],
                                 const int npts_global_gspace[3],
                                 int (*proc2local_rs)[3][2],
                                 int (*proc2local_ms)[3][2],
                                 int *rays_per_process, cp_mpi_comm_t comm,
                                 const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_blocked(const double complex *grid_rs,
                           bool is_complex, double complex *grid_gs,
                           int *index_to_cart, const int npts_gs_local,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], bool reuse_input);

/*******************************************************************************
 * \brief Device entry point for a forward 3D-FFT (blocked). Operates on device
 *        grid pointers and enqueues all work on the supplied stream. When
 *        reuse_input is true the input buffer is used directly as the initial
 *        work buffer (avoiding a D2D copy) and is overwritten; it must then be
 *        large enough for the largest intermediate buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_blocked_device(
    const double complex *grid_rs, bool is_complex,
    double complex *grid_gs, int *index_to_cart,
    const int npts_gs_local, const int npts_global[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_blocked(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Device entry point for a forward R2C 3D-FFT (blocked). Operates on
 *        device grid pointers and enqueues all work on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_blocked_device(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_cart_pos)[2], int (*index_to_cart_neg)[2],
    int number_of_positive_points, int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_blocked(const double complex *grid_gs,
                           int *index_to_cart, int number_of_local_gpts,
                           double complex *grid_rs, bool is_complex,
                           const int npts_global[3], int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_gs)[3][2],
                           int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], bool reuse_input);

/*******************************************************************************
 * \brief Device entry point for a backward 3D-FFT (blocked). Operates on device
 *        grid pointers and enqueues all work on the supplied stream. When
 *        reuse_input is true the input buffer is used directly as the initial
 *        work buffer (avoiding a D2D copy) and is overwritten; it must then be
 *        large enough for the largest intermediate buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_blocked_device(
    const double complex *grid_gs, int *index_to_cart,
    int number_of_local_gpts, double complex *grid_rs, bool is_complex,
    const int npts_global[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_gs)[3][2],
    int (*proc2local_x_gs)[2], int (*proc2local_y_gs)[2],
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT using a blocked distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_blocked(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_local_gpts, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Device entry point for a backward C2R 3D-FFT (blocked). Operates on
 *        device grid pointers and enqueues all work on the supplied stream.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_blocked_device(
    const double complex *restrict grid_gs, int (*index_to_cart_pos)[2],
    int number_of_local_gpts, double *restrict grid_rs,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_gs)[3][2], int (*proc2local_x_gs)[2],
    int (*proc2local_y_gs)[2], fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_ray(const double complex *grid_rs, bool is_complex,
                       double complex *grid_gs,
                       const int npts_gs_local, const int npts_global[3],
                       int *index_to_cart, int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT using a ray distribution.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_r2c_ray(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points,
    const int npts_global[3], const int npts_global_gspace[3],
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_x_gs)[2], int *rays_per_process,
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_ray(const double complex *grid_gs, int *index_to_g,
                       int number_of_local_gpts,
                       double complex *grid_rs, bool is_complex,
                       const int npts_global[3], int (*proc2local_rs)[3][2],
                       int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
                       int *rays_per_process,
                       fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
                       const cp_mpi_comm_t sub_comm[2], bool reuse_input);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT overwriting the buffers.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_bw_c2r_ray(const double complex *restrict grid_gs,
                           int (*index_to_ray_pos)[2],
                           int number_of_positive_points,
                           int number_of_positive_conj,
                           int (*index_to_ray_z0)[2],
                           int number_of_ray_z0_points,
                           double *restrict grid_rs, const int npts_global[3],
                           const int npts_global_gspace[3],
                           int (*proc2local_rs)[3][2],
                           int (*proc2local_ms)[3][2],
                           int (*proc2local_x_gs)[2], int *rays_per_process,
                           fft_redistribution_t *redistribution,
                           cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2]);

/*******************************************************************************
 * \brief Device entry points for the ray-distributed 3D FFTs. They operate on
 *        device grid pointers and synchronize on the supplied stream. For the
 *        C2C variants, reuse_input uses the input buffer directly as the initial
 *        work buffer (avoiding a D2D copy) and overwrites it; the input buffer
 *        must then be large enough for the largest intermediate buffer.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_gpu_fw_ray_device(
    const double complex *grid_rs, bool is_complex,
    double complex *grid_gs, const int npts_gs_local,
    const int npts_global[3], int *index_to_cart,
    int (*proc2local_rs)[3][2], int (*proc2local_ms)[3][2],
    int (*proc2local_x_gs)[2], int *rays_per_process,
    fft_redistribution_t *redistribution, cp_mpi_comm_t comm,
    const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input);

void fft_3d_gpu_fw_r2c_ray_device(
    const double *restrict grid_rs, double complex *restrict grid_gs,
    int (*index_to_ray_pos)[2], int (*index_to_ray_neg)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int number_of_negative_points, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream);

void fft_3d_gpu_bw_ray_device(const double complex *grid_gs,
                              int *index_to_g, int number_of_local_gpts,
                              double complex *grid_rs, bool is_complex,
                              const int npts_global[3],
                              int (*proc2local_rs)[3][2],
                              int (*proc2local_ms)[3][2],
                              int (*proc2local_x_gs)[2],
                              int *rays_per_process,
                              fft_redistribution_t *redistribution,
                              cp_mpi_comm_t comm,
                              const cp_mpi_comm_t sub_comm[2], void *stream, bool reuse_input);

void fft_3d_gpu_bw_c2r_ray_device(
    const double complex *restrict grid_gs, int (*index_to_ray_pos)[2],
    int number_of_positive_points, int number_of_positive_conj,
    int (*index_to_ray_z0)[2], int number_of_ray_z0_points,
    double *restrict grid_rs, const int npts_global[3],
    const int npts_global_gspace[3], int (*proc2local_rs)[3][2],
    int (*proc2local_ms)[3][2], int (*proc2local_x_gs)[2],
    int *rays_per_process, fft_redistribution_t *redistribution,
    cp_mpi_comm_t comm, const cp_mpi_comm_t sub_comm[2], void *stream);
#endif

// EOF
