/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_GRID_LAYOUT_H
#define FFT_GRID_LAYOUT_H

#include "../mpiwrap/cp_mpi.h"
#include "fft_lib.h"
#include "fft_redistribution.h"

#include <complex.h>
#include <stdbool.h>
#include <stdint.h>

/*******************************************************************************
 * \brief Container to store infos on the cell.
 * \author Frederick Stein
 ******************************************************************************/
typedef struct {
  // Inverse incremental cell matrix in the convention used for |g|^2
  double dhmat[3][3];
  double dhmat_inv[3][3];
  double volume;
  double dvolume;
  double dr[3];
  // Cell metrics in the Fortran convention (cell_hmat / cell_h_inv).
  // dh[j][i] holds dh(j,i) and dh_inv[i][j] holds dh_inv(i,j).
  double dh[3][3];
  double dh_inv[3][3];
  bool orthorhombic;
} fft_cell_info;

/*******************************************************************************
 * \brief Container to represent fft grids.
 * \author Frederick Stein
 ******************************************************************************/
typedef struct {
  // ID for comparison and referencing grids
  int grid_id;
  // ID of the reference grid
  int ref_grid_id;
  // Reference counter
  int ref_counter;
  // Global number of points
  int npts_global[3];
  // Info on the cell
  fft_cell_info cell_info;
  // Whether to use the MPI-backend
  bool use_mpi_backend;
  // Whether to use only one half of g-space
  // If used, then complex-valued real-space grids are not possible anymore
  bool use_halfspace;
  // Whether the grid is used for FFTs.  Direct g-space-sum-only grids
  // (fft_usage=.FALSE., e.g. classic Ewald) use the legacy half z=0 plane.
  bool fft_usage;
  // Whether the stored half-space set contains only half of the z=0 plane
  // (legacy convention).  When false the complete z=0 plane is stored.
  bool z0_halfplane;
  // Whether the PW grid uses a spherical cutoff
  bool spherical;
  int npts_global_gspace[3];
  double cutoff;
  // Number of local points in g-space (relevant with ray-distribution)
  int npts_gs_local;
  bool ray_distribution;
  int (*ray_to_xy)[2];
  int *xy_to_ray;
  int *xy_to_process;
  // Owner map indexed in the Fortran yzq convention: (z-1)*ny + (y-1).
  int *yz_to_process;
  // Final data-ray mapping in Fortran pw_grid yzp convention:
  // yzp[2 * (p * yzp_max + r) + d]
  int *yzp;
  int yzp_max;
  int *rays_per_process;
  int my_number_of_rays;
  // maps of index in g-space to g-space vectors
  int (*index_to_g)[3];
  double *index_to_gsquared;
  // maps of index in sorted layout to cartesian or ray-layout (C2C-FFT)
  int *index_to_cart;
  int *index_to_ray;
  // maps of index in sorted layout to cartesian or ray-layout (C2C-FFT)
  int number_of_positive_gs_points;
  int number_of_negative_gs_points;
  int (*index_to_cart_pos)[2];
  int (*index_to_cart_neg)[2];
  int (*index_to_ray_pos)[2];
  int (*index_to_ray_neg)[2];
  // Additional z=0 conjugate mirrors: {g-list index, local buffer index}.
  // The stored half-space contains only half of the z=0 plane, matching the
  // legacy Fortran backend.  The r2c inverse FFT, however, needs the complete
  // z=0 plane, so the missing half is reconstructed as the conjugate of the
  // stored half-space points.
  int number_of_z0_gs_points;
  int number_of_ray_z0_points;
  // Number of leading entries in index_to_*_pos that carry a negative
  // g_hat(3) and therefore have to be conjugated when moving between the
  // stored (legacy, n<=0) half and the r2c (+kz) buffer.
  int number_of_cart_pos_conj;
  int number_of_ray_pos_conj;
  int (*index_to_cart_z0)[2];
  int (*index_to_ray_z0)[2];
  // maps of index to reference grid
  int *local_index_to_ref_grid;
  // New communicator
  cp_mpi_comm_t comm;
  cp_mpi_comm_t sub_comm[2];
  int proc_grid[2];
  int proc_coords[2];
  int proc_grid_internal[4];
  int proc_coords_internal[4];
  // distributions for each FFT step (real space/mixed-space 1 (rs), mixed space
  // 1/mixed space 2 (ms), mixed-space 2/g-space (gs)) first index is for the
  // process, the second for the coordinate, the third for start (0) / end(1)
  // proc2local_rs is also used for the distribution of the data in realspace
  // (that's why it is called "rs") proc2local_gs is also used for the
  // distribution of the data in reciprocal (g)-space (that's why it is called
  // "gs") in blocked mode (usually the finest grid)
  int (*proc2local_rs)[3][2]; // Order: (x, y, z)
  int (*proc2local_ms)[3][2]; // Order: (z, x, y)
  int (*proc2local_gs)[3][2]; // Order: (y, z, x)
  // Ranges of the distributed indices in each representation
  int (*proc2local_y_rs)[2];
  int (*proc2local_z_rs)[2];
  int (*proc2local_x_gs)[2];
  int (*proc2local_y_gs)[2];
  // redistribution object
  fft_redistribution_t *redistribution;
  // Buffers for FFTs
  int buffer_size;
  // C-owned g-space arrays (flat, three contiguous entries per g vector)
  double *g_flat;     // Cartesian g vectors (gx, gy, gz)
  int *g_hat_flat;    // shifted Miller indices (l, m, n)
  bool g_arrays_materialized;
  // True only if FFT plans and execution maps were set up for this layout.
  bool fft_ready;
  int g_arrays_ng;
  // Raw Fortran inverse cell matrix (column-major bytes) used to derive g.
  double h_inv_fortran[9];
  bool h_inv_fortran_set;
  // C-owned g_hatmap (mapped FFT indices), filled on demand.
  int *ghatmap;
  int ghatmap_ng;
  int ghatmap_nmaps;
} fft_grid_layout;

/*******************************************************************************
 * \brief Frees a FFT grid.
 * \author Frederick Stein
 ******************************************************************************/
void grid_free_fft_grid_layout(fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Create a FFT grid.
 * \note If a grid layout was created using use_halfspace, only real-valued
 *grids in real-space can be created from this layout \author Frederick Stein
 ******************************************************************************/
void grid_prepare_ray_mapping(fft_grid_layout *g, const fft_grid_layout *ref);

int grid_generate_g_space(fft_grid_layout *g);
int grid_generate_local_g_space(fft_grid_layout *g);
int grid_get_yzp_max(const fft_grid_layout *g);
void grid_get_yzp(const fft_grid_layout *g, int *yzp);
int grid_get_npts_gs_local(const fft_grid_layout *g);
void grid_get_index_to_g(const fft_grid_layout *g, int *index_to_g);
void grid_get_index_to_fft(const fft_grid_layout *g, const int *g_hat,
                           int *index_to_fft);
void grid_get_gsquared(const fft_grid_layout *g, double *gsquared);
void grid_get_g_hat(const fft_grid_layout *g, int *g_hat);
void grid_compute_g_vectors(const int *g_hat, const int ng,
                            const double *h_inv, double *g_out,
                            double *gsquared_out);
void grid_get_local_ghatmap(const int *g_hat, const int ng, const int nmaps,
                            const int npts[3], int *ghatmap);
void grid_get_g0_info(const fft_grid_layout *g, int *have_g0,
                      int *first_gne0);
void grid_get_ghatmap(const fft_grid_layout *g, const int *g_hat,
                      const int npts[3], const int nmaps, int *ghatmap);
void grid_get_local_index_to_ref_grid(fft_grid_layout *g,
                                      const fft_grid_layout *ref,
                                      const int *g_hat, const int *ref_g_hat,
                                      int *local_index_to_ref_grid);

void grid_set_yz_mapping(fft_grid_layout *g, const int *yz_to_process);
void grid_set_spherical(fft_grid_layout *g, const bool spherical);

int grid_enable_ray_distribution(fft_grid_layout *g, const int *xy_to_process,
                                 const int nlocal, const int (*index_to_g)[3],
                                 const double *gsquared);

void fft_choose_proc_grid(const int number_of_processes,
                          const int npts_global[3], const int *pgrid_guess,
                          int proc_grid[2]);

/*******************************************************************************
 * \brief Create a bookkeeping-only layout for a single-process local grid.
 *        No FFT plans or g-space are created.
 ******************************************************************************/
void grid_create_local_layout(fft_grid_layout **fft_grid,
                              const cp_mpi_comm_t comm,
                              const int npts_global[3]);

/*******************************************************************************
 * \brief Create a bookkeeping-only copy of a reference layout with each
 *        dimension extended by one point; the extra point is attached to the
 *        process owning the previous upper boundary.  No FFT/g-space is built.
 ******************************************************************************/
void grid_create_extended_copy(fft_grid_layout **fft_grid,
                               const fft_grid_layout *fft_grid_ref);

void grid_create_fft_grid_layout(
    fft_grid_layout **fft_grid, const cp_mpi_comm_t comm,
    const int npts_global[3], const double dh_inv[3][3],
    const bool use_halfspace, const double cutoff, const int *pgrid_guess,
    const int *external_local_bounds, const bool use_ray_distribution);
void grid_create_fft_grid_layout_ex(
    fft_grid_layout **fft_grid, const cp_mpi_comm_t comm,
    const int npts_global[3], const double dh_inv[3][3],
    const bool use_halfspace, const double cutoff, const int *pgrid_guess,
    const int *external_local_bounds, const bool use_ray_distribution,
    const bool fft_usage);

/*******************************************************************************
 * \brief Print some information on a grid.
 * \author Frederick Stein
 ******************************************************************************/
void grid_print_grid_layout_info(const fft_grid_layout *layout,
                                 bool print_distribution);

/*******************************************************************************
 * \brief Create a FFT grid using a reference grid to interact with this grid.
 * \note The reference grid has had to be created using
 *grid_create_fft_grid_layout \author Frederick Stein
 ******************************************************************************/
void grid_create_fft_grid_layout_from_reference(
    fft_grid_layout **fft_grid, const int npts_global[3], const double cutoff,
    const int *external_local_bounds, const fft_grid_layout *fft_grid_ref,
    const bool use_ray_distribution);

/*******************************************************************************
 * \brief Retains a grid layout.
 * \author Frederick Stein
 ******************************************************************************/
void grid_retain_fft_grid_layout(fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Check whether a shifted index is on the grid.
 * \author Frederick Stein
 ******************************************************************************/
inline bool is_on_grid(const int shifted_index, const int npts) {
  return (shifted_index >= -npts / 2 && shifted_index <= npts / 2);
}

/*******************************************************************************
 * \brief Performs a forward 3D-FFT and sorts the data in g-space.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex-valued data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_with_layout(const double complex *restrict grid_rs,
                           double complex *restrict grid_gs,
                           const fft_grid_layout *grid_layout);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT and sorts the data in g-space.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex-valued data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_with_layout(const double *restrict grid_rs,
                               double complex *restrict grid_gs,
                               const fft_grid_layout *grid_layout);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param fft_grid FFT grid object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs complex-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_with_layout(const double complex *restrict grid_gs,
                           double complex *restrict grid_rs,
                           const fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param fft_grid FFT grid object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs real-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_with_layout(const double complex *restrict grid_gs,
                               double *restrict grid_rs,
                               const fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT and sorts the data in g-space.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex-valued data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_with_layout_to_cart(const double complex *restrict grid_rs,
                                   double complex *restrict grid_gs,
                                   const fft_grid_layout *grid_layout);

/*******************************************************************************
 * \brief Performs a forward 3D-FFT and sorts the data in g-space.
 * \param grid_rs real-valued data in real space.
 * \param grid_gs complex-valued data in reciprocal space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_fw_r2c_with_layout_to_cart(const double *restrict grid_rs,
                                       double complex *restrict grid_gs,
                                       const fft_grid_layout *grid_layout);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param fft_grid FFT grid object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs complex-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_with_layout_from_cart(const double complex *restrict grid_gs,
                                     double complex *restrict grid_rs,
                                     const fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Performs a backward 3D-FFT from data sorted in g-space.
 * \param fft_grid FFT grid object.
 * \param grid_gs complex-valued data in reciprocal space.
 * \param grid_rs real-valued data in real space.
 * \author Frederick Stein
 ******************************************************************************/
void fft_3d_bw_c2r_with_layout_from_cart(const double complex *restrict grid_gs,
                                         double *restrict grid_rs,
                                         const fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Set the h-matrix of a grid layout.
 * \author Frederick Stein
 ******************************************************************************/
void fft_grid_set_hmat(fft_grid_layout *fft_grid, const double hmat[3][3]);
/*******************************************************************************
 * \brief Update the cell metrics of a grid layout from the inverse incremental
 *        cell matrix in Fortran (column-major) convention.
 ******************************************************************************/
void grid_update_cell_info(fft_grid_layout *fft_grid, const double dh_inv[3][3]);

/*******************************************************************************
 * \brief Set the Fortran-convention cell metrics directly from the cell matrix
 *        and its inverse, reproducing the legacy cell2grid arithmetic.
 ******************************************************************************/
void grid_set_cell_info_from_hmat(fft_grid_layout *fft_grid,
                                  const double hmat[3][3],
                                  const double h_inv[3][3], double cell_deth);

/*******************************************************************************
 * \brief Read back cell metrics in the Fortran (column-major) convention.
 ******************************************************************************/
void grid_get_cell_info(const fft_grid_layout *fft_grid, double *volume,
                        double *dvolume, double *dr, double *dh,
                        double *dh_inv, bool *orthorhombic);

/*******************************************************************************
 * \brief Read the global bookkeeping of a grid layout in one go.  npts and
 *        npts_gspace are returned in Fortran (x, y, z) order.
 ******************************************************************************/
void grid_get_info(const fft_grid_layout *fft_grid, int npts[3],
                   int npts_gspace[3], bool *use_halfspace, bool *spherical,
                   double *cutoff, int proc_grid[2], bool *ray_distribution,
                   int *npts_gs_local, bool *have_g0, int *first_gne0);

/*******************************************************************************
 * \brief Allocate and fill the C-owned g-space arrays (g, g_hat).  The |g|^2
 *        array is the already C-owned index_to_gsquared.
 ******************************************************************************/
void grid_materialize_g_arrays(fft_grid_layout *fft_grid);

/*******************************************************************************
 * \brief Update the cell and recompute the C-owned g-space arrays in place.
 ******************************************************************************/
void grid_change_cell(fft_grid_layout *fft_grid, const double dh_inv[3][3]);

/*******************************************************************************
 * \brief Return pointers to the C-owned g-space arrays.
 ******************************************************************************/
void grid_get_g_arrays(fft_grid_layout *fft_grid, double **g, double **gsq,
                       int **g_hat, int *ng);

void grid_materialize_ghatmap(fft_grid_layout *fft_grid, const int npts[3]);
void grid_get_ghatmap_arrays(fft_grid_layout *fft_grid, int **ghatmap, int *ng,
                             int *nmaps);
int grid_get_num_pe(const fft_grid_layout *fft_grid);
bool grid_has_z0_halfplane(const fft_grid_layout *fft_grid);


/*******************************************************************************
 * \brief FFT-friendly grid dimension selection (see pw_grid_info.F history).
 *        hmat/h_inv are Fortran (3,3) arrays in column-major order.
 * \author Frederick Stein
 ******************************************************************************/
void grid_dim_n_for_fft(const int n[3], const bool odd, int out[3]);
void grid_dim_n_from_cutoff(const double *hmat, const double cutoff,
                            int n[3]);
void grid_dim_bounds_from_n(const int npts[3], int *bounds);
double grid_dim_find_cutoff(const int npts[3], const double *h_inv);
void grid_dim_init_setup(const double *hmat, const double cutoff,
                         const bool spherical, const bool odd,
                         const bool fft_usage, const int ncommensurate,
                         const int icommensurate, const int *ref_npts,
                         const int *n_orig, int n[3]);
bool grid_use_ray_distribution(const int num_pe, const int pgrid0,
                               const int pgrid1, const bool spherical,
                               const bool halfspace, const int blocked_policy);
bool grid_is_blocked(const int blocked_policy, const int cart0,
                     const int cart1, const int num_pe);
void grid_distribute_g_space(fft_grid_layout *g, const bool is_local_mode,
                             int *n_gs_local, int64_t *n_gs_global,
                             int64_t *n_local);
void grid_get_pos_of_x(const fft_grid_layout *g, const int num_x,
                       int *pos_of_x);

#endif

// EOF
