/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_grid_test.h"

#include "../mpiwrap/cp_mpi.h"
#include "../offload/offload_library.h"
#include "../offload/offload_runtime.h"
#include "fft_driver_gpu.h"
#include "fft_grid_layout.h"
#include "fft_lib.h"
#include "fft_redistribution.h"
#include "fft_utils.h"

#include "../base/cp_assert.h"

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*******************************************************************************
 * \brief Invert a 3x3 matrix (row-major), inv = inverse(a).
 ******************************************************************************/
static void invert3x3(const double a[3][3], double inv[3][3]) {
  const double d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                   a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                   a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  inv[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d;
  inv[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d;
  inv[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d;
  inv[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d;
  inv[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d;
  inv[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d;
  inv[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d;
  inv[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d;
  inv[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d;
}

/*******************************************************************************
 * \brief Legacy reciprocal-space |g|^2 (pw_vec_length) for a Fortran
 *        cell_h_inv `ch` and shifted indices (l,m,n).  Returns sum of the
 *        squared Cartesian components (without the 2*pi factor).
 ******************************************************************************/
static double legacy_gsq(const double ch[3][3], const int l, const int m,
                         const int n) {
  const double lx = l * ch[0][0] + m * ch[1][0] + n * ch[2][0];
  const double ly = l * ch[0][1] + m * ch[1][1] + n * ch[2][1];
  const double lz = l * ch[0][2] + m * ch[1][2] + n * ch[2][2];
  return lx * lx + ly * ly + lz * lz;
}

/*******************************************************************************
 * \brief Relative difference |a - b| / max(|b|, 1e-30).
 ******************************************************************************/
static inline double cell_rel(const double a, const double b) {
  return fabs(a - b) / fmax(fabs(b), 1e-30);
}

/*******************************************************************************
 * \brief Verify that the cell metrics owned by the FFT layout reproduce the
 *        legacy Fortran cell2grid results for non-orthogonal cells and
 *        non-symmetric grid sizes.
 ******************************************************************************/
static int cell_info_check(const double hmat[3][3], const int npts_f[3],
                           const bool ortho_expected) {
  double ch[3][3], ch_read[3][3];
  invert3x3(hmat, ch);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      ch_read[i][j] = ch[j][i];
  // dhmat exactly as fft_api_F constructs it (C reads Fortran column-major).
  const double dhmat[3][3] = {{ch_read[2][2], ch_read[2][1], ch_read[2][0]},
                              {ch_read[1][2], ch_read[1][1], ch_read[1][0]},
                              {ch_read[0][2], ch_read[0][1], ch_read[0][0]}};
  const int npts_global[3] = {npts_f[2], npts_f[1], npts_f[0]};
  fft_grid_layout *g = NULL;
  grid_create_fft_grid_layout(&g, cp_mpi_get_comm_world(), npts_global, dhmat,
                              false, -1.0, NULL, NULL, false);
  grid_update_cell_info(g, ch_read);

  double volume, dvolume, dr[3], dh[9], dh_inv[9];
  bool ortho = false;
  grid_get_cell_info(g, &volume, &dvolume, dr, dh, dh_inv, &ortho);

  const double det =
      hmat[0][0] * (hmat[1][1] * hmat[2][2] - hmat[1][2] * hmat[2][1]) -
      hmat[0][1] * (hmat[1][0] * hmat[2][2] - hmat[1][2] * hmat[2][0]) +
      hmat[0][2] * (hmat[1][0] * hmat[2][1] - hmat[1][1] * hmat[2][0]);
  const double vol_ref = fabs(det);
  const double dvol_ref = vol_ref / ((double)npts_f[0] * npts_f[1] * npts_f[2]);

  int errors = 0;
  double max_rel = 0.0;
  max_rel = fmax(max_rel, cell_rel(volume, vol_ref));
  max_rel = fmax(max_rel, cell_rel(dvolume, dvol_ref));
  for (int i = 0; i < 3; i++) {
    double sq = 0.0;
    for (int j = 0; j < 3; j++)
      sq += hmat[j][i] * hmat[j][i];
    max_rel = fmax(max_rel, cell_rel(dr[i], sqrt(sq) / (double)npts_f[i]));
  }
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      max_rel = fmax(max_rel,
                     cell_rel(dh[j + i * 3], hmat[j][i] / (double)npts_f[i]));
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      max_rel = fmax(max_rel,
                     cell_rel(dh_inv[i + j * 3], ch[i][j] * (double)npts_f[i]));
  if (max_rel > 1e-12 || ortho != ortho_expected) {
    printf("CELLINFO INCONSISTENT: max rel %.2e, ortho=%d expected=%d\n",
           max_rel, (int)ortho, (int)ortho_expected);
    errors++;
  } else {
    printf("CELLINFO consistent (max rel %.2e, ortho=%d)\n", max_rel,
           (int)ortho);
  }
  grid_free_fft_grid_layout(g);
  return errors;
}

static int info_check(const double dhmat[3][3], const int npts_global[3],
                      const bool use_halfspace, const double cutoff) {
  fft_grid_layout *g = NULL;
  grid_create_fft_grid_layout(&g, cp_mpi_get_comm_world(), npts_global, dhmat,
                              use_halfspace, cutoff, NULL, NULL, false);
  grid_set_spherical(g, cutoff > 0.0);
  grid_generate_local_g_space(g);

  int npts[3], npts_gspace[3], proc_grid[2], ng_local, first_gne0;
  bool half = false, sph = false, ray = false, have_g0 = false;
  double cut = 0.0;
  grid_get_info(g, npts, npts_gspace, &half, &sph, &cut, proc_grid, &ray,
                &ng_local, &have_g0, &first_gne0);

  int hg = 0, fg = 1;
  grid_get_g0_info(g, &hg, &fg);

  int errors = 0;
  bool ok = true;
  for (int dir = 0; dir < 3; dir++) {
    ok = ok && npts[dir] == g->npts_global[2 - dir];
    ok = ok && npts_gspace[dir] == GRID_NPTS_GSPACE(g)[2 - dir];
  }
  ok = ok && half == g->use_halfspace && sph == g->spherical &&
       cut == g->cutoff && ray == g->ray_distribution &&
       proc_grid[0] == g->proc_grid[0] && proc_grid[1] == g->proc_grid[1] &&
       ng_local == g->npts_gs_local && have_g0 == (hg != 0) && first_gne0 == fg;
  if (!ok) {
    printf("INFO INCONSISTENT (halfspace=%d)\n", (int)use_halfspace);
    errors++;
  } else {
    printf("INFO consistent (halfspace=%d, npts=%d,%d,%d, ng_local=%d)\n",
           (int)use_halfspace, npts[0], npts[1], npts[2], ng_local);
  }
  grid_free_fft_grid_layout(g);
  return errors;
}

int fft_test_info_consistency(void) {
  if (cp_mpi_comm_size(cp_mpi_get_comm_world()) != 1)
    return 0;
  double ch[3][3];
  const double hmat[3][3] = {
      {20.0, 20.0, 20.0}, {0.0, 15.0, 15.0}, {0.0, 0.0, 10.0}};
  invert3x3(hmat, ch);
  const double dhmat[3][3] = {{ch[2][2], ch[2][1], ch[2][0]},
                              {ch[1][2], ch[1][1], ch[1][0]},
                              {ch[0][2], ch[0][1], ch[0][0]}};
  const int npts_global[3] = {16, 20, 24};
  int errors = 0;
  errors += info_check(dhmat, npts_global, false, -1.0);
  errors += info_check(dhmat, npts_global, true, -1.0);
  errors += info_check(dhmat, npts_global, false, 2.5);
  return errors;
}

int fft_test_cell_info_consistency(void) {
  if (cp_mpi_comm_size(cp_mpi_get_comm_world()) != 1)
    return 0;
  int errors = 0;
  // Non-orthogonal cell, non-symmetric grid (Fortran npts order x,y,z).
  const double hmat_ncl[3][3] = {
      {20.0, 20.0, 20.0}, {0.0, 15.0, 15.0}, {0.0, 0.0, 10.0}};
  const int npts_a[3] = {24, 20, 16};
  errors += cell_info_check(hmat_ncl, npts_a, false);
  // Orthorhombic cell.
  const double hmat_orth[3][3] = {
      {12.0, 0.0, 0.0}, {0.0, 9.0, 0.0}, {0.0, 0.0, 6.0}};
  const int npts_b[3] = {20, 18, 14};
  errors += cell_info_check(hmat_orth, npts_b, true);
  return errors;
}

/*******************************************************************************
 * \brief Diagnostic test: on a strongly non-orthorhombic cell, compare the
 *        backend's stored |g|^2 (index_to_gsquared) against the legacy
 *        pw_vec_length formula evaluated from the g_hat the backend reports.
 *        Also reports the match if the half-space z-sign is negated.
 ******************************************************************************/
int fft_test_gspace_consistency(void) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  if (cp_mpi_comm_size(comm) != 1)
    return 0; // local generation only
  int errors = 0;
  const int npts_global[3] = {24, 24, 24};
  // lattice vectors as columns: a=(20,0,0), b=(20,15,0), c=(20,15,10)
  const double hmat[3][3] = {
      {20.0, 20.0, 20.0}, {0.0, 15.0, 15.0}, {0.0, 0.0, 10.0}};
  double ch[3][3];
  invert3x3(hmat, ch);
  // dhmat as constructed by fft_api_F from the Fortran cell_h_inv.
  const double dhmat[3][3] = {{ch[2][2], ch[1][2], ch[0][2]},
                              {ch[2][1], ch[1][1], ch[0][1]},
                              {ch[2][0], ch[1][0], ch[0][0]}};
  fft_grid_layout *g = NULL;
  grid_create_fft_grid_layout(&g, comm, npts_global, dhmat, true, -1.0, NULL,
                              NULL, false);
  grid_set_spherical(g, false);
  grid_generate_local_g_space(g);
  const int ng = grid_get_npts_gs_local(g);
  int *ghat = malloc((size_t)imax(ng, 1) * 3 * sizeof(int));
  cp_assert(ghat != NULL);
  grid_get_g_hat(g, ghat);
  const double twopi2 = 4.0 * acos(-1.0) * acos(-1.0);
  double max_e1 = 0.0, max_e2 = 0.0;
  int bad1 = 0, bad2 = 0, printed = 0;
  for (int i = 0; i < ng; i++) {
    const int l = ghat[3 * i + 0];
    const int m = ghat[3 * i + 1];
    const int n = ghat[3 * i + 2];
    const double actual = g->index_to_gsquared[i];
    const double e1 = legacy_gsq(ch, l, m, n) * twopi2;  // reported g_hat
    const double e2 = legacy_gsq(ch, l, m, -n) * twopi2; // negated z
    const double r1 = fabs(actual - e1) / fmax(fabs(e1), 1e-30);
    const double r2 = fabs(actual - e2) / fmax(fabs(e2), 1e-30);
    if (r1 > 1e-12) {
      bad1++;
      if (printed < 8) {
        printf(
            "GSPACE g_hat=(%4d,%4d,%4d) backend=%.12g legacy=%.12g rel=%.2e\n",
            l, m, n, actual, e1, r1);
        printed++;
      }
    }
    if (r2 > 1e-12)
      bad2++;
    max_e1 = fmax(max_e1, r1);
    max_e2 = fmax(max_e2, r2);
  }
  if (max_e1 > 1e-12 && max_e2 > 1e-12) {
    printf("GSPACE INCONSISTENT: backend gsq matches NEITHER legacy(l,m,n) "
           "(max rel %.2e, %d/%d) NOR legacy(l,m,-n) (max rel %.2e, %d)\n",
           max_e1, bad1, ng, max_e2, bad2);
    errors++;
  } else {
    const bool zn = max_e1 <= max_e2;
    printf("GSPACE consistent with legacy(l,m,%s) (max rel %.2e)\n",
           zn ? "n" : "-n", zn ? max_e1 : max_e2);
    if ((zn ? max_e1 : max_e2) > 1e-12)
      errors++;
  }
  free(ghat);
  grid_free_fft_grid_layout(g);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_cartesian(const int npts_global[3],
                                 const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout(&fft_grid_layout, comm, npts_global, dh_inv,
                              false, -1.0, NULL, NULL, false);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  int (*my_bounds_gs)[2] = fft_grid_layout->proc2local_gs[my_process];
  int my_sizes_gs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_gs[dir] = my_bounds_gs[dir][1];
  const int my_number_of_elements_gs = product3(my_sizes_gs);

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double complex *rs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_rs), &rs_data);
  double complex *gs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_gs), &gs_data);

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(rs_data, 0, my_number_of_elements_rs * sizeof(double complex));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          rs_data[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                   my_bounds_rs[1][0]) *
                      my_sizes_rs[2] +
                  nz - my_bounds_rs[2][0]] = 1.0;

        fft_3d_fw_with_layout(rs_data, gs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(gs_data, fft_grid_layout, nx, ny, nz, npts_global, scale)           \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int *index_g = fft_grid_layout->gspace.index_to_g[index];
          const double complex my_value = gs_data[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_g[0]) * nx / npts_global[0] +
                            ((double)index_g[1]) * ny / npts_global[1] +
                            ((double)index_g[2]) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n",
                   index_g[0], index_g[1], index_g[2], nx, ny, nz, index,
                   creal(my_value), cimag(my_value), creal(ref_value),
                   cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw 3D FFT (non-cartesian) does not work correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  // Check forward 3D FFTs
  max_error = 0.0;
  number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(gs_data, 0, my_number_of_elements_gs * sizeof(double complex));

#pragma omp parallel for default(none)                                         \
    shared(gs_data, fft_grid_layout, nx, ny, nz, npts_global)                  \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int *index_g = fft_grid_layout->gspace.index_to_g[index];
          gs_data[index] = cexp(-2.0 * I * pi *
                                (((double)index_g[0]) * nx / npts_global[0] +
                                 ((double)index_g[1]) * ny / npts_global[1] +
                                 ((double)index_g[2]) * nz / npts_global[2]));
        }

        fft_3d_bw_with_layout(gs_data, rs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(rs_data, my_sizes_rs, my_number_of_elements_rs, nx, ny, nz,         \
               npts_global, my_bounds_rs, stdout) reduction(max : max_error)
        for (int index = 0; index < my_number_of_elements_rs; index++) {
          const double complex my_value = rs_data[index];
          const int index_z = index % my_sizes_rs[2] + my_bounds_rs[2][0];
          const int index_y =
              index / my_sizes_rs[2] % my_sizes_rs[1] + my_bounds_rs[1][0];
          const int index_x =
              index / my_sizes_rs[2] / my_sizes_rs[1] + my_bounds_rs[0][0];
          const double complex ref_value =
              index_x == nx && index_y == ny && index_z == nz
                  ? ((double)product3(npts_global))
                  : 0.0;
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12) {
            printf("ERROR %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n", index_x,
                   index_y, index_z, nx, ny, nz, index, creal(my_value),
                   cimag(my_value), creal(ref_value), cimag(ref_value));
            fflush(stdout);
          }
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw 3D FFT (non-cartesian) does not work correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  fft_free_complex(rs_data);
  fft_free_complex(gs_data);
  grid_free_fft_grid_layout(fft_grid_layout);

  if (errors == 0 && my_process == 0)
    printf(
        "The 3D FFT with non-cartesian layout does work correctly (sizes %i %i "
        "%i)!\n",
        npts_global[0], npts_global[1], npts_global[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_cartesian_cart(const int npts_global[3],
                                      const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout(&fft_grid_layout, comm, npts_global, dh_inv,
                              false, -1.0, NULL, NULL, false);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  int (*my_bounds_gs)[2] = fft_grid_layout->proc2local_gs[my_process];
  int my_sizes_gs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_gs[dir] = my_bounds_gs[dir][1];
  const int my_number_of_elements_gs = product3(my_sizes_gs);

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double complex *rs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_rs), &rs_data);
  double complex *gs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_gs), &gs_data);

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(rs_data, 0, my_number_of_elements_rs * sizeof(double complex));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          rs_data[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                   my_bounds_rs[1][0]) *
                      my_sizes_rs[2] +
                  (nz - my_bounds_rs[2][0])] = CMPLX(1.0, 0.0);

        fft_3d_fw_with_layout_to_cart(rs_data, gs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(gs_data, my_bounds_gs, nx, ny, nz, npts_global, scale)              \
    reduction(max : max_error)
        for (int mx = 0; mx < my_bounds_gs[0][1]; mx++) {
          for (int my = 0; my < my_bounds_gs[1][1]; my++) {
            for (int mz = 0; mz < my_bounds_gs[2][1]; mz++) {
              const int index =
                  (mx * my_bounds_gs[1][1] + my) * my_bounds_gs[2][1] + mz;
              const double complex my_value = gs_data[index];
              const double complex ref_value =
                  scale * cexp(-2.0 * I * pi *
                               (((double)(mx + my_bounds_gs[0][0]) * nx /
                                     npts_global[0] +
                                 ((double)(my + my_bounds_gs[1][0])) * ny /
                                     npts_global[1] +
                                 ((double)(mz + my_bounds_gs[2][0])) * nz /
                                     npts_global[2])));
              double current_error = cabs(my_value - ref_value);
              if (current_error > 1e-12)
                printf("ERROR FW %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n", mx,
                       my, mz, nx, ny, nz, index, creal(my_value),
                       cimag(my_value), creal(ref_value), cimag(ref_value));
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw 3D FFT (cartesian) does not work correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  // Check forward 3D FFTs
  max_error = 0.0;
  number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(gs_data, 0, my_number_of_elements_gs * sizeof(double complex));

#pragma omp parallel for default(none)                                         \
    shared(gs_data, nx, ny, nz, npts_global, my_bounds_gs, scale)
        for (int index_x = 0; index_x < my_bounds_gs[0][1]; index_x++) {
          for (int index_y = 0; index_y < my_bounds_gs[1][1]; index_y++) {
            for (int index_z = 0; index_z < my_bounds_gs[2][1]; index_z++) {
              gs_data[(index_x * my_bounds_gs[1][1] + index_y) *
                          my_bounds_gs[2][1] +
                      index_z] =
                  scale * cexp(-2.0 * I * pi *
                               (((double)(index_x + my_bounds_gs[0][0])) * nx /
                                    npts_global[0] +
                                ((double)(index_y + my_bounds_gs[1][0])) * ny /
                                    npts_global[1] +
                                ((double)(index_z + my_bounds_gs[2][0])) * nz /
                                    npts_global[2]));
            }
          }
        }

        fft_3d_bw_with_layout_from_cart(gs_data, rs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(rs_data, my_sizes_rs, my_number_of_elements_rs, nx, ny, nz,         \
               my_bounds_rs) reduction(max : max_error)
        for (int index = 0; index < my_number_of_elements_rs; index++) {
          const double complex my_value = rs_data[index];
          const int index_x =
              index / my_sizes_rs[2] / my_sizes_rs[1] + my_bounds_rs[0][0];
          const int index_y =
              index / my_sizes_rs[2] % my_sizes_rs[1] + my_bounds_rs[1][0];
          const int index_z = index % my_sizes_rs[2] + my_bounds_rs[2][0];
          const double complex ref_value =
              index_x == nx && index_y == ny && index_z == nz ? 1.0 : 0.0;
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR BW %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n",
                   index_x, index_y, index_z, nx, ny, nz, index,
                   creal(my_value), cimag(my_value), creal(ref_value),
                   cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw 3D FFT (cartesian) does not work correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  fft_free_complex(rs_data);
  fft_free_complex(gs_data);
  grid_free_fft_grid_layout(fft_grid_layout);

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT with cartesian layout does work correctly "
           "(sizes %i %i "
           "%i)!\n",
           npts_global[0], npts_global[1], npts_global[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_r2c_cartesian(const int npts_global[3],
                                     const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout(&fft_grid_layout, comm, npts_global, dh_inv,
                              false, -1.0, NULL, NULL, false);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  int (*my_bounds_gs)[2] = fft_grid_layout->proc2local_gs[my_process];
  int my_sizes_gs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_gs[dir] = my_bounds_gs[dir][1];
  const int my_number_of_elements_gs =
      imax(product3(my_sizes_gs), fft_grid_layout->npts_gs_local);

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double *rs_data = NULL;
  fft_allocate_double(imax(1, my_number_of_elements_rs), &rs_data);
  double complex *gs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_gs), &gs_data);

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(rs_data, 0, my_number_of_elements_rs * sizeof(double));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          rs_data[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                   my_bounds_rs[1][0]) *
                      my_sizes_rs[2] +
                  (nz - my_bounds_rs[2][0])] = 1.0;

        fft_3d_fw_r2c_with_layout(rs_data, gs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(gs_data, fft_grid_layout, nx, ny, nz, npts_global, scale)           \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int *index_g = fft_grid_layout->gspace.index_to_g[index];
          const double complex my_value = gs_data[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_g[0]) * nx / npts_global[0] +
                            ((double)index_g[1]) * ny / npts_global[1] +
                            ((double)index_g[2]) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n",
                   index_g[0], index_g[1], index_g[2], nx, ny, nz, index,
                   creal(my_value), cimag(my_value), creal(ref_value),
                   cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw R2C 3D FFT (non-cartesian) to ordered layout does not "
             "work correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  // Check backwards 3D FFTs
  max_error = 0.0;
  number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(gs_data, 0, my_number_of_elements_gs * sizeof(double complex));

        for (int index = 0; index < my_number_of_elements_gs; index++) {
          const int mx = fft_grid_layout->gspace.index_to_g[index][0];
          const int my = fft_grid_layout->gspace.index_to_g[index][1];
          const int mz = fft_grid_layout->gspace.index_to_g[index][2];
          gs_data[index] = cexp(-2.0 * I * pi *
                                (((double)mx) * nx / npts_global[0] +
                                 ((double)my) * ny / npts_global[1] +
                                 ((double)mz) * nz / npts_global[2]));
        }

        fft_3d_bw_c2r_with_layout(gs_data, rs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(rs_data, my_bounds_rs, my_sizes_rs, nx, ny, nz, npts_global)        \
    collapse(3) reduction(max : max_error)
        for (int mx = 0; mx < npts_global[0]; mx++) {
          for (int my = 0; my < my_sizes_rs[1]; my++) {
            for (int mz = 0; mz < my_sizes_rs[2]; mz++) {
              const double my_value =
                  rs_data[(mx * my_sizes_rs[1] + my) * my_sizes_rs[2] + mz];
              const double ref_value = (mx + my_bounds_rs[0][0] == nx &&
                                        my + my_bounds_rs[1][0] == ny &&
                                        mz + my_bounds_rs[2][0] == nz)
                                           ? (double)product3(npts_global)
                                           : 0.0;
              double current_error = fabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("ERROR %i %i %i/%i %i %i: (%f) (%f)\n",
                       mx + my_bounds_rs[0][0], my + my_bounds_rs[1][0],
                       mz + my_bounds_rs[2][0], nx, ny, nz, my_value,
                       ref_value);
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf(
          "The bw R2C 3D FFT (non-cartesian) from ordered layout does not work "
          "correctly "
          "(%i %i %i): %f!\n",
          npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  fft_free_double(rs_data);
  fft_free_complex(gs_data);
  grid_free_fft_grid_layout(fft_grid_layout);

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C FFT with non-cartesian layout does work correctly "
           "(sizes %i %i "
           "%i)!\n",
           npts_global[0], npts_global[1], npts_global[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_r2c_cartesian_halfspace(const int npts_global[3],
                                        const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout(&fft_grid_layout, comm, npts_global, dh_inv, true,
                              -1.0, NULL, NULL, false);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  int (*my_bounds_gs)[2] = fft_grid_layout->proc2local_gs[my_process];
  int my_sizes_gs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_gs[dir] = my_bounds_gs[dir][1];
  const int my_number_of_elements_gs =
      imax(product3(my_sizes_gs), fft_grid_layout->npts_gs_local);

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double *rs_data = NULL;
  fft_allocate_double(imax(1, my_number_of_elements_rs), &rs_data);
  double complex *gs_data = NULL;
  fft_allocate_complex(imax(1, my_number_of_elements_gs), &gs_data);

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = -1;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        number_of_tests++;
        if (test_every > 0 && number_of_tests % test_every != 0) {
          continue;
        }
        memset(rs_data, 0, my_number_of_elements_rs * sizeof(double));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          rs_data[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                   my_bounds_rs[1][0]) *
                      my_sizes_rs[2] +
                  (nz - my_bounds_rs[2][0])] = 1.0;

        fft_3d_fw_r2c_with_layout(rs_data, gs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(gs_data, fft_grid_layout, nx, ny, nz, npts_global, scale,           \
               my_process) reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int *index_g = fft_grid_layout->gspace.index_to_g[index];
          const double complex my_value = gs_data[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_g[0]) * nx / npts_global[0] +
                            ((double)index_g[1]) * ny / npts_global[1] +
                            ((double)index_g[2]) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR (%i) %i %i %i/%i %i %i (%i): (%f %f) (%f %f)\n",
                   my_process, index_g[0], index_g[1], index_g[2], nx, ny, nz,
                   index, creal(my_value), cimag(my_value), creal(ref_value),
                   cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw R2C 3D FFT (non-cartesian, halfspace) to ordered layout "
             "does not work "
             "correctly (%i "
             "%i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  // Check backwards 3D FFTs
  max_error = 0.0;
  number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(gs_data, 0, my_number_of_elements_gs * sizeof(double complex));

        for (int index = 0; index < my_number_of_elements_gs; index++) {
          const int mx = fft_grid_layout->gspace.index_to_g[index][0];
          const int my = fft_grid_layout->gspace.index_to_g[index][1];
          const int mz = fft_grid_layout->gspace.index_to_g[index][2];
          gs_data[index] = cexp(-2.0 * I * pi *
                                (((double)mx) * nx / npts_global[0] +
                                 ((double)my) * ny / npts_global[1] +
                                 ((double)mz) * nz / npts_global[2]));
        }

        fft_3d_bw_c2r_with_layout(gs_data, rs_data, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(rs_data, my_bounds_rs, my_sizes_rs, nx, ny, nz, npts_global)        \
    collapse(3) reduction(max : max_error)
        for (int mx = 0; mx < my_sizes_rs[0]; mx++) {
          for (int my = 0; my < my_sizes_rs[1]; my++) {
            for (int mz = 0; mz < my_sizes_rs[2]; mz++) {
              const double my_value =
                  rs_data[(mx * my_sizes_rs[1] + my) * my_sizes_rs[2] + mz];
              const double ref_value = ((mx + my_bounds_rs[0][0] == nx &&
                                         my + my_bounds_rs[1][0] == ny &&
                                         mz + my_bounds_rs[2][0] == nz)
                                            ? (double)product3(npts_global)
                                            : 0.0);
              double current_error = fabs(my_value - ref_value);
              if (current_error > 1e-12) {
                printf("ERROR %i %i %i/%i %i %i: (%f) (%f)\n", mx, my, mz, nx,
                       ny, nz, my_value, ref_value);
              }
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw R2C 3D FFT (non-cartesian, halfspace) from ordered layout "
             "does "
             "not work correctly (%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], max_error);
    errors++;
  }

  fft_free_double(rs_data);
  fft_free_complex(gs_data);
  grid_free_fft_grid_layout(fft_grid_layout);

  if (errors == 0 && my_process == 0)
    printf("The 3D R2C FFT with non-cartesian, halfspace layout does work "
           "correctly "
           "(sizes %i %i %i)!\n",
           npts_global[0], npts_global[1], npts_global[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_ray(const int npts_global[3],
                           const int npts_global_ref[3],
                           const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *ref_grid_layout = NULL;
  grid_create_fft_grid_layout(&ref_grid_layout, comm, npts_global_ref, dh_inv,
                              false, -1.0, NULL, NULL, false);

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout_from_reference(&fft_grid_layout, npts_global,
                                             -1.0, NULL, ref_grid_layout, true);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  const int my_number_of_elements_gs =
      fft_grid_layout->rays_per_process[my_process] * npts_global[2];

  int my_ray_offset = 0;
  for (int process = 0; process < my_process; process++)
    my_ray_offset += fft_grid_layout->rays_per_process[process];

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double complex *buffer_1 =
      calloc(imax(1, my_number_of_elements_rs), sizeof(double complex));
  double complex *buffer_2 =
      calloc(imax(1, my_number_of_elements_gs), sizeof(double complex));

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(buffer_1, 0, my_number_of_elements_rs * sizeof(double complex));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          buffer_1[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                    my_bounds_rs[1][0]) *
                       my_sizes_rs[2] +
                   (nz - my_bounds_rs[2][0])] = 1.0;

        fft_3d_fw_with_layout(buffer_1, buffer_2, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(fft_grid_layout, npts_global, nx, ny, nz, buffer_2, scale)          \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int index_x = fft_grid_layout->gspace.index_to_g[index][0];
          const int index_y = fft_grid_layout->gspace.index_to_g[index][1];
          const int index_z = fft_grid_layout->gspace.index_to_g[index][2];
          const double complex my_value = buffer_2[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_x) * nx / npts_global[0] +
                            ((double)index_y) * ny / npts_global[1] +
                            ((double)index_z) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_x,
                   index_y, index_z, nx, ny, nz, creal(my_value),
                   cimag(my_value), creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw 3D FFT with ray layout does not work correctly (%i %i "
             "%i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }
  fflush(stdout);

  // Check backwards 3D FFTs
  int total_number_of_rays = 0;
  for (int process = 0; process < cp_mpi_comm_size(comm); process++)
    total_number_of_rays += fft_grid_layout->rays_per_process[process];
  max_error = 0.0;
  number_of_tests = 0;
  for (int nz = 0; nz < npts_global[2]; nz++) {
    for (int nxy = 0; nxy < total_number_of_rays; nxy++) {
      if (test_every > 0 && number_of_tests % test_every != 0) {
        number_of_tests++;
        continue;
      }
      number_of_tests++;
      const int nx = fft_grid_layout->dist.ray_to_xy[nxy][0];
      const int ny = fft_grid_layout->dist.ray_to_xy[nxy][1];

      memset(buffer_2, 0,
             fft_grid_layout->npts_gs_local * sizeof(double complex));

      if (nxy >= my_ray_offset &&
          nxy < my_ray_offset + fft_grid_layout->rays_per_process[my_process]) {
        for (int index = 0; index < my_number_of_elements_gs; index++) {
          if (fft_grid_layout->gspace.index_to_g[index][0] == nx &&
              fft_grid_layout->gspace.index_to_g[index][1] == ny &&
              fft_grid_layout->gspace.index_to_g[index][2] == nz) {
            buffer_2[index] = 1.0;
            break;
          }
        }
      }

      fft_3d_bw_with_layout(buffer_2, buffer_1, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(buffer_1, my_sizes_rs, my_bounds_rs, npts_global, nx, ny, nz)       \
    reduction(max : max_error) collapse(3)
      for (int mx = 0; mx < my_sizes_rs[0]; mx++) {
        for (int my = 0; my < my_sizes_rs[1]; my++) {
          for (int mz = 0; mz < my_sizes_rs[2]; mz++) {
            const double complex my_value =
                buffer_1[(mx * my_sizes_rs[1] + my) * my_sizes_rs[2] + mz];
            const double complex ref_value =
                cexp(2.0 * I * pi *
                     (((double)mx + my_bounds_rs[0][0]) * nx / npts_global[0] +
                      ((double)my + my_bounds_rs[1][0]) * ny / npts_global[1] +
                      ((double)mz + my_bounds_rs[2][0]) * nz / npts_global[2]));
            double current_error = cabs(my_value - ref_value);
            if (current_error > 1e-12)
              printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", mx, my, mz,
                     nx, ny, nz, creal(my_value), cimag(my_value),
                     creal(ref_value), cimag(ref_value));
            max_error = fmax(max_error, current_error);
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw 3D FFT with ray layout does not work correctly (%i "
             "%i %i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }

  grid_free_fft_grid_layout(fft_grid_layout);
  grid_free_fft_grid_layout(ref_grid_layout);
  free(buffer_1);
  free(buffer_2);

  if (errors == 0 && my_process == 0)
    printf("The 3D FFT with ray layout does work correctly (%i %i %i)/(%i %i "
           "%i)!\n",
           npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
           npts_global_ref[1], npts_global_ref[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_r2c_ray(const int npts_global[3],
                               const int npts_global_ref[3],
                               const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *ref_grid_layout = NULL;
  grid_create_fft_grid_layout(&ref_grid_layout, comm, npts_global_ref, dh_inv,
                              false, -1.0, NULL, NULL, false);

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout_from_reference(&fft_grid_layout, npts_global,
                                             -1.0, NULL, ref_grid_layout, true);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  const int my_number_of_elements_gs =
      fft_grid_layout->rays_per_process[my_process] * npts_global[2];

  int my_ray_offset = 0;
  for (int process = 0; process < my_process; process++)
    my_ray_offset += fft_grid_layout->rays_per_process[process];

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double *buffer_1 = calloc(imax(1, my_number_of_elements_rs), sizeof(double));
  double complex *buffer_2 =
      calloc(imax(1, my_number_of_elements_gs), sizeof(double complex));

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(buffer_1, 0, my_number_of_elements_rs * sizeof(double));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          buffer_1[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                    my_bounds_rs[1][0]) *
                       my_sizes_rs[2] +
                   (nz - my_bounds_rs[2][0])] = 1.0;

        fft_3d_fw_r2c_with_layout(buffer_1, buffer_2, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(fft_grid_layout, npts_global, nx, ny, nz, buffer_2, scale)          \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int index_x = fft_grid_layout->gspace.index_to_g[index][0];
          const int index_y = fft_grid_layout->gspace.index_to_g[index][1];
          const int index_z = fft_grid_layout->gspace.index_to_g[index][2];
          const double complex my_value = buffer_2[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_x) * nx / npts_global[0] +
                            ((double)index_y) * ny / npts_global[1] +
                            ((double)index_z) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_x,
                   index_y, index_z, nx, ny, nz, creal(my_value),
                   cimag(my_value), creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw R2C-3D FFT with ray layout does not work correctly (%i %i "
             "%i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }
  fflush(stdout);

  // Check backwards 3D FFTs
  int total_number_of_rays = 0;
  for (int process = 0; process < cp_mpi_comm_size(comm); process++)
    total_number_of_rays += fft_grid_layout->rays_per_process[process];
  max_error = 0.0;
  number_of_tests = 0;
  for (int nz = 0; nz < npts_global[2]; nz++) {
    for (int nxy = 0; nxy < total_number_of_rays; nxy++) {
      if (test_every > 0 && number_of_tests % test_every != 0) {
        number_of_tests++;
        continue;
      }
      number_of_tests++;
      const int nx = fft_grid_layout->dist.ray_to_xy[nxy][0];
      const int ny = fft_grid_layout->dist.ray_to_xy[nxy][1];

      memset(buffer_2, 0,
             fft_grid_layout->npts_gs_local * sizeof(double complex));

      if (nxy >= my_ray_offset &&
          nxy < my_ray_offset + fft_grid_layout->rays_per_process[my_process]) {
        for (int index = 0; index < my_number_of_elements_gs; index++) {
          if (fft_grid_layout->gspace.index_to_g[index][0] == nx &&
              fft_grid_layout->gspace.index_to_g[index][1] == ny &&
              fft_grid_layout->gspace.index_to_g[index][2] == nz) {
            buffer_2[index] = 1.0;
            break;
          }
        }
      }

      fft_3d_bw_c2r_with_layout(buffer_2, buffer_1, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(buffer_1, my_sizes_rs, my_bounds_rs, npts_global, nx, ny, nz)       \
    reduction(max : max_error) collapse(3)
      for (int mx = 0; mx < my_sizes_rs[0]; mx++) {
        for (int my = 0; my < my_sizes_rs[1]; my++) {
          for (int mz = 0; mz < my_sizes_rs[2]; mz++) {
            const double my_value =
                buffer_1[(mx * my_sizes_rs[1] + my) * my_sizes_rs[2] + mz];
            const double ref_value =
                cos(2.0 * pi *
                    (((double)mx + my_bounds_rs[0][0]) * nx / npts_global[0] +
                     ((double)my + my_bounds_rs[1][0]) * ny / npts_global[1] +
                     ((double)mz + my_bounds_rs[2][0]) * nz / npts_global[2]));
            double current_error = fabs(my_value - ref_value);
            if (current_error > 1e-12)
              printf("ERROR %i %i %i/%i %i %i: (%f) (%f)\n", mx, my, mz, nx, ny,
                     nz, my_value, ref_value);
            max_error = fmax(max_error, current_error);
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw C2R-3D FFT with ray layout does not work correctly (%i "
             "%i %i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }

  grid_free_fft_grid_layout(fft_grid_layout);
  grid_free_fft_grid_layout(ref_grid_layout);
  free(buffer_1);
  free(buffer_2);

  if (errors == 0 && my_process == 0)
    printf(
        "The R2C-3D FFT with ray layout does work correctly (%i %i %i)/(%i %i "
        "%i)!\n",
        npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
        npts_global_ref[1], npts_global_ref[2]);
  return errors;
}

/*******************************************************************************
 * \brief Function to test the parallel FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
static int fft_test_3d_r2c_ray_halfspace(const int npts_global[3],
                                  const int npts_global_ref[3],
                                  const int test_every) {
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);

  int errors = 0;

  const double pi = acos(-1);
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  fft_grid_layout *ref_grid_layout = NULL;
  grid_create_fft_grid_layout(&ref_grid_layout, comm, npts_global_ref, dh_inv,
                              true, -1.0, NULL, NULL, false);

  fft_grid_layout *fft_grid_layout = NULL;
  grid_create_fft_grid_layout_from_reference(&fft_grid_layout, npts_global,
                                             -1.0, NULL, ref_grid_layout, true);

  int (*my_bounds_rs)[2] = fft_grid_layout->proc2local_rs[my_process];
  int my_sizes_rs[3];
  for (int dir = 0; dir < 3; dir++)
    my_sizes_rs[dir] = my_bounds_rs[dir][1];
  const int my_number_of_elements_rs = product3(my_sizes_rs);

  const int my_number_of_elements_gs = fft_grid_layout->npts_gs_local;

  int my_ray_offset = 0;
  for (int process = 0; process < my_process; process++)
    my_ray_offset += fft_grid_layout->rays_per_process[process];

  const double scale = 1.0 / ((double)npts_global[0]) /
                       ((double)npts_global[1]) / ((double)npts_global[2]);

  double *buffer_1 = calloc(imax(1, my_number_of_elements_rs), sizeof(double));
  double complex *buffer_2 =
      calloc(my_number_of_elements_gs, sizeof(double complex));

  // Check forward 3D FFTs
  double max_error = 0.0;
  int number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;
        memset(buffer_1, 0, my_number_of_elements_rs * sizeof(double));

        if (nx >= my_bounds_rs[0][0] &&
            nx <= my_bounds_rs[0][0] + my_bounds_rs[0][1] - 1 &&
            ny >= my_bounds_rs[1][0] &&
            ny <= my_bounds_rs[1][0] + my_bounds_rs[1][1] - 1 &&
            nz >= my_bounds_rs[2][0] &&
            nz <= my_bounds_rs[2][0] + my_bounds_rs[2][1] - 1)
          buffer_1[((nx - my_bounds_rs[0][0]) * my_sizes_rs[1] + ny -
                    my_bounds_rs[1][0]) *
                       my_sizes_rs[2] +
                   (nz - my_bounds_rs[2][0])] = 1.0;

        fft_3d_fw_r2c_with_layout(buffer_1, buffer_2, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(fft_grid_layout, npts_global, nx, ny, nz, buffer_2, scale)          \
    reduction(max : max_error)
        for (int index = 0; index < fft_grid_layout->npts_gs_local; index++) {
          const int index_x = fft_grid_layout->gspace.index_to_g[index][0];
          const int index_y = fft_grid_layout->gspace.index_to_g[index][1];
          const int index_z = fft_grid_layout->gspace.index_to_g[index][2];
          const double complex my_value = buffer_2[index];
          const double complex ref_value =
              scale * cexp(-2.0 * I * pi *
                           (((double)index_x) * nx / npts_global[0] +
                            ((double)index_y) * ny / npts_global[1] +
                            ((double)index_z) * nz / npts_global[2]));
          double current_error = cabs(my_value - ref_value);
          if (current_error > 1e-12)
            printf("ERROR %i %i %i/%i %i %i: (%f %f) (%f %f)\n", index_x,
                   index_y, index_z, nx, ny, nz, creal(my_value),
                   cimag(my_value), creal(ref_value), cimag(ref_value));
          max_error = fmax(max_error, current_error);
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The fw R2C-3D FFT with ray layout does not work correctly (%i %i "
             "%i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }
  fflush(stdout);

  // Check backwards 3D FFTs
  int total_number_of_rays = 0;
  for (int process = 0; process < cp_mpi_comm_size(comm); process++)
    total_number_of_rays += fft_grid_layout->rays_per_process[process];
  max_error = 0.0;
  number_of_tests = 0;
  for (int nx = 0; nx < npts_global[0]; nx++) {
    for (int ny = 0; ny < npts_global[1]; ny++) {
      for (int nz = 0; nz < npts_global[2]; nz++) {
        if (test_every > 0 && number_of_tests % test_every != 0) {
          number_of_tests++;
          continue;
        }
        number_of_tests++;

        memset(buffer_2, 0,
               fft_grid_layout->npts_gs_local * sizeof(double complex));

        for (int index = 0; index < my_number_of_elements_gs; index++) {
          const int mx = fft_grid_layout->gspace.index_to_g[index][0];
          const int my = fft_grid_layout->gspace.index_to_g[index][1];
          const int mz = fft_grid_layout->gspace.index_to_g[index][2];
          buffer_2[index] = cexp(-2.0 * I * pi *
                                 (((double)mx) * nx / npts_global[0] +
                                  ((double)my) * ny / npts_global[1] +
                                  ((double)mz) * nz / npts_global[2]));
        }

        fft_3d_bw_c2r_with_layout(buffer_2, buffer_1, fft_grid_layout);

#pragma omp parallel for default(none)                                         \
    shared(buffer_1, my_sizes_rs, my_bounds_rs, npts_global, nx, ny, nz)       \
    reduction(max : max_error) collapse(3)
        for (int mx = 0; mx < my_sizes_rs[0]; mx++) {
          for (int my = 0; my < my_sizes_rs[1]; my++) {
            for (int mz = 0; mz < my_sizes_rs[2]; mz++) {
              const double my_value =
                  buffer_1[(mx * my_sizes_rs[1] + my) * my_sizes_rs[2] + mz];
              const double ref_value = (mx + my_bounds_rs[0][0] == nx &&
                                        my + my_bounds_rs[1][0] == ny &&
                                        mz + my_bounds_rs[2][0] == nz)
                                           ? (double)product3(npts_global)
                                           : 0.0;
              double current_error = fabs(my_value - ref_value);
              if (current_error > 1e-12)
                printf("ERROR %i %i %i/%i %i %i: (%f) (%f)\n", mx, my, mz, nx,
                       ny, nz, my_value, ref_value);
              max_error = fmax(max_error, current_error);
            }
          }
        }
      }
    }
  }
  fflush(stdout);
  cp_mpi_max_double(&max_error, 1, comm);

  if (max_error > 1e-12) {
    if (my_process == 0)
      printf("The bw C2R-3D FFT with ray layout (halfspace) does not work "
             "correctly (%i "
             "%i %i)/(%i %i %i): %f!\n",
             npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
             npts_global_ref[1], npts_global_ref[2], max_error);
    errors++;
  }

  grid_free_fft_grid_layout(fft_grid_layout);
  grid_free_fft_grid_layout(ref_grid_layout);
  free(buffer_1);
  free(buffer_2);

  if (errors == 0 && my_process == 0)
    printf(
        "The R2C-3D FFT with ray layout does work correctly (%i %i %i)/(%i %i "
        "%i)!\n",
        npts_global[0], npts_global[1], npts_global[2], npts_global_ref[0],
        npts_global_ref[1], npts_global_ref[2]);
  return errors;
}

/*******************************************************************************
 * \brief Verifies that a 3D forward transform run through the device entry
 *        point on a caller-owned, non-default stream reproduces the result of
 *        the host-facing wrapper (which uses the default GPU stream).
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_device_stream(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);
  if (!fft_lib_use_gpu_driver())
    return 0;

  const int npts_global[3] = {2, 4, 8};
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  fft_grid_layout *g = NULL;
  grid_create_fft_grid_layout(&g, comm, npts_global, dh_inv, false, -1.0, NULL,
                              NULL, false);

  int (*my_bounds_rs)[2] = g->proc2local_rs[my_process];
  const int rs_size =
      imax(1, my_bounds_rs[0][1] * my_bounds_rs[1][1] * my_bounds_rs[2][1]);
  const int gs_size = imax(1, g->npts_gs_local);

  double complex *rs =
      (double complex *)malloc((size_t)rs_size * sizeof(double complex));
  double complex *gs_ref =
      (double complex *)malloc((size_t)gs_size * sizeof(double complex));
  double complex *gs_dev =
      (double complex *)malloc((size_t)gs_size * sizeof(double complex));
  double complex *rs_in_check =
      (double complex *)malloc((size_t)rs_size * sizeof(double complex));
  cp_assert(rs != NULL && gs_ref != NULL && gs_dev != NULL &&
            rs_in_check != NULL);
  for (int i = 0; i < rs_size; i++)
    rs[i] = (double)(i % 7) + I * (double)(i % 5);

  // Reference result via the host-facing wrapper on the default stream.
  memset(gs_ref, 0, (size_t)gs_size * sizeof(double complex));
  fft_3d_fw_with_layout(rs, gs_ref, g);

  // Same transform, device entry point, caller-owned non-default stream.
  offload_activate_chosen_device();
  double complex *d_rs = NULL;
  double complex *d_gs = NULL;
  offloadMalloc((void **)&d_rs, (size_t)rs_size * sizeof(double complex));
  offloadMalloc((void **)&d_gs, (size_t)gs_size * sizeof(double complex));
  offloadStream_t stream;
  offloadStreamCreate(&stream);
  offloadMemcpyAsyncHtoD(d_rs, rs, (size_t)rs_size * sizeof(double complex),
                         stream);
  if (g->ray_distribution) {
    fft_3d_gpu_fw_ray_device(d_rs, true, d_gs, g->npts_gs_local, g->npts_global,
                             g->gspace.index_to_ray, g->proc2local_rs,
                             g->proc2local_ms, g->proc2local_x_gs,
                             g->rays_per_process, g->redistribution, g->comm,
                             g->sub_comm, (void *)stream);
  } else {
    fft_3d_gpu_fw_blocked_device(
        d_rs, true, d_gs, g->gspace.index_to_cart, g->npts_gs_local,
        g->npts_global, g->proc2local_rs, g->proc2local_ms, g->proc2local_gs,
        g->proc2local_x_gs, g->proc2local_y_gs, g->redistribution, g->comm,
        g->sub_comm, (void *)stream);
  }
  offloadMemcpyAsyncDtoH(gs_dev, d_gs, (size_t)gs_size * sizeof(double complex),
                         stream);
  offloadMemcpyAsyncDtoH(rs_in_check, d_rs,
                         (size_t)rs_size * sizeof(double complex), stream);
  offloadStreamSynchronize(stream);

  // In-place output variant: the result is written into the same device buffer
  // that holds the input, which the routine may only read before writing.
  const int ip_size = imax(rs_size, gs_size);
  double complex *d_ip = NULL;
  offloadMalloc((void **)&d_ip, (size_t)ip_size * sizeof(double complex));
  double complex *gs_ip =
      (double complex *)malloc((size_t)gs_size * sizeof(double complex));
  cp_assert(gs_ip != NULL);
  offloadMemcpyAsyncHtoD(d_ip, rs, (size_t)rs_size * sizeof(double complex),
                         stream);
  if (g->ray_distribution) {
    fft_3d_gpu_fw_ray_device(d_ip, true, d_ip, g->npts_gs_local, g->npts_global,
                             g->gspace.index_to_ray, g->proc2local_rs,
                             g->proc2local_ms, g->proc2local_x_gs,
                             g->rays_per_process, g->redistribution, g->comm,
                             g->sub_comm, (void *)stream);
  } else {
    fft_3d_gpu_fw_blocked_device(
        d_ip, true, d_ip, g->gspace.index_to_cart, g->npts_gs_local,
        g->npts_global, g->proc2local_rs, g->proc2local_ms, g->proc2local_gs,
        g->proc2local_x_gs, g->proc2local_y_gs, g->redistribution, g->comm,
        g->sub_comm, (void *)stream);
  }
  offloadMemcpyAsyncDtoH(gs_ip, d_ip, (size_t)gs_size * sizeof(double complex),
                         stream);
  offloadStreamSynchronize(stream);

  // Backward C2C on the same non-default stream, reusing the g-space input.
  double complex *rs_back_ref =
      (double complex *)malloc((size_t)rs_size * sizeof(double complex));
  cp_assert(rs_back_ref != NULL);
  memset(rs_back_ref, 0, (size_t)rs_size * sizeof(double complex));
  fft_3d_bw_with_layout(gs_ref, rs_back_ref, g);
  double complex *d_bw_in = NULL;
  double complex *d_bw_out = NULL;
  offloadMalloc((void **)&d_bw_in, (size_t)ip_size * sizeof(double complex));
  offloadMalloc((void **)&d_bw_out, (size_t)rs_size * sizeof(double complex));
  offloadMemcpyAsyncHtoD(d_bw_in, gs_ref,
                         (size_t)gs_size * sizeof(double complex), stream);
  if (g->ray_distribution) {
    fft_3d_gpu_bw_ray_device(d_bw_in, g->gspace.index_to_ray, g->npts_gs_local,
                             d_bw_out, true, g->npts_global, g->proc2local_rs,
                             g->proc2local_ms, g->proc2local_x_gs,
                             g->rays_per_process, g->redistribution, g->comm,
                             g->sub_comm, (void *)stream);
  } else {
    fft_3d_gpu_bw_blocked_device(
        d_bw_in, g->gspace.index_to_cart, g->npts_gs_local, d_bw_out, true,
        g->npts_global, g->proc2local_rs, g->proc2local_ms, g->proc2local_gs,
        g->proc2local_x_gs, g->proc2local_y_gs, g->redistribution, g->comm,
        g->sub_comm, (void *)stream);
  }
  double complex *rs_back_dev =
      (double complex *)malloc((size_t)rs_size * sizeof(double complex));
  cp_assert(rs_back_dev != NULL);
  offloadMemcpyAsyncDtoH(rs_back_dev, d_bw_out,
                         (size_t)rs_size * sizeof(double complex), stream);
  offloadStreamSynchronize(stream);
  offloadStreamDestroy(stream);
  offloadFree(d_rs);
  offloadFree(d_gs);
  offloadFree(d_ip);
  offloadFree(d_bw_in);
  offloadFree(d_bw_out);

  double max_error = 0.0;
  for (int i = 0; i < g->npts_gs_local; i++)
    max_error = fmax(max_error, cabs(gs_dev[i] - gs_ref[i]));
  double max_error_ip = 0.0;
  for (int i = 0; i < g->npts_gs_local; i++)
    max_error_ip = fmax(max_error_ip, cabs(gs_ip[i] - gs_ref[i]));
  double max_error_bw = 0.0;
  const int rs_count = my_bounds_rs[0][1] * my_bounds_rs[1][1] *
                       my_bounds_rs[2][1];
  for (int i = 0; i < rs_count; i++)
    max_error_bw = fmax(max_error_bw, cabs(rs_back_dev[i] - rs_back_ref[i]));
  double max_error_in = 0.0;
  for (int i = 0; i < rs_size; i++)
    max_error_in = fmax(max_error_in, cabs(rs_in_check[i] - rs[i]));
  cp_mpi_max_double(&max_error, 1, comm);
  cp_mpi_max_double(&max_error_ip, 1, comm);
  cp_mpi_max_double(&max_error_bw, 1, comm);
  cp_mpi_max_double(&max_error_in, 1, comm);

  const int errors = (max_error > 1e-10 || max_error_ip > 1e-10 ||
                      max_error_bw > 1e-10 || max_error_in > 1e-10)
                         ? 1
                         : 0;
  if (errors && my_process == 0)
    printf("The device 3D FFT on a non-default stream does not work correctly "
           "(%i %i %i): %f / in-place %f / bw %f / input-changed %f!\n",
           npts_global[0], npts_global[1], npts_global[2], max_error,
           max_error_ip, max_error_bw, max_error_in);
  else if (my_process == 0 && errors == 0)
    printf("The device 3D FFT on a non-default stream works correctly "
           "(%i %i %i), including in-place output and backward!\n",
           npts_global[0], npts_global[1], npts_global[2]);

  free(gs_ip);
  free(rs_in_check);
  free(rs_back_ref);
  free(rs_back_dev);
  free(rs);
  free(gs_ref);
  free(gs_dev);
  grid_free_fft_grid_layout(g);
  return errors;
#else
  return 0;
#endif
}

/*******************************************************************************
 * \brief Verifies that a half-space R2C transform run through the device entry
 *        point on a caller-owned stream matches the host-facing wrapper.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_device_stream_r2c(void) {
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
  const cp_mpi_comm_t comm = cp_mpi_get_comm_world();
  const int my_process = cp_mpi_comm_rank(comm);
  if (!fft_lib_use_gpu_driver())
    return 0;

  const int npts_global[3] = {2, 4, 8};
  const double dh_inv[3][3] = {
      {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  fft_grid_layout *g = NULL;
  grid_create_fft_grid_layout(&g, comm, npts_global, dh_inv, true, -1.0, NULL,
                              NULL, false);

  int (*my_bounds_rs)[2] = g->proc2local_rs[my_process];
  const int rs_size =
      imax(1, my_bounds_rs[0][1] * my_bounds_rs[1][1] * my_bounds_rs[2][1]);
  const int out_n = imax(1, g->npts_gs_local);

  double *rs = (double *)malloc((size_t)rs_size * sizeof(double));
  double complex *gs_ref =
      (double complex *)malloc((size_t)out_n * sizeof(double complex));
  double complex *gs_dev =
      (double complex *)malloc((size_t)out_n * sizeof(double complex));
  cp_assert(rs != NULL && gs_ref != NULL && gs_dev != NULL);
  for (int i = 0; i < rs_size; i++)
    rs[i] = (double)(i % 11) - 5.0;

  memset(gs_ref, 0, (size_t)out_n * sizeof(double complex));
  fft_3d_fw_r2c_with_layout(rs, gs_ref, g);

  offload_activate_chosen_device();
  double *d_rs = NULL;
  double complex *d_gs = NULL;
  offloadMalloc((void **)&d_rs, (size_t)rs_size * sizeof(double));
  offloadMalloc((void **)&d_gs, (size_t)out_n * sizeof(double complex));
  offloadStream_t stream;
  offloadStreamCreate(&stream);
  offloadMemcpyAsyncHtoD(d_rs, rs, (size_t)rs_size * sizeof(double), stream);
  if (g->ray_distribution) {
    fft_3d_gpu_fw_r2c_ray_device(
        d_rs, d_gs, g->gspace.index_to_ray_pos, g->gspace.index_to_ray_neg,
        g->gspace.number_of_positive_gs_points,
        g->gspace.number_of_ray_pos_conj,
        g->gspace.number_of_negative_gs_points, g->npts_global,
        GRID_NPTS_GSPACE(g), g->proc2local_rs, g->proc2local_ms,
        g->proc2local_x_gs, g->rays_per_process, g->redistribution, g->comm,
        g->sub_comm, (void *)stream);
  } else {
    fft_3d_gpu_fw_r2c_blocked_device(
        d_rs, d_gs, g->gspace.index_to_cart_pos, g->gspace.index_to_cart_neg,
        g->gspace.number_of_positive_gs_points,
        g->gspace.number_of_negative_gs_points, g->npts_global,
        GRID_NPTS_GSPACE(g), g->proc2local_rs, g->proc2local_ms,
        g->proc2local_gs, g->proc2local_x_gs, g->proc2local_y_gs,
        g->redistribution, g->comm, g->sub_comm, (void *)stream);
  }
  offloadMemcpyAsyncDtoH(gs_dev, d_gs, (size_t)out_n * sizeof(double complex),
                         stream);
  offloadStreamSynchronize(stream);
  offloadStreamDestroy(stream);
  offloadFree(d_rs);
  offloadFree(d_gs);

  double max_error = 0.0;
  for (int i = 0; i < g->npts_gs_local; i++)
    max_error = fmax(max_error, cabs(gs_dev[i] - gs_ref[i]));
  cp_mpi_max_double(&max_error, 1, comm);

  const int errors = (max_error > 1e-10) ? 1 : 0;
  if (errors && my_process == 0)
    printf(
        "The device half-space R2C FFT on a non-default stream does not work "
        "correctly (%i %i %i): %f!\n",
        npts_global[0], npts_global[1], npts_global[2], max_error);
  else if (my_process == 0 && errors == 0)
    printf("The device half-space R2C FFT on a non-default stream works "
           "correctly (%i %i %i)!\n",
           npts_global[0], npts_global[1], npts_global[2]);

  free(rs);
  free(gs_ref);
  free(gs_dev);
  grid_free_fft_grid_layout(g);
  return errors;
#else
  return 0;
#endif
}

int fft_test_3d(void) {
  const int my_process = cp_mpi_comm_rank(cp_mpi_get_comm_world());

  int errors = 0;

  // Grid sizes to be checked
  const int npts_global[3] = {2, 4, 8};
  const int npts_global_small[3] = {2, 3, 5};
  const int npts_global_reverse[3] = {8, 4, 2};
  const int npts_global_small_reverse[3] = {5, 3, 2};

  clock_t begin = clock();
  // Check the cartesian to sorted layout
  errors += fft_test_3d_cartesian(npts_global, 5);
  errors += fft_test_3d_cartesian(npts_global_small, 13);
  errors += fft_test_3d_cartesian(npts_global_reverse, 11);
  errors += fft_test_3d_cartesian(npts_global_small_reverse, 7);

  // Check the cartesian to cartesian layout
  errors += fft_test_3d_cartesian_cart(npts_global, 5);
  errors += fft_test_3d_cartesian_cart(npts_global_small, 13);
  errors += fft_test_3d_cartesian_cart(npts_global_reverse, 11);
  errors += fft_test_3d_cartesian_cart(npts_global_small_reverse, 7);

  // Check the cartesian layout
  errors += fft_test_3d_r2c_cartesian(npts_global, 13);
  errors += fft_test_3d_r2c_cartesian(npts_global_small, 17);
  errors += fft_test_3d_r2c_cartesian(npts_global_reverse, 19);
  errors += fft_test_3d_r2c_cartesian(npts_global_small_reverse, 11);

  // Check the cartesian layout with the halfspace flavor
  errors += fft_test_3d_r2c_cartesian_halfspace(npts_global, 13);
  errors += fft_test_3d_r2c_cartesian_halfspace(npts_global_small, 17);
  errors += fft_test_3d_r2c_cartesian_halfspace(npts_global_reverse, 19);
  errors += fft_test_3d_r2c_cartesian_halfspace(npts_global_small_reverse, 11);

  // Check the ray layout with the same grid sizes
  errors += fft_test_3d_ray(npts_global, npts_global, 19);
  errors += fft_test_3d_ray(npts_global_small, npts_global_small, 11);
  errors += fft_test_3d_ray(npts_global_small, npts_global, 13);
  errors += fft_test_3d_ray(npts_global_reverse, npts_global_reverse, 17);

  // Check the ray layout with the same grid sizes
  errors += fft_test_3d_r2c_ray(npts_global, npts_global, 19);
  errors += fft_test_3d_r2c_ray(npts_global_small, npts_global_small, 11);
  errors += fft_test_3d_r2c_ray(npts_global_small, npts_global, 13);
  errors += fft_test_3d_r2c_ray(npts_global_reverse, npts_global_reverse, 17);
  errors +=
      fft_test_3d_r2c_ray(npts_global_small_reverse, npts_global_reverse, 17);

  // Check the ray layout with the same grid sizes in half space
  errors += fft_test_3d_r2c_ray_halfspace(npts_global, npts_global, 19);
  errors +=
      fft_test_3d_r2c_ray_halfspace(npts_global_small, npts_global_small, 11);
  errors += fft_test_3d_r2c_ray_halfspace(npts_global_small, npts_global, 13);
  errors += fft_test_3d_r2c_ray_halfspace(npts_global_reverse,
                                          npts_global_reverse, 17);
  errors += fft_test_3d_r2c_ray_halfspace(npts_global_small_reverse,
                                          npts_global_reverse, 17);

  // Check that the device entry points honour a caller-owned stream
  errors += fft_test_device_stream();
  errors += fft_test_device_stream_r2c();

  clock_t end = clock();

  if (errors == 0 && my_process == 0)
    fprintf(stdout, "\n The 3D FFT routines work correctly!\n");
  if (cp_mpi_comm_rank(cp_mpi_get_comm_world()) == 0)
    printf("Time to test high-level FFTs: %f\n",
           (double)(end - begin) / CLOCKS_PER_SEC);
  return errors;
}

// EOF
