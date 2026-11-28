!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief This module returns additional info on PW grids.
!>
!> The heavy lifting (FFT-friendly grid-size selection, bounds and cutoff
!> determination) has been migrated to the C FFT backend
!> (see fft_grid_layout.c / fft_api). These routines are thin Fortran wrappers
!> kept for API compatibility.
!> \par History
!>      JGH (09-06-2007) : Created from pw_grids
!>      Migrated to the C backend.
!> \author JGH
! **************************************************************************************************
MODULE pw_grid_info

   USE fft_api,                         ONLY: fft_grid_dim_bounds_from_n,&
                                              fft_grid_dim_find_cutoff,&
                                              fft_grid_dim_init_setup,&
                                              fft_grid_dim_n_for_fft
   USE kinds,                           ONLY: dp
   USE pw_grid_types,                   ONLY: pw_grid_type
#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE
   PUBLIC :: pw_find_cutoff, pw_grid_init_setup, pw_grid_bounds_from_n, pw_grid_n_for_fft

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'pw_grid_info'

CONTAINS

! **************************************************************************************************
!> \brief Returns the grid size needed for the given box and all constraints.
!> \param hmat ...
!> \param cutoff ...
!> \param spherical ...
!> \param odd ...
!> \param fft_usage ...
!> \param ncommensurate ...
!> \param icommensurate ...
!> \param ref_grid ...
!> \param n_orig ...
!> \return ...
! **************************************************************************************************
   FUNCTION pw_grid_init_setup(hmat, cutoff, spherical, odd, fft_usage, ncommensurate, &
                               icommensurate, ref_grid, n_orig) RESULT(n)
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      LOGICAL, INTENT(IN)                                :: spherical, odd, fft_usage
      INTEGER, INTENT(IN)                                :: ncommensurate, icommensurate
      TYPE(pw_grid_type), INTENT(IN), OPTIONAL           :: ref_grid
      INTEGER, INTENT(IN), OPTIONAL                      :: n_orig(3)
      INTEGER, DIMENSION(3)                              :: n

      INTEGER, TARGET                                    :: ref_npts(3)

      ref_npts = 0
      IF (ncommensurate > 0 .AND. icommensurate > 1) THEN
         CPASSERT(PRESENT(ref_grid))
      END IF
      IF (PRESENT(ref_grid)) ref_npts = ref_grid%npts

      CALL fft_grid_dim_init_setup(hmat, cutoff, spherical, odd, fft_usage, &
                                   ncommensurate, icommensurate, ref_npts=ref_npts, &
                                   n_orig=n_orig, n=n)

   END FUNCTION pw_grid_init_setup

! **************************************************************************************************
!> \brief Closest number of points >= n on which an FFT can be performed.
!> \param n ...
!> \param odd ...
!> \return ...
! **************************************************************************************************
   FUNCTION pw_grid_n_for_fft(n, odd) RESULT(nout)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: n
      LOGICAL, INTENT(IN), OPTIONAL                      :: odd
      INTEGER, DIMENSION(3)                              :: nout

      LOGICAL                                            :: my_odd

      my_odd = .FALSE.
      IF (PRESENT(odd)) my_odd = odd
      CPASSERT(ALL(n >= 0))

      CALL fft_grid_dim_n_for_fft(n, my_odd, nout)

   END FUNCTION pw_grid_n_for_fft

! **************************************************************************************************
!> \brief Bounds that distribute n points evenly around zero.
!> \param npts the number of points in each direction
!> \return ...
! **************************************************************************************************
   FUNCTION pw_grid_bounds_from_n(npts) RESULT(bounds)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: npts
      INTEGER, DIMENSION(2, 3)                           :: bounds

      CALL fft_grid_dim_bounds_from_n(npts, bounds)

   END FUNCTION pw_grid_bounds_from_n

! **************************************************************************************************
!> \brief Given a grid and a box, calculate the corresponding cutoff
!>      (in momentum units).
!> \param npts ...
!> \param h_inv ...
!> \return ...
! **************************************************************************************************
   FUNCTION pw_find_cutoff(npts, h_inv) RESULT(cutoff)
      INTEGER, DIMENSION(:), INTENT(IN)                  :: npts
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: h_inv
      REAL(KIND=dp)                                      :: cutoff

      INTEGER                                            :: npts3(3)

      CPASSERT(SIZE(npts) >= 3)
      npts3(1:3) = npts(1:3)
      cutoff = fft_grid_dim_find_cutoff(npts3, h_inv)

   END FUNCTION pw_find_cutoff

END MODULE pw_grid_info
