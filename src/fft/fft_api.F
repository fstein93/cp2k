!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: BSD-3-Clause                                                          !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Fortran API for the FFT package, which is written in C.
!> \author Frederick Stein
! **************************************************************************************************
MODULE fft_api
   USE ISO_C_BINDING, ONLY: &
      C_ASSOCIATED, C_BOOL, C_CHAR, C_DOUBLE, C_DOUBLE_COMPLEX, C_F_POINTER, C_FUNLOC, C_FUNPTR, C_INT, &
      C_INT64_T, C_LOC, C_NULL_CHAR, C_NULL_PTR, C_PTR
   USE kinds, ONLY: dp, int_8
   USE message_passing, ONLY: mp_comm_type
#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'fft_api'

   PUBLIC :: fft_library_init, fft_library_finalize
   PUBLIC :: fft_library_set_device_mpi
   PUBLIC :: fft_print_timing_report
   PUBLIC :: fft_backend_in_use, fft_has_guru_interface
   PUBLIC :: fft_allocate, fft_deallocate
   PUBLIC :: fft_register_1d_local, fft_register_2d_local, fft_register_3d_local
   PUBLIC :: fft_register_1d_local_inplace, fft_register_2d_local_inplace, &
             fft_register_3d_local_inplace
   PUBLIC :: fft_register_1d_r2c_local, fft_register_2d_r2c_local, fft_register_3d_r2c_local
   PUBLIC :: fft_register_1d_c2r_local, fft_register_2d_c2r_local, fft_register_3d_c2r_local
   PUBLIC :: fft_register_1d_r2c_local_inplace, fft_register_2d_r2c_local_inplace, &
             fft_register_3d_r2c_local_inplace
   PUBLIC :: fft_register_1d_c2r_local_inplace, fft_register_2d_c2r_local_inplace, &
             fft_register_3d_c2r_local_inplace
   PUBLIC :: fft_1d_local, fft_2d_local, fft_3d_local
   PUBLIC :: fft_1d_local_inplace, fft_2d_local_inplace, fft_3d_local_inplace
   PUBLIC :: fft_1d_r2c_local, fft_2d_r2c_local, fft_3d_r2c_local
   PUBLIC :: fft_1d_c2r_local, fft_2d_c2r_local, fft_3d_c2r_local
   PUBLIC :: fft_1d_r2c_local_inplace, fft_2d_r2c_local_inplace, fft_3d_r2c_local_inplace
   PUBLIC :: fft_1d_c2r_local_inplace, fft_2d_c2r_local_inplace, fft_3d_c2r_local_inplace
   PUBLIC :: fft_grid_type, fft_create_grid, fft_create_grid_from_reference
   PUBLIC :: fft_grid_is_associated
   PUBLIC :: fft_grid_create_distributed, fft_grid_create_local, fft_grid_create_extended_copy
   PUBLIC :: fft_grid_get_grid_span, fft_grid_get_spherical, fft_grid_get_cutoff
   PUBLIC :: fft_grid_get_volume, fft_grid_get_dvolume, fft_grid_get_dr, fft_grid_get_dr_i
   PUBLIC :: fft_grid_get_dh, fft_grid_get_dh_ij, fft_grid_get_dh_col, fft_grid_get_dh_inv, fft_grid_get_dh_inv_ij
   PUBLIC :: fft_grid_get_orthorhombic
   PUBLIC :: fft_free_grid
   PUBLIC :: fft_grid_get_npts_global, fft_grid_get_comm
   PUBLIC :: fft_grid_update_cell, fft_grid_get_cell_info, fft_grid_get_info, fft_grid_set_cell_info
   PUBLIC :: fft_grid_materialize_g_arrays, fft_grid_change_cell
   PUBLIC :: fft_grid_get_proc2local_rs, fft_grid_get_proc2local_ms, fft_grid_get_proc2local_gs
   PUBLIC :: fft_grid_get_rays_per_process
   PUBLIC :: fft_grid_get_xy_to_process
   PUBLIC :: fft_choose_proc_grid
   PUBLIC :: fft_grid_get_proc_grid
   PUBLIC :: fft_grid_is_ray_distributed, fft_grid_get_num_pe, fft_grid_has_z0_halfplane, &
             fft_grid_is_blocked_state
   PUBLIC :: fft_grid_prepare_ray_mapping
   PUBLIC :: fft_grid_generate_g_space
   PUBLIC :: fft_grid_generate_local_g_space
   PUBLIC :: fft_grid_get_yzp_max
   PUBLIC :: fft_grid_get_yzp
   PUBLIC :: fft_grid_get_npts_gs_local
   PUBLIC :: fft_grid_get_index_to_g
   PUBLIC :: fft_grid_get_index_to_fft
   PUBLIC :: fft_grid_get_gsquared
   PUBLIC :: fft_grid_get_g_hat, fft_grid_materialize_ghatmap
   PUBLIC :: fft_grid_compute_g_vectors
   PUBLIC :: fft_grid_get_local_ghatmap
   PUBLIC :: fft_plan_type, fft_create_plan_1d, fft_1d, fft_destroy_plan
   PUBLIC :: fft_3d_fw_with_layout, fft_3d_fw_r2c_with_layout
   PUBLIC :: fft_3d_bw_with_layout, fft_3d_bw_c2r_with_layout
   PUBLIC :: fft_grid_get_local_index_to_ref_grid
   PUBLIC :: fft_grid_set_yz_mapping
   PUBLIC :: fft_grid_set_spherical
   PUBLIC :: fft_grid_dim_init_setup, fft_grid_dim_n_for_fft
   PUBLIC :: fft_grid_dim_n_from_cutoff, fft_grid_dim_bounds_from_n, fft_grid_dim_find_cutoff
   PUBLIC :: fft_grid_use_ray_distribution, fft_grid_is_blocked
   PUBLIC :: fft_grid_distribute_g_space
   PUBLIC :: fft_grid_get_pos_of_x
   PUBLIC :: fft_grid_get_g0_info, fft_grid_get_ghatmap

   ! Keep it synchronized with fft_api_F.c
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_BACKEND_DEFAULT = 1
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_BACKEND_FFTW = 2
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_BACKEND_GPU = 3
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_FFTW_MODE_ESTIMATE = 11
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_FFTW_MODE_MEASURE = 12
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_FFTW_MODE_PATIENT = 13
   INTEGER, PARAMETER, PUBLIC :: FFT_LIBRARY_FFTW_MODE_EXHAUSTIVE = 14

   INTERFACE fft_allocate
      MODULE PROCEDURE :: fft_allocate_real_1
      MODULE PROCEDURE :: fft_allocate_real_2
      MODULE PROCEDURE :: fft_allocate_real_3
      MODULE PROCEDURE :: fft_allocate_complex_1
      MODULE PROCEDURE :: fft_allocate_complex_2
      MODULE PROCEDURE :: fft_allocate_complex_3
   END INTERFACE fft_allocate

   INTERFACE fft_deallocate
      MODULE PROCEDURE :: fft_free_real_1
      MODULE PROCEDURE :: fft_free_real_2
      MODULE PROCEDURE :: fft_free_real_3
      MODULE PROCEDURE :: fft_free_complex_1
      MODULE PROCEDURE :: fft_free_complex_2
      MODULE PROCEDURE :: fft_free_complex_3
   END INTERFACE fft_deallocate

   INTERFACE
      SUBROUTINE fft_allocate_double_c(length, buffer) BIND(C, name="fft_allocate_double_F")
         IMPORT :: C_PTR, C_INT
         INTEGER(C_INT), VALUE :: length
         TYPE(C_PTR) :: buffer
      END SUBROUTINE fft_allocate_double_c
   END INTERFACE

   INTERFACE
      SUBROUTINE fft_allocate_complex_c(length, buffer) BIND(C, name="fft_allocate_complex_F")
         IMPORT :: C_PTR, C_INT
         INTEGER(C_INT), VALUE :: length
         TYPE(C_PTR) :: buffer
      END SUBROUTINE fft_allocate_complex_c
   END INTERFACE

   INTERFACE
      SUBROUTINE fft_free_double_c(buffer) BIND(C, name="fft_free_double_F")
         IMPORT :: C_PTR
         TYPE(C_PTR), VALUE :: buffer
      END SUBROUTINE fft_free_double_c
   END INTERFACE

   INTERFACE
      SUBROUTINE fft_free_complex_c(buffer) BIND(C, name="fft_free_complex_F")
         IMPORT :: C_PTR
         TYPE(C_PTR), VALUE :: buffer
      END SUBROUTINE fft_free_complex_c
   END INTERFACE

   TYPE fft_grid_type
      PRIVATE
      TYPE(C_PTR) :: fft_grid = C_NULL_PTR
   END TYPE fft_grid_type

! **************************************************************************************************
!> \brief Cached 1D FFT plan description for the new FFT backend.
! **************************************************************************************************
   TYPE fft_plan_type
      LOGICAL :: fsign = .TRUE.
      LOGICAL :: trans_in = .FALSE., trans_out = .FALSE., valid = .FALSE.
      INTEGER :: n = -1, m = -1, ldx_in = -1, ldx_out = -1
   END TYPE fft_plan_type

CONTAINS

! **************************************************************************************************
!> \brief Initialize FFT library
!> \param backend ...
!> \param planning_mode ...
!> \param use_guru_interface ...
!> \param wisdom_file ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_library_init(backend, planning_mode, use_fft_mpi, use_guru_interface, wisdom_file, status)
      INTEGER, INTENT(IN)                                :: backend, planning_mode
      LOGICAL, INTENT(IN)                                :: use_fft_mpi, use_guru_interface
      CHARACTER(LEN=*), INTENT(IN)                       :: wisdom_file
      INTEGER, INTENT(OUT)                               :: status

      CHARACTER(KIND=C_CHAR, LEN=1), ALLOCATABLE, &
         DIMENSION(:), TARGET                            :: wisdom_file_c
      INTEGER                                            :: i
      INTERFACE
         INTEGER(C_INT) FUNCTION fft_library_init_c(backend, planning_mode, use_fft_mpi, use_guru_interface, &
                                                    wisdom_file) BIND(C, name="fft_library_init_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), VALUE :: backend, planning_mode
            LOGICAL(C_BOOL), VALUE :: use_fft_mpi, use_guru_interface
            TYPE(C_PTR), VALUE :: wisdom_file

         END FUNCTION fft_library_init_c
      END INTERFACE

      ALLOCATE (wisdom_file_c(LEN_TRIM(wisdom_file) + 1))
      DO i = 1, LEN_TRIM(wisdom_file)
         wisdom_file_c(i) = wisdom_file(i:i)
      END DO
      wisdom_file_c(LEN_TRIM(wisdom_file) + 1) = C_NULL_CHAR

      status = INT(fft_library_init_c(backend, planning_mode, &
                                      LOGICAL(use_fft_mpi, C_BOOL), LOGICAL(use_guru_interface, C_BOOL), C_LOC(wisdom_file_c)))

      DEALLOCATE (wisdom_file_c)

   END SUBROUTINE fft_library_init

! **************************************************************************************************
!> \brief Tell the FFT/MPI layer whether GPU-to-GPU (GPU-aware) MPI may be used.
!> \param use_device_mpi whether device buffers may be passed directly to MPI
! **************************************************************************************************
   SUBROUTINE fft_library_set_device_mpi(use_device_mpi)
      LOGICAL, INTENT(IN)                                :: use_device_mpi
      INTERFACE
         SUBROUTINE cp_mpi_set_use_g2g_c(flag) BIND(C, name="cp_mpi_set_use_g2g")
            IMPORT :: C_BOOL
            LOGICAL(C_BOOL), VALUE :: flag
         END SUBROUTINE cp_mpi_set_use_g2g_c
      END INTERFACE

      CALL cp_mpi_set_use_g2g_c(LOGICAL(use_device_mpi, C_BOOL))

   END SUBROUTINE fft_library_set_device_mpi

! **************************************************************************************************
!> \brief Finalize FFT library
!> \param wisdom_file ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_library_finalize(wisdom_file)
      CHARACTER(LEN=*), INTENT(IN)                       :: wisdom_file

      CHARACTER(KIND=C_CHAR, LEN=1), ALLOCATABLE, &
         DIMENSION(:), TARGET                            :: wisdom_file_c
      INTEGER                                            :: i
      INTERFACE
         SUBROUTINE fft_library_finalize_c(wisdom_file) BIND(C, name="fft_library_finalize_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: wisdom_file
         END SUBROUTINE fft_library_finalize_c
      END INTERFACE

      ALLOCATE (wisdom_file_c(LEN_TRIM(wisdom_file) + 1))
      DO i = 1, LEN_TRIM(wisdom_file)
         wisdom_file_c(i) = wisdom_file(i:i)
      END DO
      wisdom_file_c(LEN_TRIM(wisdom_file) + 1) = C_NULL_CHAR

      CALL fft_library_finalize_c(C_LOC(wisdom_file_c))

      DEALLOCATE (wisdom_file_c)

   END SUBROUTINE fft_library_finalize

! **************************************************************************************************
!> \brief Print FFT library statistics
!> \param threshold ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_print_timing_report(threshold, output_unit, mpi_comm)
      REAL(KIND=dp), INTENT(IN)                          :: threshold
      INTEGER, INTENT(IN)                                :: output_unit
      TYPE(mp_comm_type), INTENT(IN)                     :: mpi_comm

      INTERFACE
         SUBROUTINE fft_print_timing_report_unit_c(threshold, print_func, output_unit, fortran_comm) &
            BIND(C, name="fft_print_timing_report_unit_F")
            IMPORT :: C_DOUBLE, C_FUNPTR, C_INT
            REAL(C_DOUBLE), VALUE :: threshold
            TYPE(C_FUNPTR), VALUE :: print_func
            INTEGER(C_INT), VALUE :: output_unit, fortran_comm
         END SUBROUTINE fft_print_timing_report_unit_c
      END INTERFACE

      CALL fft_print_timing_report_unit_c(REAL(threshold, C_DOUBLE), &
                                          C_FUNLOC(fft_timing_print_func), INT(output_unit, C_INT), &
                                          INT(mpi_comm%get_handle(), C_INT))
   END SUBROUTINE fft_print_timing_report

! **************************************************************************************************
!> \brief Callback to write FFT timing output to a Fortran output unit.
! **************************************************************************************************
   SUBROUTINE fft_timing_print_func(msg, msglen, output_unit) &
      BIND(C, name="fft_api_timing_print_func")
      CHARACTER(KIND=C_CHAR), INTENT(IN)                 :: msg(*)
      INTEGER(KIND=C_INT), INTENT(IN), VALUE             :: msglen, output_unit

      IF (output_unit <= 0) RETURN
      WRITE (output_unit, FMT="(*(A))", ADVANCE="NO") msg(1:msglen)
   END SUBROUTINE fft_timing_print_func

! **************************************************************************************************
!> \brief Inquire the library backend in use
!> \return ...
!> \author Frederick Stein
! **************************************************************************************************
   INTEGER FUNCTION fft_backend_in_use()

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_backend_in_use_c() &
            BIND(C, name="fft_backend_in_use_F")
            IMPORT :: C_INT
         END FUNCTION fft_backend_in_use_c
      END INTERFACE

      fft_backend_in_use = fft_backend_in_use_c()

   END FUNCTION fft_backend_in_use

! **************************************************************************************************
!> \brief Inquire whether a guru interface is available
!> \return ...
!> \author Frederick Stein
! **************************************************************************************************
   LOGICAL FUNCTION fft_has_guru_interface()

      INTERFACE
         LOGICAL(C_BOOL) FUNCTION fft_has_guru_interface_c() &
            BIND(C, name="fft_has_guru_interface_F")
            IMPORT :: C_BOOL
         END FUNCTION fft_has_guru_interface_c
      END INTERFACE

      fft_has_guru_interface = fft_has_guru_interface_c()

   END FUNCTION fft_has_guru_interface

   #:set maxdim = 3
   #:for dim in range(1, maxdim+1)
      #:for type in ["COMPLEX", "REAL"]
! **************************************************************************************************
!> \brief Allocate an array for use with the FFT library
!> \param buffer ...
!> \param length ...
!> \author Frederick Stein
! **************************************************************************************************
         SUBROUTINE fft_allocate_${type}$_${dim}$ (buffer, length)
            ${type}$ (KIND=dp), CONTIGUOUS, &
               DIMENSION(:${", :"*(dim-1)}$), POINTER          :: buffer
            INTEGER, DIMENSION(${dim}$), INTENT(IN)            :: length

            TYPE(C_PTR)                                        :: buffer_c

            buffer_c = C_NULL_PTR

            CALL fft_allocate_complex_c(INT(PRODUCT(length), C_INT), buffer_c)

            CALL C_F_POINTER(buffer_c, buffer, length)

         END SUBROUTINE fft_allocate_${type}$_${dim}$
      #:endfor
   #:endfor

! **************************************************************************************************
!> \brief Free a complex array allocated with fft_allocate_complex
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_complex_1(buffer)
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         POINTER                                         :: buffer

      CALL fft_free_complex_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_complex_1

! **************************************************************************************************
!> \brief Free a complex array allocated with fft_allocate_complex
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_complex_2(buffer)
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: buffer

      CALL fft_free_complex_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_complex_2

! **************************************************************************************************
!> \brief Free a complex array allocated with fft_allocate_complex
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_complex_3(buffer)
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: buffer

      CALL fft_free_complex_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_complex_3

! **************************************************************************************************
!> \brief Free a double array allocated with fft_allocate_double
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_real_1(buffer)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: buffer

      CALL fft_free_double_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_real_1

! **************************************************************************************************
!> \brief Free a double array allocated with fft_allocate_double
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_real_2(buffer)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: buffer

      CALL fft_free_double_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_real_2

! **************************************************************************************************
!> \brief Free a double array allocated with fft_allocate_double
!> \param buffer ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_free_real_3(buffer)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: buffer

      CALL fft_free_double_c(C_LOC(buffer))

      NULLIFY (buffer)

   END SUBROUTINE fft_free_real_3

! **************************************************************************************************
!> \brief Registers a complex-to-complex 1D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose_in ...
!> \param transpose_out ...
!> \param leading_dimension_in ...
!> \param leading_dimension_out ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_1d_local(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                                    leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_in* &
                                  MERGE(fft_size, number_of_ffts, transpose_in)), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_out* &
                                  MERGE(fft_size, number_of_ffts, transpose_out)) &
         , INTENT(OUT), TARGET                           :: grid_out

      INTERFACE
         SUBROUTINE fft_register_1d_local_c(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                                            leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_register_1d_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_1d_local_c
      END INTERFACE

      CALL fft_register_1d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                   INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                   LOGICAL(transpose_out, C_BOOL), leading_dimension_in, leading_dimension_out, &
                                   C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_register_1d_local

! **************************************************************************************************
!> \brief Registers a complex-to-complex 2D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose_in ...
!> \param transpose_out ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_2d_local(direction, fft_size, number_of_ffts, &
                                    transpose_in, transpose_out, grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_register_2d_local_c(direction, fft_size, number_of_ffts, &
                                            transpose_in, transpose_out, grid_in, grid_out) &
            BIND(C, name="fft_register_2d_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(2) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_2d_local_c
      END INTERFACE

      CALL fft_register_2d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                   INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                   LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_register_2d_local

! **************************************************************************************************
!> \brief Registers a complex-to-complex 3D FFT
!> \param direction ...
!> \param fft_size ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_3d_local(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                                    grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_register_3d_local_c(direction, fft_size, number_of_ffts, transpose_in, &
                                            transpose_out, grid_in, grid_out) &
            BIND(C, name="fft_register_3d_local_F")
            IMPORT :: C_INT, C_DOUBLE_COMPLEX, C_BOOL, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_3d_local_c
      END INTERFACE

      CALL fft_register_3d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                   INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                   LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_register_3d_local

! **************************************************************************************************
!> \brief Registers a complex-to-complex 1D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose ...
!> \param leading_dimension ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_1d_local_inplace(direction, fft_size, number_of_ffts, &
                                            transpose, leading_dimension, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      COMPLEX(KIND=dp), DIMENSION(leading_dimension* &
                                  MERGE(fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_1d_local_inplace_c(direction, fft_size, number_of_ffts, &
                                                    transpose, leading_dimension, grid) &
            BIND(C, name="fft_register_1d_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            INTEGER(C_INT), VALUE :: leading_dimension
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_1d_local_inplace_c
      END INTERFACE

      CALL fft_register_1d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                           INT(number_of_ffts, C_INT), &
                                           LOGICAL(transpose, C_BOOL), leading_dimension, C_LOC(grid))

   END SUBROUTINE fft_register_1d_local_inplace

! **************************************************************************************************
!> \brief Registers a complex-to-complex 2D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_2d_local_inplace(direction, fft_size, number_of_ffts, transpose, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_2d_local_inplace_c(direction, fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_2d_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(2) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_2d_local_inplace_c
      END INTERFACE

      CALL fft_register_2d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                           INT(number_of_ffts, C_INT), &
                                           LOGICAL(transpose, C_BOOL), C_LOC(grid))

   END SUBROUTINE fft_register_2d_local_inplace

! **************************************************************************************************
!> \brief Registers a complex-to-complex 3D FFT
!> \param direction ...
!> \param fft_size ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_register_3d_local_inplace(direction, fft_size, number_of_ffts, transpose, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_3d_local_inplace_c(direction, fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_3d_local_inplace_F")
            IMPORT :: C_INT, C_DOUBLE_COMPLEX, C_BOOL, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_3d_local_inplace_c
      END INTERFACE

      CALL fft_register_3d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                           INT(number_of_ffts, C_INT), LOGICAL(transpose, C_BOOL), &
                                           C_LOC(grid))

   END SUBROUTINE fft_register_3d_local_inplace

! **************************************************************************************************
!> \brief Performs a complex-to-complex 1D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose_in ...
!> \param transpose_out ...
!> \param leading_dimension_in ...
!> \param leading_dimension_out ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_1d_local(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                           leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_in* &
                                  MERGE(fft_size, number_of_ffts, transpose_in)), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_out* &
                                  MERGE(fft_size, number_of_ffts, transpose_out)) &
         , INTENT(OUT), TARGET                           :: grid_out

      INTERFACE
         SUBROUTINE fft_1d_local_c(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                                   leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_1d_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_1d_local_c
      END INTERFACE

      CALL fft_1d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                          INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                          LOGICAL(transpose_out, C_BOOL), leading_dimension_in, leading_dimension_out, &
                          C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_1d_local

! **************************************************************************************************
!> \brief Performs a complex-to-complex 2D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose_in ...
!> \param transpose_out ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_2d_local(direction, fft_size, number_of_ffts, transpose_in, transpose_out, grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_2d_local_c(direction, fft_size, number_of_ffts, transpose_in, transpose_out, grid_in, grid_out) &
            BIND(C, name="fft_2d_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(2) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_2d_local_c
      END INTERFACE

      CALL fft_2d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                          INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                          LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_2d_local

! **************************************************************************************************
!> \brief Performs a complex-to-complex 3D FFT
!> \param direction ...
!> \param fft_size ...
!> \param grid_in ...
!> \param grid_out ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_3d_local(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                           grid_in, grid_out)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_3d_local_c(direction, fft_size, number_of_ffts, transpose_in, transpose_out, &
                                   grid_in, grid_out) &
            BIND(C, name="fft_3d_local_F")
            IMPORT :: C_INT, C_DOUBLE_COMPLEX, C_BOOL, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_3d_local_c
      END INTERFACE

      CALL fft_3d_local_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                          INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                          LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))

   END SUBROUTINE fft_3d_local

! **************************************************************************************************
!> \brief Performs a complex-to-complex 1D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose ...
!> \param leading_dimension ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_1d_local_inplace(direction, fft_size, number_of_ffts, transpose, leading_dimension, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      COMPLEX(KIND=dp), DIMENSION(leading_dimension* &
                                  MERGE(fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_1d_local_inplace_c(direction, fft_size, number_of_ffts, transpose, leading_dimension, grid) &
            BIND(C, name="fft_1d_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            INTEGER(C_INT), VALUE :: leading_dimension
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_1d_local_inplace_c
      END INTERFACE

      CALL fft_1d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                  INT(number_of_ffts, C_INT), &
                                  LOGICAL(transpose, C_BOOL), leading_dimension, C_LOC(grid))

   END SUBROUTINE fft_1d_local_inplace

! **************************************************************************************************
!> \brief Performs a complex-to-complex 2D FFT
!> \param direction ...
!> \param fft_size ...
!> \param number_of_ffts ...
!> \param transpose ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_2d_local_inplace(direction, fft_size, number_of_ffts, transpose, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_2d_local_inplace_c(direction, fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_2d_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(2) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_2d_local_inplace_c
      END INTERFACE

      CALL fft_2d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                  INT(number_of_ffts, C_INT), LOGICAL(transpose, C_BOOL), C_LOC(grid))

   END SUBROUTINE fft_2d_local_inplace

! **************************************************************************************************
!> \brief Performs a complex-to-complex 3D FFT
!> \param direction ...
!> \param fft_size ...
!> \param grid ...
!> \author Frederick Stein
! **************************************************************************************************
   SUBROUTINE fft_3d_local_inplace(direction, fft_size, number_of_ffts, transpose, grid)
      LOGICAL, INTENT(IN)                                :: direction
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      COMPLEX(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_3d_local_inplace_c(direction, fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_3d_local_inplace_F")
            IMPORT :: C_INT, C_DOUBLE_COMPLEX, C_BOOL, C_PTR
            LOGICAL(C_BOOL), VALUE :: direction
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_3d_local_inplace_c
      END INTERFACE

      CALL fft_3d_local_inplace_c(LOGICAL(direction, C_BOOL), INT(fft_size, C_INT), &
                                  INT(number_of_ffts, C_INT), LOGICAL(transpose, C_BOOL), C_LOC(grid))

   END SUBROUTINE fft_3d_local_inplace

! **************************************************************************************************
!> \brief Registers a real-to-complex 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_1d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      REAL(KIND=dp), DIMENSION(leading_dimension_in* &
                               MERGE(fft_size, number_of_ffts, transpose_in)), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_out* &
                                  MERGE(fft_size/2 + 1, number_of_ffts, &
                                        transpose_out)), INTENT(OUT), TARGET            :: grid_out

      INTERFACE
         SUBROUTINE fft_register_1d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_register_1d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_1d_r2c_local_c
      END INTERFACE

      CALL fft_register_1d_r2c_local_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                       LOGICAL(transpose_in, C_BOOL), LOGICAL(transpose_out, C_BOOL), &
                                       INT(leading_dimension_in, C_INT), INT(leading_dimension_out, C_INT), &
                                       C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_1d_r2c_local

! **************************************************************************************************
!> \brief Registers a complex-to-real 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_1d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_in* &
                                  MERGE(fft_size/2 + 1, number_of_ffts, &
                                        transpose_in)), INTENT(INOUT), TARGET           :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_register_1d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_register_1d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_1d_c2r_local_c
      END INTERFACE

      CALL fft_register_1d_c2r_local_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                       LOGICAL(transpose_in, C_BOOL), LOGICAL(transpose_out, C_BOOL), &
                                       INT(leading_dimension_in, C_INT), INT(leading_dimension_out, C_INT), &
                                       C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_1d_c2r_local

! **************************************************************************************************
!> \brief Registers a real-to-complex 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_2d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        grid_in, grid_out)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      REAL(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*number_of_ffts), INTENT(OUT), &
         TARGET                                          :: grid_out

      INTERFACE
         SUBROUTINE fft_register_2d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                grid_in, grid_out) &
            BIND(C, name="fft_register_2d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_2d_r2c_local_c
      END INTERFACE

      CALL fft_register_2d_r2c_local_c(INT(fft_size, C_INT), &
                                       INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                       LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_2d_r2c_local

! **************************************************************************************************
!> \brief Registers a complex-to-real 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_2d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        grid_in, grid_out)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_register_2d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                grid_in, grid_out) &
            BIND(C, name="fft_register_2d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_2d_c2r_local_c
      END INTERFACE

      CALL fft_register_2d_c2r_local_c(INT(fft_size, C_INT), &
                                       INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                       LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_2d_c2r_local

! **************************************************************************************************
!> \brief Registers a real-to-complex 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_3d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        grid_in, grid_out)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      REAL(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_register_3d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                grid_in, grid_out) &
            BIND(C, name="fft_register_3d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_3d_r2c_local_c
      END INTERFACE

      CALL fft_register_3d_r2c_local_c(INT(fft_size, C_INT), &
                                       INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                       LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_3d_r2c_local

! **************************************************************************************************
!> \brief Registers a complex-to-real 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_3d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                        grid_in, grid_out)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_register_3d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                                grid_in, grid_out) &
            BIND(C, name="fft_register_3d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_register_3d_c2r_local_c
      END INTERFACE

      CALL fft_register_3d_c2r_local_c(INT(fft_size, C_INT), &
                                       INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                                       LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_register_3d_c2r_local

! **************************************************************************************************
!> \brief Performs a real-to-complex 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_1d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      REAL(KIND=dp), DIMENSION(leading_dimension_in* &
                               MERGE(fft_size, number_of_ffts, transpose_in)), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_out* &
                                  MERGE(fft_size/2 + 1, number_of_ffts, &
                                        transpose_out)), INTENT(OUT), TARGET            :: grid_out

      INTERFACE
         SUBROUTINE fft_1d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_1d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_1d_r2c_local_c
      END INTERFACE

      CALL fft_1d_r2c_local_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                              LOGICAL(transpose_in, C_BOOL), LOGICAL(transpose_out, C_BOOL), &
                              INT(leading_dimension_in, C_INT), INT(leading_dimension_out, C_INT), &
                              C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_1d_r2c_local

! **************************************************************************************************
!> \brief Performs a complex-to-real 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_1d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               leading_dimension_in, leading_dimension_out, grid_in, grid_out)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      INTEGER, INTENT(IN)                                :: leading_dimension_in, &
                                                            leading_dimension_out
      COMPLEX(KIND=dp), DIMENSION(leading_dimension_in* &
                                  MERGE(fft_size/2 + 1, number_of_ffts, &
                                        transpose_in)), INTENT(INOUT), TARGET           :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_1d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       leading_dimension_in, leading_dimension_out, grid_in, grid_out) &
            BIND(C, name="fft_1d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            INTEGER(C_INT), VALUE :: leading_dimension_in, leading_dimension_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_1d_c2r_local_c
      END INTERFACE

      CALL fft_1d_c2r_local_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                              LOGICAL(transpose_in, C_BOOL), LOGICAL(transpose_out, C_BOOL), &
                              INT(leading_dimension_in, C_INT), INT(leading_dimension_out, C_INT), &
                              C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_1d_c2r_local

! **************************************************************************************************
!> \brief Performs a real-to-complex 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_2d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               grid_in, grid_out)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      REAL(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*number_of_ffts), INTENT(OUT), &
         TARGET                                          :: grid_out

      INTERFACE
         SUBROUTINE fft_2d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       grid_in, grid_out) &
            BIND(C, name="fft_2d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_2d_r2c_local_c
      END INTERFACE

      CALL fft_2d_r2c_local_c(INT(fft_size, C_INT), &
                              INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                              LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_2d_r2c_local

! **************************************************************************************************
!> \brief Performs a complex-to-real 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_2d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               grid_in, grid_out)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_2d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       grid_in, grid_out) &
            BIND(C, name="fft_2d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_2d_c2r_local_c
      END INTERFACE

      CALL fft_2d_c2r_local_c(INT(fft_size, C_INT), &
                              INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                              LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_2d_c2r_local

! **************************************************************************************************
!> \brief Performs a real-to-complex 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_3d_r2c_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               grid_in, grid_out)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      REAL(KIND=dp), &
         DIMENSION(PRODUCT(fft_size)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(OUT), TARGET                             :: grid_out

      INTERFACE
         SUBROUTINE fft_3d_r2c_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       grid_in, grid_out) &
            BIND(C, name="fft_3d_r2c_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_3d_r2c_local_c
      END INTERFACE

      CALL fft_3d_r2c_local_c(INT(fft_size, C_INT), &
                              INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                              LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_3d_r2c_local

! **************************************************************************************************
!> \brief Performs a complex-to-real 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_3d_c2r_local(fft_size, number_of_ffts, transpose_in, transpose_out, &
                               grid_in, grid_out)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose_in, transpose_out
      COMPLEX(KIND=dp), DIMENSION((fft_size(1)/2 + 1)* &
                                  fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid_in
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_out

      INTERFACE
         SUBROUTINE fft_3d_c2r_local_c(fft_size, number_of_ffts, transpose_in, transpose_out, &
                                       grid_in, grid_out) &
            BIND(C, name="fft_3d_c2r_local_F")
            IMPORT :: C_INT, C_BOOL, C_DOUBLE_COMPLEX, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose_in, transpose_out
            TYPE(C_PTR), VALUE :: grid_in, grid_out
         END SUBROUTINE fft_3d_c2r_local_c
      END INTERFACE

      CALL fft_3d_c2r_local_c(INT(fft_size, C_INT), &
                              INT(number_of_ffts, C_INT), LOGICAL(transpose_in, C_BOOL), &
                              LOGICAL(transpose_out, C_BOOL), C_LOC(grid_in), C_LOC(grid_out))
   END SUBROUTINE fft_3d_c2r_local

! **************************************************************************************************
!> \brief Registers an in-place real-to-complex 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_1d_r2c_local_inplace(fft_size, number_of_ffts, transpose, leading_dimension, grid)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      REAL(KIND=dp), DIMENSION(leading_dimension*MERGE( &
                               fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_1d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, leading_dimension, grid) &
            BIND(C, name="fft_register_1d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts, leading_dimension
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_1d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_register_1d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), INT(leading_dimension, C_INT), C_LOC(grid))
   END SUBROUTINE fft_register_1d_r2c_local_inplace

! **************************************************************************************************
!> \brief Registers an in-place real-to-complex 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_2d_r2c_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid

      INTERFACE
         SUBROUTINE fft_register_2d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_2d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_2d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_register_2d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_register_2d_r2c_local_inplace

! **************************************************************************************************
!> \brief Registers an in-place real-to-complex 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_3d_r2c_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_3d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_3d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_3d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_register_3d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_register_3d_r2c_local_inplace

! **************************************************************************************************
!> \brief Registers an in-place complex-to-real 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_1d_c2r_local_inplace(fft_size, number_of_ffts, transpose, leading_dimension, grid)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      REAL(KIND=dp), DIMENSION(leading_dimension*MERGE( &
                               fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_1d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, leading_dimension, grid) &
            BIND(C, name="fft_register_1d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts, leading_dimension
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_1d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_register_1d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), INT(leading_dimension, C_INT), C_LOC(grid))
   END SUBROUTINE fft_register_1d_c2r_local_inplace

! **************************************************************************************************
!> \brief Registers an in-place complex-to-real 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_2d_c2r_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid

      INTERFACE
         SUBROUTINE fft_register_2d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_2d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_2d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_register_2d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_register_2d_c2r_local_inplace

! **************************************************************************************************
!> \brief Registers an in-place complex-to-real 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_register_3d_c2r_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_register_3d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_register_3d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_register_3d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_register_3d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                               LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_register_3d_c2r_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place real-to-complex 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_1d_r2c_local_inplace(fft_size, number_of_ffts, transpose, leading_dimension, grid)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      REAL(KIND=dp), DIMENSION(leading_dimension*MERGE( &
                               fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_1d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, leading_dimension, grid) &
            BIND(C, name="fft_1d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts, leading_dimension
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_1d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_1d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), INT(leading_dimension, C_INT), C_LOC(grid))
   END SUBROUTINE fft_1d_r2c_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place real-to-complex 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_2d_r2c_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid

      INTERFACE
         SUBROUTINE fft_2d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_2d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_2d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_2d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_2d_r2c_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place real-to-complex 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_3d_r2c_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_3d_r2c_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_3d_r2c_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_3d_r2c_local_inplace_c
      END INTERFACE

      CALL fft_3d_r2c_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_3d_r2c_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place complex-to-real 1D FFT
! **************************************************************************************************
   SUBROUTINE fft_1d_c2r_local_inplace(fft_size, number_of_ffts, transpose, leading_dimension, grid)
      INTEGER, INTENT(IN)                                :: fft_size, number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      INTEGER, INTENT(IN)                                :: leading_dimension
      REAL(KIND=dp), DIMENSION(leading_dimension*MERGE( &
                               fft_size, number_of_ffts, transpose)), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_1d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, leading_dimension, grid) &
            BIND(C, name="fft_1d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), VALUE :: fft_size, number_of_ffts, leading_dimension
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_1d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_1d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), INT(leading_dimension, C_INT), C_LOC(grid))
   END SUBROUTINE fft_1d_c2r_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place complex-to-real 2D FFT
! **************************************************************************************************
   SUBROUTINE fft_2d_c2r_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(2), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*number_of_ffts), INTENT(INOUT), &
         TARGET                                          :: grid

      INTERFACE
         SUBROUTINE fft_2d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_2d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_2d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_2d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_2d_c2r_local_inplace

! **************************************************************************************************
!> \brief Performs an in-place complex-to-real 3D FFT
! **************************************************************************************************
   SUBROUTINE fft_3d_c2r_local_inplace(fft_size, number_of_ffts, transpose, grid)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_ffts
      LOGICAL, INTENT(IN)                                :: transpose
      REAL(KIND=dp), DIMENSION(2*(fft_size(1)/2 + 1)* &
                               fft_size(2)*fft_size(3)*number_of_ffts), &
         INTENT(INOUT), TARGET                           :: grid

      INTERFACE
         SUBROUTINE fft_3d_c2r_local_inplace_c(fft_size, number_of_ffts, transpose, grid) &
            BIND(C, name="fft_3d_c2r_local_inplace_F")
            IMPORT :: C_INT, C_BOOL, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            INTEGER(C_INT), VALUE :: number_of_ffts
            LOGICAL(C_BOOL), VALUE :: transpose
            TYPE(C_PTR), VALUE :: grid
         END SUBROUTINE fft_3d_c2r_local_inplace_c
      END INTERFACE

      CALL fft_3d_c2r_local_inplace_c(INT(fft_size, C_INT), INT(number_of_ffts, C_INT), &
                                      LOGICAL(transpose, C_BOOL), C_LOC(grid))
   END SUBROUTINE fft_3d_c2r_local_inplace

! **************************************************************************************************
!> \brief Whether the Fortran handle is associated with a C grid layout
! **************************************************************************************************
   LOGICAL FUNCTION fft_grid_is_associated(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      fft_grid_is_associated = C_ASSOCIATED(fft_grid%fft_grid)
   END FUNCTION fft_grid_is_associated

! **************************************************************************************************
!> \brief Create a FFT grid layout anew
!> \param fft_grid ...
!> \param fft_size ...
!> \param comm ...
!> \param dh_inv ...
!> \param use_halfspace ...
!> \param cutoff ...
!> \param pgrid_guess ...
!> \param external_local_bounds ...
! **************************************************************************************************
   SUBROUTINE fft_create_grid(fft_grid, fft_size, comm, dh_inv, use_halfspace, cutoff, pgrid_guess, &
                              external_local_bounds, use_ray_distribution)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      CLASS(mp_comm_type), INTENT(IN)                    :: comm
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: dh_inv
      LOGICAL, INTENT(IN)                                :: use_halfspace
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      INTEGER, DIMENSION(2), INTENT(IN), OPTIONAL        :: pgrid_guess
      INTEGER, DIMENSION(2, 3), INTENT(IN), OPTIONAL     :: external_local_bounds
      LOGICAL, INTENT(IN), OPTIONAL                      :: use_ray_distribution

      LOGICAL(C_BOOL)                                    :: use_ray_distribution_c
      INTEGER(C_INT), DIMENSION(2), TARGET               :: pgrid_guess_c
      INTEGER(C_INT), DIMENSION(2, 3), TARGET            :: external_local_bounds_c
      TYPE(C_PTR)                                        :: pgrid_guess_ptr, external_local_bounds_ptr

      INTERFACE
         SUBROUTINE fft_create_grid_c(layout, comm, fft_size, dh_inv, use_halfspace, cutoff, &
                                      pgrid_guess, external_local_bounds, use_ray_distribution) &
            BIND(C, name="fft_create_grid_F")
            IMPORT :: C_INT, C_DOUBLE, C_PTR, C_BOOL
            TYPE(C_PTR), INTENT(INOUT) :: layout
            INTEGER(C_INT), VALUE :: comm
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            REAL(C_DOUBLE), DIMENSION(3, 3), INTENT(IN) :: dh_inv
            LOGICAL(C_BOOL), VALUE :: use_halfspace
            REAL(C_DOUBLE), VALUE :: cutoff
            TYPE(C_PTR), VALUE :: pgrid_guess
            TYPE(C_PTR), VALUE :: external_local_bounds
            LOGICAL(C_BOOL), VALUE :: use_ray_distribution
         END SUBROUTINE fft_create_grid_c
      END INTERFACE

      IF (C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("The grid layout must be unassociated before creation")

      pgrid_guess_ptr = C_NULL_PTR
      IF (PRESENT(pgrid_guess)) THEN
         pgrid_guess_c = INT(pgrid_guess, C_INT)
         pgrid_guess_ptr = C_LOC(pgrid_guess_c)
      END IF

      external_local_bounds_ptr = C_NULL_PTR
      IF (PRESENT(external_local_bounds)) THEN
         external_local_bounds_c = INT(external_local_bounds, C_INT)
         external_local_bounds_ptr = C_LOC(external_local_bounds_c)
      END IF
      use_ray_distribution_c = .FALSE.
      IF (PRESENT(use_ray_distribution)) use_ray_distribution_c = LOGICAL(use_ray_distribution, C_BOOL)

      CALL fft_create_grid_c(fft_grid%fft_grid, INT(comm%get_handle(), C_INT), INT(fft_size, C_INT), &
                             REAL(dh_inv, C_DOUBLE), LOGICAL(use_halfspace, C_BOOL), REAL(cutoff, C_DOUBLE), &
                             pgrid_guess_ptr, external_local_bounds_ptr, use_ray_distribution_c)

      IF (.NOT. C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("Grid creation failed")

   END SUBROUTINE fft_create_grid

! **************************************************************************************************
!> \brief Create and fully distribute a grid layout in one call
!> \param fft_grid ...
!> \param fft_size ...
!> \param comm ...
!> \param dh_inv ...
!> \param use_halfspace ...
!> \param spherical ...
!> \param cutoff ...
!> \param rs_dims ...
!> \param blocked ...
!> \param use_ray ...
!> \param blocked_out ...
!> \param proc_grid ...
!> \param n_gs_local ...
!> \param n_gs_global ...
!> \param n_local ...
!> \param external_local_bounds ...
!> \param ref ...
! **************************************************************************************************
   SUBROUTINE fft_grid_create_distributed(fft_grid, fft_size, comm, dh_inv, use_halfspace, spherical, &
                                          cutoff, rs_dims, blocked, use_ray, blocked_out, proc_grid, &
                                          n_gs_local, n_gs_global, n_local, &
                                          external_local_bounds, ref, fft_usage)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      CLASS(mp_comm_type), INTENT(IN)                    :: comm
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: dh_inv
      LOGICAL, INTENT(IN)                                :: use_halfspace, spherical
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      INTEGER, DIMENSION(2), INTENT(IN)                  :: rs_dims
      INTEGER, INTENT(IN)                                :: blocked
      LOGICAL, INTENT(OUT)                               :: use_ray, blocked_out
      INTEGER, DIMENSION(2), INTENT(OUT)                 :: proc_grid
      INTEGER, INTENT(OUT)                               :: n_gs_local
      INTEGER(KIND=int_8), INTENT(OUT)                   :: n_gs_global, n_local
      INTEGER, DIMENSION(2, 3), INTENT(IN), OPTIONAL     :: external_local_bounds
      TYPE(fft_grid_type), INTENT(IN), OPTIONAL          :: ref
      LOGICAL, INTENT(IN)                                :: fft_usage

      INTEGER(C_INT), DIMENSION(2), TARGET               :: rs_dims_c, proc_grid_c
      INTEGER(C_INT), DIMENSION(2, 3), TARGET            :: external_local_bounds_c
      INTEGER(C_INT)                                     :: use_ray_c, blocked_c, n_gs_local_c
      INTEGER(C_INT64_T)                                 :: n_gs_global_c, n_local_c
      TYPE(C_PTR)                                        :: external_local_bounds_ptr, ref_ptr

      INTERFACE
         SUBROUTINE fft_grid_create_distributed_c(layout, comm, fft_size, dh_inv, use_halfspace, &
               spherical, cutoff, rs_dims, external_local_bounds, blocked, ref, use_ray, &
               blocked_out, proc_grid, n_gs_local, n_gs_global, n_local, fft_usage) &
            BIND(C, name="fft_grid_create_distributed_F")
            IMPORT :: C_INT, C_INT64_T, C_DOUBLE, C_PTR, C_BOOL
            TYPE(C_PTR), INTENT(INOUT) :: layout
            INTEGER(C_INT), VALUE :: comm, blocked
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            REAL(C_DOUBLE), DIMENSION(3, 3), INTENT(IN) :: dh_inv
            LOGICAL(C_BOOL), VALUE :: use_halfspace, spherical
            REAL(C_DOUBLE), VALUE :: cutoff
            INTEGER(C_INT), DIMENSION(2), INTENT(IN) :: rs_dims
            TYPE(C_PTR), VALUE :: external_local_bounds, ref
            INTEGER(C_INT), INTENT(OUT) :: use_ray, blocked_out, n_gs_local
            INTEGER(C_INT), DIMENSION(2), INTENT(OUT) :: proc_grid
            INTEGER(C_INT64_T), INTENT(OUT) :: n_gs_global, n_local
            LOGICAL(C_BOOL), VALUE :: fft_usage
         END SUBROUTINE fft_grid_create_distributed_c
      END INTERFACE

      IF (C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("The grid layout must be unassociated before creation")

      external_local_bounds_ptr = C_NULL_PTR
      IF (PRESENT(external_local_bounds)) THEN
         external_local_bounds_c = INT(external_local_bounds, C_INT)
         external_local_bounds_ptr = C_LOC(external_local_bounds_c)
      END IF
      ref_ptr = C_NULL_PTR
      IF (PRESENT(ref)) ref_ptr = ref%fft_grid

      rs_dims_c = INT(rs_dims, C_INT)
      CALL fft_grid_create_distributed_c(fft_grid%fft_grid, INT(comm%get_handle(), C_INT), &
                                         INT(fft_size, C_INT), REAL(dh_inv, C_DOUBLE), &
                                         LOGICAL(use_halfspace, C_BOOL), LOGICAL(spherical, C_BOOL), &
                                         REAL(cutoff, C_DOUBLE), rs_dims_c, external_local_bounds_ptr, &
                                         INT(blocked, C_INT), ref_ptr, use_ray_c, blocked_c, &
                                         proc_grid_c, n_gs_local_c, n_gs_global_c, n_local_c, &
                                         LOGICAL(fft_usage, C_BOOL))

      IF (.NOT. C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("Grid creation failed")

      use_ray = (use_ray_c /= 0)
      blocked_out = (blocked_c /= 0)
      proc_grid = INT(proc_grid_c)
      n_gs_local = INT(n_gs_local_c)
      n_gs_global = INT(n_gs_global_c, KIND=int_8)
      n_local = INT(n_local_c, KIND=int_8)

   END SUBROUTINE fft_grid_create_distributed

! **************************************************************************************************
!> \brief Create a bookkeeping-only local grid layout
!> \param fft_grid ...
!> \param comm ...
!> \param npts ...
! **************************************************************************************************
   SUBROUTINE fft_grid_create_local(fft_grid, comm, npts)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      CLASS(mp_comm_type), INTENT(IN)                    :: comm
      INTEGER, DIMENSION(3), INTENT(IN)                  :: npts

      INTERFACE
         SUBROUTINE fft_grid_create_local_c(layout, comm, npts) &
            BIND(C, name="fft_grid_create_local_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), INTENT(INOUT) :: layout
            INTEGER(C_INT), VALUE :: comm
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: npts
         END SUBROUTINE fft_grid_create_local_c
      END INTERFACE

      IF (C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("The grid layout must be unassociated before creation")

      CALL fft_grid_create_local_c(fft_grid%fft_grid, INT(comm%get_handle(), C_INT), &
                                   INT(npts, C_INT))

      IF (.NOT. C_ASSOCIATED(fft_grid%fft_grid)) CPABORT("Local grid creation failed")

   END SUBROUTINE fft_grid_create_local

! **************************************************************************************************
!> \brief Create an extended (each dim +1) bookkeeping-only copy of a grid
!> \param fft_grid ...
!> \param ref ...
! **************************************************************************************************
   SUBROUTINE fft_grid_create_extended_copy(fft_grid, ref)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      TYPE(fft_grid_type), INTENT(IN)                    :: ref
      INTERFACE
         SUBROUTINE fft_grid_create_extended_copy_c(layout, reflayout) &
            BIND(C, name="fft_grid_create_extended_copy_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), INTENT(INOUT) :: layout
            TYPE(C_PTR), VALUE :: reflayout
         END SUBROUTINE fft_grid_create_extended_copy_c
      END INTERFACE
      IF (C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("The grid layout must be unassociated before creation")
      CALL fft_grid_create_extended_copy_c(fft_grid%fft_grid, ref%fft_grid)
      IF (.NOT. C_ASSOCIATED(fft_grid%fft_grid)) CPABORT("Extended grid creation failed")
   END SUBROUTINE fft_grid_create_extended_copy

! **************************************************************************************************
!> \brief Create a FFT grid layout from a reference grid layout
!> \param fft_grid ...
!> \param fft_size ...
!> \param cutoff ...
!> \param external_local_bounds ...
!> \param fft_grid_ref ...

   SUBROUTINE fft_create_grid_from_reference(fft_grid, fft_size, cutoff, external_local_bounds, fft_grid_ref, &
                                             use_ray_distribution)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      INTEGER, DIMENSION(2, 3), INTENT(IN), OPTIONAL     :: external_local_bounds
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid_ref
      LOGICAL, INTENT(IN), OPTIONAL                      :: use_ray_distribution

      LOGICAL(C_BOOL)                                    :: use_ray_distribution_c
      INTEGER(C_INT), DIMENSION(2, 3), TARGET            :: external_local_bounds_c
      TYPE(C_PTR)                                        :: external_local_bounds_ptr

      INTERFACE
         SUBROUTINE fft_create_grid_from_reference_c(layout, fft_size, cutoff, external_local_bounds, layout_ref, &
                                                     use_ray_distribution) BIND(C, name="fft_create_grid_from_reference_F")
            IMPORT :: C_INT, C_PTR, C_DOUBLE, C_BOOL
            TYPE(C_PTR), INTENT(INOUT) :: layout
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: fft_size
            REAL(C_DOUBLE), VALUE :: cutoff
            TYPE(C_PTR), VALUE :: external_local_bounds
            TYPE(C_PTR), VALUE :: layout_ref
            LOGICAL(C_BOOL), VALUE :: use_ray_distribution
         END SUBROUTINE fft_create_grid_from_reference_c
      END INTERFACE

      IF (C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("The grid layout must be unassociated before creation")
      IF (.NOT. C_ASSOCIATED(fft_grid_ref%fft_grid)) &
         CPABORT("The reference grid layout must be associated")

      external_local_bounds_ptr = C_NULL_PTR
      IF (PRESENT(external_local_bounds)) THEN
         external_local_bounds_c = INT(external_local_bounds, C_INT)
         external_local_bounds_ptr = C_LOC(external_local_bounds_c)
      END IF

      use_ray_distribution_c = .TRUE.
      IF (PRESENT(use_ray_distribution)) use_ray_distribution_c = LOGICAL(use_ray_distribution, C_BOOL)
      CALL fft_create_grid_from_reference_c(fft_grid%fft_grid, INT(fft_size, C_INT), REAL(cutoff, C_DOUBLE), &
                                            external_local_bounds_ptr, fft_grid_ref%fft_grid, use_ray_distribution_c)

      IF (.NOT. C_ASSOCIATED(fft_grid%fft_grid)) &
         CPABORT("Grid creation failed")

   END SUBROUTINE fft_create_grid_from_reference

! **************************************************************************************************
!> \brief Get the number of global points of a grid layout
!> \param fft_grid ...
!> \return ...
! **************************************************************************************************
   FUNCTION fft_grid_get_npts_global(fft_grid) RESULT(npts_global)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(3)                              :: npts_global

      INTEGER(C_INT), DIMENSION(3)                       :: npts_global_c

      INTERFACE
         SUBROUTINE fft_grid_get_npts_global_c(layout, npts_global) &
            BIND(C, name="fft_grid_get_npts_global_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*) :: npts_global
         END SUBROUTINE fft_grid_get_npts_global_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_get_npts_global_c(fft_grid%fft_grid, npts_global_c)

      npts_global = INT(npts_global_c)

   END FUNCTION fft_grid_get_npts_global

! **************************************************************************************************
!> \brief Update the cell metrics of a grid layout from the inverse cell matrix
!> \param fft_grid ...
!> \param cell_h_inv ...
! **************************************************************************************************
   SUBROUTINE fft_grid_update_cell(fft_grid, cell_h_inv)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: cell_h_inv

      INTERFACE
         SUBROUTINE fft_grid_update_cell_c(layout, dh_inv) &
            BIND(C, name="fft_grid_update_cell_F")
            IMPORT :: C_PTR, C_DOUBLE
            TYPE(C_PTR), VALUE :: layout
            REAL(C_DOUBLE), DIMENSION(*) :: dh_inv
         END SUBROUTINE fft_grid_update_cell_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_update_cell_c(fft_grid%fft_grid, cell_h_inv)

   END SUBROUTINE fft_grid_update_cell

! **************************************************************************************************
!> \brief Set the cell metrics directly from the cell matrix and its inverse
!> \param fft_grid ...
!> \param cell_hmat ...
!> \param cell_h_inv ...
!> \param cell_deth ...
! **************************************************************************************************
   SUBROUTINE fft_grid_set_cell_info(fft_grid, cell_hmat, cell_h_inv, cell_deth)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: cell_hmat, cell_h_inv
      REAL(KIND=dp), INTENT(IN)                          :: cell_deth

      INTERFACE
         SUBROUTINE fft_grid_set_cell_info_c(layout, hmat, h_inv, cell_deth) &
            BIND(C, name="fft_grid_set_cell_info_F")
            IMPORT :: C_PTR, C_DOUBLE
            TYPE(C_PTR), VALUE :: layout
            REAL(C_DOUBLE), DIMENSION(3, 3), INTENT(IN) :: hmat, h_inv
            REAL(C_DOUBLE), VALUE :: cell_deth
         END SUBROUTINE fft_grid_set_cell_info_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_set_cell_info_c(fft_grid%fft_grid, REAL(cell_hmat, C_DOUBLE), &
                                    REAL(cell_h_inv, C_DOUBLE), REAL(cell_deth, C_DOUBLE))

   END SUBROUTINE fft_grid_set_cell_info

! **************************************************************************************************
!> \brief Get cell metrics in the Fortran (column-major) convention
!> \param fft_grid ...
!> \param volume ...
!> \param dvolume ...
!> \param dr ...
!> \param dh ...
!> \param dh_inv ...
!> \param orthorhombic ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_cell_info(fft_grid, volume, dvolume, dr, dh, dh_inv, orthorhombic)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), INTENT(OUT)                         :: volume, dvolume
      REAL(KIND=dp), DIMENSION(3), INTENT(OUT)           :: dr
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: dh, dh_inv
      LOGICAL, INTENT(OUT)                               :: orthorhombic

      INTEGER(C_INT)                                     :: ortho

      INTERFACE
         SUBROUTINE fft_grid_get_cell_info_c(layout, volume, dvolume, dr, dh, dh_inv, ortho) &
            BIND(C, name="fft_grid_get_cell_info_F")
            IMPORT :: C_PTR, C_DOUBLE, C_INT
            TYPE(C_PTR), VALUE :: layout
            REAL(C_DOUBLE), INTENT(OUT) :: volume, dvolume
            REAL(C_DOUBLE), DIMENSION(*) :: dr, dh, dh_inv
            INTEGER(C_INT), INTENT(OUT) :: ortho
         END SUBROUTINE fft_grid_get_cell_info_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_get_cell_info_c(fft_grid%fft_grid, volume, dvolume, dr, dh, dh_inv, ortho)

      orthorhombic = (ortho /= 0)

   END SUBROUTINE fft_grid_get_cell_info

! **************************************************************************************************
!> \brief Read the global bookkeeping of a grid layout in one go
!> \param fft_grid ...
!> \param npts ...
!> \param npts_gspace ...
!> \param use_halfspace ...
!> \param spherical ...
!> \param cutoff ...
!> \param proc_grid ...
!> \param ray_distribution ...
!> \param ngpts_cut_local ...
!> \param have_g0 ...
!> \param first_gne0 ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_info(fft_grid, npts, npts_gspace, use_halfspace, spherical, cutoff, &
                                proc_grid, ray_distribution, ngpts_cut_local, have_g0, first_gne0)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(3), INTENT(OUT)                 :: npts, npts_gspace
      LOGICAL, INTENT(OUT)                               :: use_halfspace, spherical, ray_distribution, have_g0
      REAL(KIND=dp), INTENT(OUT)                         :: cutoff
      INTEGER, DIMENSION(2), INTENT(OUT)                 :: proc_grid
      INTEGER, INTENT(OUT)                               :: ngpts_cut_local, first_gne0

      INTEGER(C_INT), DIMENSION(3)                       :: npts_c, npts_gspace_c
      INTEGER(C_INT)                                     :: half, sph, ray, hg, fg, nc
      INTEGER(C_INT), DIMENSION(2)                       :: pgrid

      INTERFACE
         SUBROUTINE fft_grid_get_info_c(layout, npts, npts_gspace, half, sph, cutoff, pgrid, &
                                        ray, nc, hg, fg) &
            BIND(C, name="fft_grid_get_info_F")
            IMPORT :: C_PTR, C_INT, C_DOUBLE
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*) :: npts, npts_gspace, pgrid
            INTEGER(C_INT) :: half, sph, ray, nc, hg, fg
            REAL(C_DOUBLE) :: cutoff
         END SUBROUTINE fft_grid_get_info_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_get_info_c(fft_grid%fft_grid, npts_c, npts_gspace_c, half, sph, cutoff, &
                               pgrid, ray, nc, hg, fg)

      npts = INT(npts_c)
      npts_gspace = INT(npts_gspace_c)
      proc_grid = INT(pgrid)
      use_halfspace = (half /= 0)
      spherical = (sph /= 0)
      ray_distribution = (ray /= 0)
      ngpts_cut_local = INT(nc)
      have_g0 = (hg /= 0)
      first_gne0 = INT(fg)

   END SUBROUTINE fft_grid_get_info

   INTEGER FUNCTION fft_grid_get_grid_span(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, DIMENSION(3) :: npts, npts_g
      INTEGER, DIMENSION(2) :: pgrid
      INTEGER :: fg, ngl
      LOGICAL :: half, sph, ray, hg
      REAL(KIND=dp) :: cut
      CALL fft_grid_get_info(fft_grid, npts, npts_g, half, sph, cut, pgrid, ray, ngl, hg, fg)
      res = MERGE(211, 212, half)
   END FUNCTION fft_grid_get_grid_span

   LOGICAL FUNCTION fft_grid_get_spherical(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, DIMENSION(3) :: npts, npts_g
      INTEGER, DIMENSION(2) :: pgrid
      INTEGER :: fg, ngl
      LOGICAL :: half, ray, hg
      REAL(KIND=dp) :: cut
      CALL fft_grid_get_info(fft_grid, npts, npts_g, half, res, cut, pgrid, ray, ngl, hg, fg)
   END FUNCTION fft_grid_get_spherical

   REAL(KIND=dp) FUNCTION fft_grid_get_cutoff(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, DIMENSION(3) :: npts, npts_g
      INTEGER, DIMENSION(2) :: pgrid
      INTEGER :: fg, ngl
      LOGICAL :: half, sph, ray, hg
      CALL fft_grid_get_info(fft_grid, npts, npts_g, half, sph, res, pgrid, ray, ngl, hg, fg)
   END FUNCTION fft_grid_get_cutoff

   REAL(KIND=dp) FUNCTION fft_grid_get_volume(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: dv, dr(3), dh(3, 3), dhi(3, 3); LOGICAL :: o
      CALL fft_grid_get_cell_info(fft_grid, res, dv, dr, dh, dhi, o)
   END FUNCTION fft_grid_get_volume
   REAL(KIND=dp) FUNCTION fft_grid_get_dvolume(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: v, dr(3), dh(3, 3), dhi(3, 3); LOGICAL :: o
      CALL fft_grid_get_cell_info(fft_grid, v, res, dr, dh, dhi, o)
   END FUNCTION fft_grid_get_dvolume
   FUNCTION fft_grid_get_dr(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: res(3), v, dv, dh(3, 3), dhi(3, 3); LOGICAL :: o
      CALL fft_grid_get_cell_info(fft_grid, v, dv, res, dh, dhi, o)
   END FUNCTION fft_grid_get_dr
   REAL(KIND=dp) FUNCTION fft_grid_get_dr_i(fft_grid, i) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, INTENT(IN) :: i
      REAL(KIND=dp) :: r(3)
      r = fft_grid_get_dr(fft_grid); res = r(i)
   END FUNCTION fft_grid_get_dr_i
   FUNCTION fft_grid_get_dh(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: res(3, 3), v, dv, dr(3), dhi(3, 3); LOGICAL :: o
      CALL fft_grid_get_cell_info(fft_grid, v, dv, dr, res, dhi, o)
   END FUNCTION fft_grid_get_dh
   REAL(KIND=dp) FUNCTION fft_grid_get_dh_ij(fft_grid, i, j) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, INTENT(IN) :: i, j
      REAL(KIND=dp) :: m(3, 3)
      m = fft_grid_get_dh(fft_grid); res = m(i, j)
   END FUNCTION fft_grid_get_dh_ij

   FUNCTION fft_grid_get_dh_col(fft_grid, i) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, INTENT(IN) :: i
      REAL(KIND=dp) :: res(3), m(3, 3)
      m = fft_grid_get_dh(fft_grid); res = m(:, i)
   END FUNCTION fft_grid_get_dh_col
   FUNCTION fft_grid_get_dh_inv(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: res(3, 3), v, dv, dr(3), dh(3, 3); LOGICAL :: o
      CALL fft_grid_get_cell_info(fft_grid, v, dv, dr, dh, res, o)
   END FUNCTION fft_grid_get_dh_inv
   REAL(KIND=dp) FUNCTION fft_grid_get_dh_inv_ij(fft_grid, i, j) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER, INTENT(IN) :: i, j
      REAL(KIND=dp) :: m(3, 3)
      m = fft_grid_get_dh_inv(fft_grid); res = m(i, j)
   END FUNCTION fft_grid_get_dh_inv_ij
   LOGICAL FUNCTION fft_grid_get_orthorhombic(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      REAL(KIND=dp) :: v, dv, dr(3), dh(3, 3), dhi(3, 3)
      CALL fft_grid_get_cell_info(fft_grid, v, dv, dr, dh, dhi, res)
   END FUNCTION fft_grid_get_orthorhombic

! **************************************************************************************************
!> \brief Materialize the C-owned g-space arrays and return pointers to them
!> \param fft_grid ...
!> \param g ...
!> \param gsq ...
!> \param g_hat ...
!> \param ng ...
! **************************************************************************************************
   SUBROUTINE fft_grid_materialize_g_arrays(fft_grid, g, gsq, g_hat)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: g
      REAL(KIND=dp), DIMENSION(:), POINTER               :: gsq
      INTEGER, DIMENSION(:, :), POINTER                  :: g_hat

      INTEGER(C_INT)                                     :: ng
      TYPE(C_PTR)                                        :: g_ptr, gsq_ptr, g_hat_ptr

      INTERFACE
         SUBROUTINE fft_grid_materialize_g_arrays_c(layout, g, gsq, ghat, ng) &
            BIND(C, name="fft_grid_materialize_g_arrays_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            TYPE(C_PTR) :: g, gsq, ghat
            INTEGER(C_INT) :: ng
         END SUBROUTINE fft_grid_materialize_g_arrays_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_materialize_g_arrays_c(fft_grid%fft_grid, g_ptr, gsq_ptr, g_hat_ptr, ng)

      CALL c_f_pointer(g_ptr, g, [3, INT(ng)])
      CALL c_f_pointer(gsq_ptr, gsq, [INT(ng)])
      CALL c_f_pointer(g_hat_ptr, g_hat, [3, INT(ng)])

   END SUBROUTINE fft_grid_materialize_g_arrays

! **************************************************************************************************
!> \brief Update the cell and recompute the C-owned g-space arrays in place
!> \param fft_grid ...
!> \param cell_h_inv ...
! **************************************************************************************************
   SUBROUTINE fft_grid_change_cell(fft_grid, cell_h_inv, g, gsq, g_hat)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: cell_h_inv
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: g
      REAL(KIND=dp), DIMENSION(:), POINTER               :: gsq
      INTEGER, DIMENSION(:, :), POINTER                  :: g_hat

      INTEGER(C_INT)                                     :: ng
      TYPE(C_PTR)                                        :: g_ptr, gsq_ptr, g_hat_ptr

      INTERFACE
         SUBROUTINE fft_grid_change_cell_c(layout, dh_inv, g, gsq, ghat, ng) &
            BIND(C, name="fft_grid_change_cell_F")
            IMPORT :: C_PTR, C_DOUBLE, C_INT
            TYPE(C_PTR), VALUE :: layout
            REAL(C_DOUBLE), DIMENSION(*) :: dh_inv
            TYPE(C_PTR) :: g, gsq, ghat
            INTEGER(C_INT) :: ng
         END SUBROUTINE fft_grid_change_cell_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_change_cell_c(fft_grid%fft_grid, cell_h_inv, g_ptr, gsq_ptr, g_hat_ptr, ng)

      CALL c_f_pointer(g_ptr, g, [3, INT(ng)])
      CALL c_f_pointer(gsq_ptr, gsq, [INT(ng)])
      CALL c_f_pointer(g_hat_ptr, g_hat, [3, INT(ng)])

   END SUBROUTINE fft_grid_change_cell

! **************************************************************************************************
!> \brief Get the cartesian communicator of a grid layout
!> \param fft_grid ...
!> \param comm ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_comm(fft_grid, comm)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      CLASS(mp_comm_type)                                :: comm

      INTEGER(C_INT)                                     :: comm_handle
      TYPE(mp_comm_type)                                 :: my_comm

      INTERFACE
         SUBROUTINE fft_grid_get_comm_c(layout, comm) &
            BIND(C, name="fft_grid_get_comm_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), INTENT(OUT) :: comm
         END SUBROUTINE fft_grid_get_comm_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_get_comm_c(fft_grid%fft_grid, comm_handle)

      CALL my_comm%set_handle(INT(comm_handle), 2)
      CALL comm%from_dup(my_comm)

   END SUBROUTINE fft_grid_get_comm

! **************************************************************************************************
!> \brief Get the process-to-local-bounds mapping in real space
!> \param fft_grid ...
!> \param proc2local_rs ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_proc2local_rs(fft_grid, proc2local_rs)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :, 0:), INTENT(OUT)          :: proc2local_rs

      INTEGER(C_INT), DIMENSION(:), TARGET, ALLOCATABLE  :: proc2local_rs_c

      INTERFACE
         SUBROUTINE fft_grid_get_proc2local_rs_c(layout, proc2local_rs) &
            BIND(C, name="fft_grid_get_proc2local_rs_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout
            TYPE(C_PTR), VALUE :: proc2local_rs
         END SUBROUTINE fft_grid_get_proc2local_rs_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      ALLOCATE (proc2local_rs_c(0:SIZE(proc2local_rs) - 1))
      CALL fft_grid_get_proc2local_rs_c(fft_grid%fft_grid, C_LOC(proc2local_rs_c))
      CALL fft_grid_copy_proc2local(proc2local_rs, proc2local_rs_c)
      DEALLOCATE (proc2local_rs_c)

   END SUBROUTINE fft_grid_get_proc2local_rs

! **************************************************************************************************
!> \brief Get the process-to-local-bounds mapping in mixed space
!> \param fft_grid ...
!> \param proc2local_ms ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_proc2local_ms(fft_grid, proc2local_ms)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :, 0:), INTENT(OUT)          :: proc2local_ms

      INTEGER(C_INT), DIMENSION(:), TARGET, ALLOCATABLE  :: proc2local_ms_c

      INTERFACE
         SUBROUTINE fft_grid_get_proc2local_ms_c(layout, proc2local_ms) &
            BIND(C, name="fft_grid_get_proc2local_ms_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout
            TYPE(C_PTR), VALUE :: proc2local_ms
         END SUBROUTINE fft_grid_get_proc2local_ms_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      ALLOCATE (proc2local_ms_c(0:SIZE(proc2local_ms) - 1))
      CALL fft_grid_get_proc2local_ms_c(fft_grid%fft_grid, C_LOC(proc2local_ms_c))
      CALL fft_grid_copy_proc2local(proc2local_ms, proc2local_ms_c)
      DEALLOCATE (proc2local_ms_c)

   END SUBROUTINE fft_grid_get_proc2local_ms

! **************************************************************************************************
!> \brief Get the process-to-local-bounds mapping in reciprocal space
!> \param fft_grid ...
!> \param proc2local_gs ...
! **************************************************************************************************
   SUBROUTINE fft_grid_get_proc2local_gs(fft_grid, proc2local_gs)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :, 0:), INTENT(OUT)          :: proc2local_gs

      INTEGER(C_INT), DIMENSION(:), TARGET, ALLOCATABLE  :: proc2local_gs_c

      INTERFACE
         SUBROUTINE fft_grid_get_proc2local_gs_c(layout, proc2local_gs) &
            BIND(C, name="fft_grid_get_proc2local_gs_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout
            TYPE(C_PTR), VALUE :: proc2local_gs
         END SUBROUTINE fft_grid_get_proc2local_gs_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      ALLOCATE (proc2local_gs_c(0:SIZE(proc2local_gs) - 1))
      CALL fft_grid_get_proc2local_gs_c(fft_grid%fft_grid, C_LOC(proc2local_gs_c))
      CALL fft_grid_copy_proc2local(proc2local_gs, proc2local_gs_c)
      DEALLOCATE (proc2local_gs_c)

   END SUBROUTINE fft_grid_get_proc2local_gs

! **************************************************************************************************
!> \brief Fetch the number of yz rays per process from the FFT grid layout.
!> \param fft_grid ...
!> \param nyzray ...
!> \return whether the layout provides a ray distribution
! **************************************************************************************************
   LOGICAL FUNCTION fft_grid_get_rays_per_process(fft_grid, nyzray) RESULT(available)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(0:), INTENT(OUT)                :: nyzray

      INTEGER(C_INT)                                     :: status
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: nyzray_c

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_get_rays_per_process_c(layout, rays) &
            BIND(C, name="fft_grid_get_rays_per_process_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: rays
         END FUNCTION fft_grid_get_rays_per_process_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      ALLOCATE (nyzray_c(0:SIZE(nyzray) - 1))
      status = fft_grid_get_rays_per_process_c(fft_grid%fft_grid, nyzray_c)
      available = status /= 0
      IF (available) nyzray = INT(nyzray_c)
      DEALLOCATE (nyzray_c)

   END FUNCTION fft_grid_get_rays_per_process

! **************************************************************************************************
!> \brief Choose the Cartesian process grid used for a global grid.
!> \param fft_size ...
!> \param number_of_processes ...
!> \param proc_grid ...
!> \param pgrid_guess ...
! **************************************************************************************************
   SUBROUTINE fft_choose_proc_grid(fft_size, number_of_processes, proc_grid, pgrid_guess)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: fft_size
      INTEGER, INTENT(IN)                                :: number_of_processes
      INTEGER, DIMENSION(2), INTENT(OUT)                 :: proc_grid
      INTEGER, DIMENSION(2), INTENT(IN), OPTIONAL        :: pgrid_guess

      INTEGER(C_INT), DIMENSION(2), TARGET               :: pgrid_guess_c
      INTEGER(C_INT), DIMENSION(2)                       :: proc_grid_c
      TYPE(C_PTR)                                        :: pgrid_guess_ptr

      INTERFACE
         SUBROUTINE fft_choose_proc_grid_c(npts_global, nprocs, pgrid_guess, proc_grid) &
            BIND(C, name="fft_choose_proc_grid_F")
            IMPORT :: C_INT, C_PTR
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: npts_global
            INTEGER(C_INT), VALUE :: nprocs
            TYPE(C_PTR), VALUE :: pgrid_guess
            INTEGER(C_INT), DIMENSION(2), INTENT(OUT) :: proc_grid
         END SUBROUTINE fft_choose_proc_grid_c
      END INTERFACE

      pgrid_guess_ptr = C_NULL_PTR
      IF (PRESENT(pgrid_guess)) THEN
         pgrid_guess_c = INT(pgrid_guess, C_INT)
         pgrid_guess_ptr = C_LOC(pgrid_guess_c)
      END IF
      CALL fft_choose_proc_grid_c(INT(fft_size, C_INT), INT(number_of_processes, C_INT), &
                                  pgrid_guess_ptr, proc_grid_c)
      proc_grid = INT(proc_grid_c)
   END SUBROUTINE fft_choose_proc_grid

! **************************************************************************************************
!> \brief Fetch the process grid of a layout.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_proc_grid(fft_grid, proc_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(2), INTENT(OUT)                 :: proc_grid

      INTEGER(C_INT), DIMENSION(2)                       :: proc_grid_c

      INTERFACE
         SUBROUTINE fft_grid_get_proc_grid_c(layout, pgrid) &
            BIND(C, name="fft_grid_get_proc_grid_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(2), INTENT(OUT) :: pgrid
         END SUBROUTINE fft_grid_get_proc_grid_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_grid_get_proc_grid_c(fft_grid%fft_grid, proc_grid_c)
      proc_grid = INT(proc_grid_c)
   END SUBROUTINE fft_grid_get_proc_grid

! **************************************************************************************************
!> \brief Query whether a layout is ray-distributed.
! **************************************************************************************************
   LOGICAL FUNCTION fft_grid_is_ray_distributed(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTEGER(C_INT)                                     :: status

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_is_ray_distributed_c(layout) &
            BIND(C, name="fft_grid_is_ray_distributed_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_is_ray_distributed_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      status = fft_grid_is_ray_distributed_c(fft_grid%fft_grid)
      fft_grid_is_ray_distributed = status /= 0
   END FUNCTION fft_grid_is_ray_distributed

   INTEGER FUNCTION fft_grid_get_num_pe(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_get_num_pe_c(layout) &
            BIND(C, name="fft_grid_get_num_pe_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_get_num_pe_c
      END INTERFACE
      res = INT(fft_grid_get_num_pe_c(fft_grid%fft_grid))
   END FUNCTION fft_grid_get_num_pe

   LOGICAL FUNCTION fft_grid_has_z0_halfplane(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      INTEGER(C_INT) :: status
      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_has_z0_halfplane_c(layout) &
            BIND(C, name="fft_grid_has_z0_halfplane_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_has_z0_halfplane_c
      END INTERFACE
      status = fft_grid_has_z0_halfplane_c(fft_grid%fft_grid)
      res = status /= 0
   END FUNCTION fft_grid_has_z0_halfplane

   LOGICAL FUNCTION fft_grid_is_blocked_state(fft_grid) RESULT(res)
      TYPE(fft_grid_type), INTENT(IN) :: fft_grid
      res = (.NOT. fft_grid_is_ray_distributed(fft_grid)) .AND. (fft_grid_get_num_pe(fft_grid) > 1)
   END FUNCTION fft_grid_is_blocked_state

! **************************************************************************************************
!> \brief Maximum number of rays per process in the finalized C layout.
! **************************************************************************************************
   INTEGER FUNCTION fft_grid_get_yzp_max(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_get_yzp_max_c(layout) &
            BIND(C, name="fft_grid_get_yzp_max_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_get_yzp_max_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      fft_grid_get_yzp_max = INT(fft_grid_get_yzp_max_c(fft_grid%fft_grid))
   END FUNCTION fft_grid_get_yzp_max

! **************************************************************************************************
!> \brief Fetch the finalized yz-ray mapping in the pw_grid yzp convention.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_yzp(fft_grid, yzp)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, ALLOCATABLE, DIMENSION(:, :, :), INTENT(OUT) :: yzp

      INTEGER                                            :: i, j, k, nproc
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:), TARGET  :: yzp_c
      TYPE(mp_comm_type)                                 :: comm

      INTERFACE
         SUBROUTINE fft_grid_get_yzp_c(layout, yz) &
            BIND(C, name="fft_grid_get_yzp_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: yz
         END SUBROUTINE fft_grid_get_yzp_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_grid_get_comm(fft_grid, comm)
      nproc = comm%num_pe
      CALL comm%free()
      ALLOCATE (yzp(2, fft_grid_get_yzp_max(fft_grid), 0:nproc - 1))
      ALLOCATE (yzp_c(0:2*SIZE(yzp) - 1))
      CALL fft_grid_get_yzp_c(fft_grid%fft_grid, yzp_c)
      k = 0
      DO i = 0, nproc - 1
         DO j = 1, SIZE(yzp, 2)
            yzp(1, j, i) = INT(yzp_c(k)); k = k + 1
            yzp(2, j, i) = INT(yzp_c(k)); k = k + 1
         END DO
      END DO
      DEALLOCATE (yzp_c)
   END SUBROUTINE fft_grid_get_yzp

! **************************************************************************************************
!> \brief Number of local g vectors in the C layout.
! **************************************************************************************************
   INTEGER FUNCTION fft_grid_get_npts_gs_local(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_get_npts_gs_local_c(layout) &
            BIND(C, name="fft_grid_get_npts_gs_local_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_get_npts_gs_local_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      fft_grid_get_npts_gs_local = INT(fft_grid_get_npts_gs_local_c(fft_grid%fft_grid))
   END FUNCTION fft_grid_get_npts_gs_local

! **************************************************************************************************
!> \brief Fetch the local g-vector indices from the C layout.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_index_to_g(fft_grid, index_to_g)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, ALLOCATABLE, DIMENSION(:, :), INTENT(OUT) :: index_to_g

      INTEGER                                            :: i
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:), TARGET  :: idx_c

      INTERFACE
         SUBROUTINE fft_grid_get_index_to_g_c(layout, idx) &
            BIND(C, name="fft_grid_get_index_to_g_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: idx
         END SUBROUTINE fft_grid_get_index_to_g_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      ALLOCATE (index_to_g(3, fft_grid_get_npts_gs_local(fft_grid)))
      ALLOCATE (idx_c(0:3*SIZE(index_to_g, 2) - 1))
      CALL fft_grid_get_index_to_g_c(fft_grid%fft_grid, idx_c)
      DO i = 1, SIZE(index_to_g, 2)
         index_to_g(1, i) = INT(idx_c(3*(i - 1)))
         index_to_g(2, i) = INT(idx_c(3*(i - 1) + 1))
         index_to_g(3, i) = INT(idx_c(3*(i - 1) + 2))
      END DO
      DEALLOCATE (idx_c)
   END SUBROUTINE fft_grid_get_index_to_g

! **************************************************************************************************
!> \brief Fetch the FFT-space index map for local g vectors.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_index_to_fft(fft_grid, g_hat, index_to_fft)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :), INTENT(IN), TARGET       :: g_hat
      INTEGER, ALLOCATABLE, DIMENSION(:, :), INTENT(OUT) :: index_to_fft

      INTEGER                                            :: i, nlocal
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:), TARGET  :: g_c, idx_c

      INTERFACE
         SUBROUTINE fft_grid_get_index_to_fft_c(layout, g_hat, idx) &
            BIND(C, name="fft_grid_get_index_to_fft_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(IN) :: g_hat
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: idx
         END SUBROUTINE fft_grid_get_index_to_fft_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      nlocal = fft_grid_get_npts_gs_local(fft_grid)
      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(g_hat, 2) == nlocal)
      ALLOCATE (index_to_fft(2, nlocal))
      ALLOCATE (g_c(0:3*nlocal - 1), idx_c(0:2*nlocal - 1))
      DO i = 1, nlocal
         g_c(3*(i - 1)) = INT(g_hat(1, i))
         g_c(3*(i - 1) + 1) = INT(g_hat(2, i))
         g_c(3*(i - 1) + 2) = INT(g_hat(3, i))
      END DO
      CALL fft_grid_get_index_to_fft_c(fft_grid%fft_grid, g_c, idx_c)
      DO i = 1, nlocal
         index_to_fft(1, i) = INT(idx_c(2*(i - 1)))
         index_to_fft(2, i) = INT(idx_c(2*(i - 1) + 1))
      END DO
      DEALLOCATE (g_c, idx_c)
   END SUBROUTINE fft_grid_get_index_to_fft

! **************************************************************************************************
!> \brief Fetch the local index mapping to a reference grid.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_local_index_to_ref_grid(fft_grid, ref_grid, g_hat, ref_g_hat, index_to_ref)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid
      TYPE(fft_grid_type), INTENT(IN)                    :: ref_grid
      INTEGER, DIMENSION(:, :), INTENT(IN)               :: g_hat, ref_g_hat
      INTEGER, ALLOCATABLE, DIMENSION(:), INTENT(OUT)    :: index_to_ref

      INTEGER                                            :: i, nlocal, nref, nmap
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:), TARGET  :: g_c, ref_g_c, idx_c

      INTERFACE
         SUBROUTINE fft_grid_get_local_index_to_ref_grid_c(layout, ref, g_hat, ref_g_hat, idx) &
            BIND(C, name="fft_grid_get_local_index_to_ref_grid_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout, ref
            INTEGER(C_INT), DIMENSION(*), INTENT(IN) :: g_hat, ref_g_hat
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: idx
         END SUBROUTINE fft_grid_get_local_index_to_ref_grid_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CPASSERT(C_ASSOCIATED(ref_grid%fft_grid))
      nlocal = fft_grid_get_npts_gs_local(fft_grid)
      nref = fft_grid_get_npts_gs_local(ref_grid)
      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(g_hat, 2) == nlocal)
      CPASSERT(SIZE(ref_g_hat, 1) == 3)
      CPASSERT(SIZE(ref_g_hat, 2) == nref)
      nmap = MIN(nlocal, nref)
      ALLOCATE (index_to_ref(nmap))
      ALLOCATE (g_c(0:3*nlocal - 1), ref_g_c(0:3*nref - 1), idx_c(0:nmap - 1))
      DO i = 1, nlocal
         g_c(3*(i - 1)) = INT(g_hat(1, i))
         g_c(3*(i - 1) + 1) = INT(g_hat(2, i))
         g_c(3*(i - 1) + 2) = INT(g_hat(3, i))
      END DO
      DO i = 1, nref
         ref_g_c(3*(i - 1)) = INT(ref_g_hat(1, i))
         ref_g_c(3*(i - 1) + 1) = INT(ref_g_hat(2, i))
         ref_g_c(3*(i - 1) + 2) = INT(ref_g_hat(3, i))
      END DO
      IF (nlocal <= nref) THEN
         CALL fft_grid_get_local_index_to_ref_grid_c(fft_grid%fft_grid, ref_grid%fft_grid, &
                                                     g_c, ref_g_c, idx_c)
      ELSE
         CALL fft_grid_get_local_index_to_ref_grid_c(ref_grid%fft_grid, fft_grid%fft_grid, &
                                                     ref_g_c, g_c, idx_c)
      END IF
      DO i = 1, nmap
         index_to_ref(i) = INT(idx_c(i - 1))
      END DO
      DEALLOCATE (g_c, ref_g_c, idx_c)
   END SUBROUTINE fft_grid_get_local_index_to_ref_grid

! **************************************************************************************************
!> \brief Fetch the local squared g-vector lengths from the C layout.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_gsquared(fft_grid, gsquared)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:), INTENT(OUT) :: gsquared

      INTEGER                                            :: i
      REAL(C_DOUBLE), ALLOCATABLE, DIMENSION(:), TARGET  :: gsq_c

      INTERFACE
         SUBROUTINE fft_grid_get_gsquared_c(layout, gsq) &
            BIND(C, name="fft_grid_get_gsquared_F")
            IMPORT :: C_PTR, C_DOUBLE
            TYPE(C_PTR), VALUE :: layout
            REAL(C_DOUBLE), DIMENSION(*), INTENT(OUT) :: gsq
         END SUBROUTINE fft_grid_get_gsquared_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      ALLOCATE (gsquared(fft_grid_get_npts_gs_local(fft_grid)))
      ALLOCATE (gsq_c(0:SIZE(gsquared) - 1))
      CALL fft_grid_get_gsquared_c(fft_grid%fft_grid, gsq_c)
      DO i = 1, SIZE(gsquared)
         gsquared(i) = REAL(gsq_c(i - 1), KIND=dp)
      END DO
      DEALLOCATE (gsq_c)
   END SUBROUTINE fft_grid_get_gsquared

! **************************************************************************************************
!> \brief Fill the shifted integer g-vector indices (3, n) from the C layout.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_g_hat(fft_grid, g_hat)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :), INTENT(INOUT), TARGET    :: g_hat

      INTEGER                                            :: nlocal
      INTERFACE
         SUBROUTINE fft_grid_get_g_hat_c(layout, gh) BIND(C, name="fft_grid_get_g_hat_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout, gh
         END SUBROUTINE fft_grid_get_g_hat_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      nlocal = fft_grid_get_npts_gs_local(fft_grid)
      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(g_hat, 2) == nlocal)
      CALL fft_grid_get_g_hat_c(fft_grid%fft_grid, C_LOC(g_hat))
   END SUBROUTINE fft_grid_get_g_hat

! **************************************************************************************************
!> \brief Compute Cartesian g-vectors (and optionally |g|^2) from shifted indices.
! **************************************************************************************************
   SUBROUTINE fft_grid_compute_g_vectors(g_hat, h_inv, g, gsquared)
      INTEGER, DIMENSION(:, :), INTENT(IN), TARGET       :: g_hat
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN), TARGET :: h_inv
      REAL(KIND=dp), DIMENSION(:, :), INTENT(OUT), TARGET :: g
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT), OPTIONAL, TARGET :: gsquared

      INTEGER                                            :: ng
      TYPE(C_PTR)                                        :: gsq_ptr
      INTERFACE
         SUBROUTINE fft_grid_compute_g_vectors_c(gh, ng, hinv, gout, gsqout) &
            BIND(C, name="fft_grid_compute_g_vectors_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: gh, hinv, gout, gsqout
            INTEGER(C_INT), VALUE :: ng
         END SUBROUTINE fft_grid_compute_g_vectors_c
      END INTERFACE

      ng = SIZE(g_hat, 2)
      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(g, 1) == 3)
      CPASSERT(SIZE(g, 2) == ng)
      gsq_ptr = C_NULL_PTR
      IF (PRESENT(gsquared)) THEN
         CPASSERT(SIZE(gsquared) == ng)
         gsq_ptr = C_LOC(gsquared)
      END IF
      CALL fft_grid_compute_g_vectors_c(C_LOC(g_hat), INT(ng, C_INT), C_LOC(h_inv), &
                                        C_LOC(g), gsq_ptr)
   END SUBROUTINE fft_grid_compute_g_vectors

! **************************************************************************************************
!> \brief Compute the local g_hatmap (non-distributed) from shifted indices.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_local_ghatmap(npts, g_hat, nmaps, ghatmap)
      INTEGER, DIMENSION(3), INTENT(IN), TARGET          :: npts
      INTEGER, DIMENSION(:, :), INTENT(IN), TARGET       :: g_hat
      INTEGER, INTENT(IN)                                :: nmaps
      INTEGER, DIMENSION(:, :), INTENT(INOUT), TARGET    :: ghatmap

      INTERFACE
         SUBROUTINE fft_grid_get_local_ghatmap_c(gh, ng, nmaps, npts, ghm) &
            BIND(C, name="fft_grid_get_local_ghatmap_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: gh, npts, ghm
            INTEGER(C_INT), VALUE :: ng, nmaps
         END SUBROUTINE fft_grid_get_local_ghatmap_c
      END INTERFACE

      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(ghatmap, 1) == SIZE(g_hat, 2))
      CPASSERT(SIZE(ghatmap, 2) == nmaps)
      CALL fft_grid_get_local_ghatmap_c(C_LOC(g_hat), INT(SIZE(g_hat, 2), C_INT), &
                                        INT(nmaps, C_INT), C_LOC(npts), C_LOC(ghatmap))
   END SUBROUTINE fft_grid_get_local_ghatmap

! **************************************************************************************************
!> \brief Performs a complex-to-complex 3D FFT using a prepared grid layout.
! **************************************************************************************************
   SUBROUTINE fft_3d_fw_with_layout(grid_rs, grid_gs, fft_grid)
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(IN), TARGET  :: grid_rs
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET :: grid_gs
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         SUBROUTINE fft_3d_fw_with_layout_c(grid_rs, grid_gs, layout) &
            BIND(C, name="fft_3d_fw_with_layout")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: grid_rs, grid_gs, layout
         END SUBROUTINE fft_3d_fw_with_layout_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_3d_fw_with_layout_c(C_LOC(grid_rs), C_LOC(grid_gs), fft_grid%fft_grid)
   END SUBROUTINE fft_3d_fw_with_layout

! **************************************************************************************************
!> \brief Performs a real-to-complex 3D FFT using a prepared grid layout.
! **************************************************************************************************
   SUBROUTINE fft_3d_fw_r2c_with_layout(grid_rs, grid_gs, fft_grid)
      REAL(KIND=dp), DIMENSION(*), INTENT(IN), TARGET     :: grid_rs
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET :: grid_gs
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         SUBROUTINE fft_3d_fw_r2c_with_layout_c(grid_rs, grid_gs, layout) &
            BIND(C, name="fft_3d_fw_r2c_with_layout")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: grid_rs, grid_gs, layout
         END SUBROUTINE fft_3d_fw_r2c_with_layout_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_3d_fw_r2c_with_layout_c(C_LOC(grid_rs), C_LOC(grid_gs), fft_grid%fft_grid)
   END SUBROUTINE fft_3d_fw_r2c_with_layout

! **************************************************************************************************
!> \brief Performs a complex-to-complex inverse 3D FFT using a prepared grid layout.
! **************************************************************************************************
   SUBROUTINE fft_3d_bw_with_layout(grid_gs, grid_rs, fft_grid)
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(IN), TARGET  :: grid_gs
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET :: grid_rs
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         SUBROUTINE fft_3d_bw_with_layout_c(grid_gs, grid_rs, layout) &
            BIND(C, name="fft_3d_bw_with_layout")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: grid_gs, grid_rs, layout
         END SUBROUTINE fft_3d_bw_with_layout_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_3d_bw_with_layout_c(C_LOC(grid_gs), C_LOC(grid_rs), fft_grid%fft_grid)
   END SUBROUTINE fft_3d_bw_with_layout

! **************************************************************************************************
!> \brief Performs a complex-to-real inverse 3D FFT using a prepared grid layout.
! **************************************************************************************************
   SUBROUTINE fft_3d_bw_c2r_with_layout(grid_gs, grid_rs, fft_grid)
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(IN), TARGET :: grid_gs
      REAL(KIND=dp), DIMENSION(*), INTENT(OUT), TARGET   :: grid_rs
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTERFACE
         SUBROUTINE fft_3d_bw_c2r_with_layout_c(grid_gs, grid_rs, layout) &
            BIND(C, name="fft_3d_bw_c2r_with_layout")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: grid_gs, grid_rs, layout
         END SUBROUTINE fft_3d_bw_c2r_with_layout_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_3d_bw_c2r_with_layout_c(C_LOC(grid_gs), C_LOC(grid_rs), fft_grid%fft_grid)
   END SUBROUTINE fft_3d_bw_c2r_with_layout

! **************************************************************************************************
!> \brief Generate the local g-space data from the prepared C ray mapping.
! **************************************************************************************************
   SUBROUTINE fft_grid_generate_g_space(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTEGER(C_INT)                                     :: status

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_generate_g_space_c(layout) &
            BIND(C, name="fft_grid_generate_g_space_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_generate_g_space_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      status = fft_grid_generate_g_space_c(fft_grid%fft_grid)
      CPASSERT(status == 0)
   END SUBROUTINE fft_grid_generate_g_space

! **************************************************************************************************
!> \brief Generate the local g-space data for a serial layout.
! **************************************************************************************************
   SUBROUTINE fft_grid_generate_local_g_space(fft_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid

      INTEGER(C_INT)                                     :: status

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_generate_local_g_space_c(layout) &
            BIND(C, name="fft_grid_generate_local_g_space_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
         END FUNCTION fft_grid_generate_local_g_space_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      status = fft_grid_generate_local_g_space_c(fft_grid%fft_grid)
      CPASSERT(status == 0)
   END SUBROUTINE fft_grid_generate_local_g_space

! **************************************************************************************************
!> \brief Prepare a provisional ray mapping in the FFT layout.
!> \param fft_grid ...
!> \param ref_grid Optional reference layout whose mapping is inherited.
! **************************************************************************************************
   SUBROUTINE fft_grid_prepare_ray_mapping(fft_grid, ref_grid)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      TYPE(fft_grid_type), INTENT(IN), OPTIONAL          :: ref_grid

      TYPE(C_PTR)                                        :: ref_ptr

      INTERFACE
         SUBROUTINE fft_grid_prepare_ray_mapping_c(layout, ref_layout) &
            BIND(C, name="fft_grid_prepare_ray_mapping_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout
            TYPE(C_PTR), VALUE :: ref_layout
         END SUBROUTINE fft_grid_prepare_ray_mapping_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      ref_ptr = C_NULL_PTR
      IF (PRESENT(ref_grid)) THEN
         CPASSERT(C_ASSOCIATED(ref_grid%fft_grid))
         ref_ptr = ref_grid%fft_grid
      END IF
      CALL fft_grid_prepare_ray_mapping_c(fft_grid%fft_grid, ref_ptr)
   END SUBROUTINE fft_grid_prepare_ray_mapping

! **************************************************************************************************
!> \brief Tell the layout whether the PW grid uses a spherical cutoff.
! **************************************************************************************************
   SUBROUTINE fft_grid_set_spherical(fft_grid, spherical)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      LOGICAL, INTENT(IN)                                :: spherical

      INTERFACE
         SUBROUTINE fft_grid_set_spherical_c(layout, spherical) &
            BIND(C, name="fft_grid_set_spherical_F")
            IMPORT :: C_PTR, C_BOOL
            TYPE(C_PTR), VALUE :: layout
            LOGICAL(C_BOOL), VALUE :: spherical
         END SUBROUTINE fft_grid_set_spherical_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      CALL fft_grid_set_spherical_c(fft_grid%fft_grid, LOGICAL(spherical, C_BOOL))
   END SUBROUTINE fft_grid_set_spherical

! **************************************************************************************************
!> \brief Store a yz-ray owner map in the FFT layout.
!> \param fft_grid ...
!> \param yz_to_process Owner indexed by (z-1)*ny + (y-1).
! **************************************************************************************************
   SUBROUTINE fft_grid_set_yz_mapping(fft_grid, yz_to_process)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(0:), INTENT(IN), TARGET         :: yz_to_process

      INTEGER                                            :: i
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:), TARGET  :: yz_c

      INTERFACE
         SUBROUTINE fft_grid_set_yz_mapping_c(layout, yz) &
            BIND(C, name="fft_grid_set_yz_mapping_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(IN) :: yz
         END SUBROUTINE fft_grid_set_yz_mapping_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))
      ALLOCATE (yz_c(0:SIZE(yz_to_process) - 1))
      DO i = 0, SIZE(yz_to_process) - 1
         yz_c(i) = INT(yz_to_process(i))
      END DO
      CALL fft_grid_set_yz_mapping_c(fft_grid%fft_grid, yz_c)
      DEALLOCATE (yz_c)
   END SUBROUTINE fft_grid_set_yz_mapping

! **************************************************************************************************
!> \brief Rebuild a layout as a ray distribution using PW grid data.

! **************************************************************************************************
!> \brief Fetch the map from yz-ray indices to processes.
!> \param fft_grid ...
!> \param xy_to_process ...
!> \return whether the layout provides a ray-distribution map
! **************************************************************************************************
   LOGICAL FUNCTION fft_grid_get_xy_to_process(fft_grid, xy_to_process) RESULT(available)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(0:), INTENT(OUT)                :: xy_to_process

      INTEGER(C_INT)                                     :: status
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: xy_to_process_c

      INTERFACE
         INTEGER(C_INT) FUNCTION fft_grid_get_xy_to_process_c(layout, xy) &
            BIND(C, name="fft_grid_get_xy_to_process_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(*), INTENT(OUT) :: xy
         END FUNCTION fft_grid_get_xy_to_process_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      ALLOCATE (xy_to_process_c(0:SIZE(xy_to_process) - 1))
      status = fft_grid_get_xy_to_process_c(fft_grid%fft_grid, xy_to_process_c)
      available = status /= 0
      IF (available) xy_to_process = INT(xy_to_process_c)
      DEALLOCATE (xy_to_process_c)

   END FUNCTION fft_grid_get_xy_to_process

! **************************************************************************************************
!> \brief Convert the C-side process distribution to one-based local bounds
!> \param proc2local ...
!> \param proc2local_c ...
! **************************************************************************************************
   SUBROUTINE fft_grid_copy_proc2local(proc2local, proc2local_c)
      INTEGER, DIMENSION(:, :, 0:), INTENT(OUT)          :: proc2local
      INTEGER(C_INT), DIMENSION(0:), INTENT(IN)          :: proc2local_c

      INTEGER                                            :: c_dir, dir, lb_dir, ndir, proc, proc_start, &
                                                            proc_length, num_proc

      CPASSERT(SIZE(proc2local, 1) == 2)
      CPASSERT(SIZE(proc2local_c) == 6*SIZE(proc2local, 3))
      ndir = SIZE(proc2local, 2)
      lb_dir = LBOUND(proc2local, 2)
      num_proc = SIZE(proc2local_c)/6

      DO proc = 0, num_proc - 1
         DO dir = 1, ndir
            ! The C layout stores directions as (z, y, x), so revert the order.
            c_dir = ndir - dir
            proc_start = INT(proc2local_c(6*proc + 2*c_dir))
            proc_length = INT(proc2local_c(6*proc + 2*c_dir + 1))
            proc2local(1, lb_dir + dir - 1, proc) = proc_start + 1
            proc2local(2, lb_dir + dir - 1, proc) = proc_start + proc_length
         END DO
      END DO

   END SUBROUTINE fft_grid_copy_proc2local

! **************************************************************************************************
!> \brief Free a FFT grid layout
!> \param fft_grid ...
! **************************************************************************************************
   SUBROUTINE fft_free_grid(fft_grid)
      TYPE(fft_grid_type), INTENT(INOUT)                 :: fft_grid

      INTERFACE
         SUBROUTINE fft_free_grid_c(layout) &
            BIND(C, name="fft_free_grid_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: layout
         END SUBROUTINE fft_free_grid_c
      END INTERFACE

      IF (C_ASSOCIATED(fft_grid%fft_grid)) THEN
         CALL fft_free_grid_c(fft_grid%fft_grid)
         fft_grid%fft_grid = C_NULL_PTR
      END IF

   END SUBROUTINE fft_free_grid

! **************************************************************************************************
!> \brief Prepare a cached 1D FFT plan on the new backend.
! **************************************************************************************************
   SUBROUTINE fft_create_plan_1d(plan, fsign, trans_in, trans_out, ldx_in, ldx_out, n, m, zin, zout)
      TYPE(fft_plan_type), INTENT(INOUT)                 :: plan
      LOGICAL, INTENT(IN)                                :: fsign, trans_in, trans_out
      INTEGER, INTENT(IN)                                :: ldx_in, ldx_out, n, m
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(INOUT), TARGET :: zin, zout

      plan%fsign = fsign
      plan%trans_in = trans_in
      plan%trans_out = trans_out
      plan%ldx_in = ldx_in
      plan%ldx_out = ldx_out
      plan%n = n
      plan%m = m

      IF (n*m /= 0) THEN
         CALL fft_register_1d_local(fsign, n, m, trans_in, trans_out, ldx_in, ldx_out, zin, zout)
         plan%valid = .TRUE.
      ELSE
         plan%valid = .FALSE.
      END IF
   END SUBROUTINE fft_create_plan_1d

! **************************************************************************************************
!> \brief Execute a cached 1D FFT plan on the new backend.
! **************************************************************************************************
   SUBROUTINE fft_1d(plan, zin, zout, scale)
      TYPE(fft_plan_type), INTENT(IN)                    :: plan
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(INOUT), TARGET :: zin, zout
      REAL(KIND=dp), INTENT(IN)                          :: scale

      IF (plan%n*plan%m > 0) THEN
         CALL fft_1d_local(plan%fsign, plan%n, plan%m, plan%trans_in, plan%trans_out, &
                           plan%ldx_in, plan%ldx_out, zin, zout)
         IF (scale /= 1.0_dp) zout(1:plan%n*plan%m) = zout(1:plan%n*plan%m)*scale
      END IF
   END SUBROUTINE fft_1d

! **************************************************************************************************
!> \brief Release a cached 1D FFT plan description.
! **************************************************************************************************
   SUBROUTINE fft_destroy_plan(plan)
      TYPE(fft_plan_type), INTENT(INOUT)                 :: plan

      plan%valid = .FALSE.
   END SUBROUTINE fft_destroy_plan

! **************************************************************************************************
!> \brief FFT-friendly number of grid points in each direction.
! **************************************************************************************************
   SUBROUTINE fft_grid_dim_n_for_fft(n, odd, out)
      INTEGER, DIMENSION(3), INTENT(IN), TARGET          :: n
      LOGICAL, INTENT(IN)                                :: odd
      INTEGER, DIMENSION(3), INTENT(OUT), TARGET         :: out

      INTERFACE
         SUBROUTINE fft_grid_dim_n_for_fft_c(n, odd, out) &
            BIND(C, name="fft_grid_dim_n_for_fft_F")
            IMPORT :: C_PTR, C_BOOL
            TYPE(C_PTR), VALUE :: n, out
            LOGICAL(C_BOOL), VALUE :: odd
         END SUBROUTINE fft_grid_dim_n_for_fft_c
      END INTERFACE

      CALL fft_grid_dim_n_for_fft_c(C_LOC(n), LOGICAL(odd, C_BOOL), C_LOC(out))
   END SUBROUTINE fft_grid_dim_n_for_fft

! **************************************************************************************************
!> \brief Grid points needed to accommodate a cutoff.
! **************************************************************************************************
   SUBROUTINE fft_grid_dim_n_from_cutoff(hmat, cutoff, n)
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN), TARGET :: hmat
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      INTEGER, DIMENSION(3), INTENT(OUT), TARGET         :: n

      INTERFACE
         SUBROUTINE fft_grid_dim_n_from_cutoff_c(hmat, cutoff, n) &
            BIND(C, name="fft_grid_dim_n_from_cutoff_F")
            IMPORT :: C_PTR, C_DOUBLE
            TYPE(C_PTR), VALUE :: hmat, n
            REAL(C_DOUBLE), VALUE :: cutoff
         END SUBROUTINE fft_grid_dim_n_from_cutoff_c
      END INTERFACE

      CALL fft_grid_dim_n_from_cutoff_c(C_LOC(hmat), REAL(cutoff, C_DOUBLE), C_LOC(n))
   END SUBROUTINE fft_grid_dim_n_from_cutoff

! **************************************************************************************************
!> \brief Bounds that distribute n points evenly around zero.
! **************************************************************************************************
   SUBROUTINE fft_grid_dim_bounds_from_n(npts, bounds)
      INTEGER, DIMENSION(3), INTENT(IN), TARGET          :: npts
      INTEGER, DIMENSION(2, 3), INTENT(OUT), TARGET      :: bounds

      INTERFACE
         SUBROUTINE fft_grid_dim_bounds_from_n_c(npts, bounds) &
            BIND(C, name="fft_grid_dim_bounds_from_n_F")
            IMPORT :: C_PTR
            TYPE(C_PTR), VALUE :: npts, bounds
         END SUBROUTINE fft_grid_dim_bounds_from_n_c
      END INTERFACE

      CALL fft_grid_dim_bounds_from_n_c(C_LOC(npts), C_LOC(bounds))
   END SUBROUTINE fft_grid_dim_bounds_from_n

! **************************************************************************************************
!> \brief Cutoff corresponding to a given grid size.
! **************************************************************************************************
   FUNCTION fft_grid_dim_find_cutoff(npts, h_inv) RESULT(cutoff)
      INTEGER, DIMENSION(3), INTENT(IN), TARGET          :: npts
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN), TARGET :: h_inv
      REAL(KIND=dp)                                      :: cutoff

      INTERFACE
         REAL(C_DOUBLE) FUNCTION fft_grid_dim_find_cutoff_c(npts, h_inv) &
            BIND(C, name="fft_grid_dim_find_cutoff_F")
            IMPORT :: C_PTR, C_DOUBLE
            TYPE(C_PTR), VALUE :: npts, h_inv
         END FUNCTION fft_grid_dim_find_cutoff_c
      END INTERFACE

      cutoff = REAL(fft_grid_dim_find_cutoff_c(C_LOC(npts), C_LOC(h_inv)), KIND=dp)
   END FUNCTION fft_grid_dim_find_cutoff

! **************************************************************************************************
!> \brief Full FFT-friendly grid-size selection (see pw_grid_info.F history).
! **************************************************************************************************
   SUBROUTINE fft_grid_dim_init_setup(hmat, cutoff, spherical, odd, fft_usage, &
                                      ncommensurate, icommensurate, ref_npts, n_orig, n)
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN), TARGET :: hmat
      REAL(KIND=dp), INTENT(IN)                          :: cutoff
      LOGICAL, INTENT(IN)                                :: spherical, odd, fft_usage
      INTEGER, INTENT(IN)                                :: ncommensurate, icommensurate
      INTEGER, DIMENSION(3), INTENT(IN), OPTIONAL, TARGET :: ref_npts, n_orig
      INTEGER, DIMENSION(3), INTENT(OUT), TARGET         :: n

      TYPE(C_PTR)                                        :: ref_ptr, orig_ptr

      INTERFACE
         SUBROUTINE fft_grid_dim_init_setup_c(hmat, cutoff, spherical, odd, fft_usage, &
                                              ncomm, icomm, ref_npts, n_orig, n) &
            BIND(C, name="fft_grid_dim_init_setup_F")
            IMPORT :: C_PTR, C_DOUBLE, C_BOOL, C_INT
            TYPE(C_PTR), VALUE :: hmat, ref_npts, n_orig, n
            REAL(C_DOUBLE), VALUE :: cutoff
            LOGICAL(C_BOOL), VALUE :: spherical, odd, fft_usage
            INTEGER(C_INT), VALUE :: ncomm, icomm
         END SUBROUTINE fft_grid_dim_init_setup_c
      END INTERFACE

      ref_ptr = C_NULL_PTR
      IF (PRESENT(ref_npts)) ref_ptr = C_LOC(ref_npts)
      orig_ptr = C_NULL_PTR
      IF (PRESENT(n_orig)) orig_ptr = C_LOC(n_orig)

      CALL fft_grid_dim_init_setup_c(C_LOC(hmat), REAL(cutoff, C_DOUBLE), &
                                     LOGICAL(spherical, C_BOOL), LOGICAL(odd, C_BOOL), &
                                     LOGICAL(fft_usage, C_BOOL), INT(ncommensurate, C_INT), &
                                     INT(icommensurate, C_INT), ref_ptr, orig_ptr, C_LOC(n))
   END SUBROUTINE fft_grid_dim_init_setup

! **************************************************************************************************
!> \brief Decide whether the distributed g-space uses the ray layout.
! **************************************************************************************************
   FUNCTION fft_grid_use_ray_distribution(num_pe, pgrid0, pgrid1, spherical, halfspace, &
                                          blocked_policy) RESULT(use_ray)
      INTEGER, INTENT(IN)                                :: num_pe, pgrid0, pgrid1, blocked_policy
      LOGICAL, INTENT(IN)                                :: spherical, halfspace
      LOGICAL                                            :: use_ray

      INTERFACE
         LOGICAL(C_BOOL) FUNCTION fft_grid_use_ray_distribution_c(num_pe, pgrid0, pgrid1, &
                                                                  spherical, halfspace, blocked_policy) &
            BIND(C, name="fft_grid_use_ray_distribution_F")
            IMPORT :: C_BOOL, C_INT
            INTEGER(C_INT), VALUE :: num_pe, pgrid0, pgrid1, blocked_policy
            LOGICAL(C_BOOL), VALUE :: spherical, halfspace
         END FUNCTION fft_grid_use_ray_distribution_c
      END INTERFACE

      IF (fft_grid_use_ray_distribution_c(INT(num_pe, C_INT), INT(pgrid0, C_INT), &
                                          INT(pgrid1, C_INT), LOGICAL(spherical, C_BOOL), &
                                          LOGICAL(halfspace, C_BOOL), INT(blocked_policy, C_INT))) THEN
         use_ray = .TRUE.
      ELSE
         use_ray = .FALSE.
      END IF
   END FUNCTION fft_grid_use_ray_distribution

! **************************************************************************************************
!> \brief Decide whether the distributed layout is blocked.
! **************************************************************************************************
   FUNCTION fft_grid_is_blocked(blocked_policy, cart0, cart1, num_pe) RESULT(blocked)
      INTEGER, INTENT(IN)                                :: blocked_policy, cart0, cart1, num_pe
      LOGICAL                                            :: blocked

      INTERFACE
         LOGICAL(C_BOOL) FUNCTION fft_grid_is_blocked_c(blocked_policy, cart0, cart1, num_pe) &
            BIND(C, name="fft_grid_is_blocked_F")
            IMPORT :: C_BOOL, C_INT
            INTEGER(C_INT), VALUE :: blocked_policy, cart0, cart1, num_pe
         END FUNCTION fft_grid_is_blocked_c
      END INTERFACE

      IF (fft_grid_is_blocked_c(INT(blocked_policy, C_INT), INT(cart0, C_INT), &
                                INT(cart1, C_INT), INT(num_pe, C_INT))) THEN
         blocked = .TRUE.
      ELSE
         blocked = .FALSE.
      END IF
   END FUNCTION fft_grid_is_blocked

! **************************************************************************************************
!> \brief Generate the g-space distribution and its bookkeeping counts.
! **************************************************************************************************
   SUBROUTINE fft_grid_distribute_g_space(fft_grid, is_local_mode, n_gs_local, &
                                          n_gs_global, n_local)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      LOGICAL, INTENT(IN)                                :: is_local_mode
      INTEGER, INTENT(OUT), TARGET                       :: n_gs_local
      INTEGER(KIND=int_8), INTENT(OUT), TARGET           :: n_gs_global, n_local

      INTERFACE
         SUBROUTINE fft_grid_distribute_g_space_c(layout, is_local_mode, n1, n2, n3) &
            BIND(C, name="fft_grid_distribute_g_space_F")
            IMPORT :: C_PTR, C_BOOL
            TYPE(C_PTR), VALUE :: layout, n1, n2, n3
            LOGICAL(C_BOOL), VALUE :: is_local_mode
         END SUBROUTINE fft_grid_distribute_g_space_c
      END INTERFACE

      CALL fft_grid_distribute_g_space_c(fft_grid%fft_grid, LOGICAL(is_local_mode, C_BOOL), &
                                         C_LOC(n_gs_local), C_LOC(n_gs_global), C_LOC(n_local))
   END SUBROUTINE fft_grid_distribute_g_space

! **************************************************************************************************
!> \brief Fill the real-space x-plane ownership map (pos_of_x).
! **************************************************************************************************
   SUBROUTINE fft_grid_get_pos_of_x(fft_grid, num_x, pos_of_x)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, INTENT(IN)                                :: num_x
      INTEGER, DIMENSION(*), INTENT(OUT), TARGET         :: pos_of_x

      INTERFACE
         SUBROUTINE fft_grid_get_pos_of_x_c(layout, num_x, pos_of_x) &
            BIND(C, name="fft_grid_get_pos_of_x_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout, pos_of_x
            INTEGER(C_INT), VALUE :: num_x
         END SUBROUTINE fft_grid_get_pos_of_x_c
      END INTERFACE

      CALL fft_grid_get_pos_of_x_c(fft_grid%fft_grid, INT(num_x, C_INT), C_LOC(pos_of_x))
   END SUBROUTINE fft_grid_get_pos_of_x

! **************************************************************************************************
!> \brief Report whether G=0 is present and the first non-zero g-vector index.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_g0_info(fft_grid, have_g0, first_gne0)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      LOGICAL, INTENT(OUT)                               :: have_g0
      INTEGER, INTENT(OUT)                               :: first_gne0

      INTEGER(C_INT), TARGET                             :: hg, fg

      INTERFACE
         SUBROUTINE fft_grid_get_g0_info_c(layout, hg, fg) &
            BIND(C, name="fft_grid_get_g0_info_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout, hg, fg
         END SUBROUTINE fft_grid_get_g0_info_c
      END INTERFACE

      CALL fft_grid_get_g0_info_c(fft_grid%fft_grid, C_LOC(hg), C_LOC(fg))
      have_g0 = (hg /= 0)
      first_gne0 = INT(fg)
   END SUBROUTINE fft_grid_get_g0_info

! **************************************************************************************************
!> \brief Fill the PW grid-map (g_hatmap) from the shifted indices.
! **************************************************************************************************
   SUBROUTINE fft_grid_get_ghatmap(fft_grid, g_hat, npts, nmaps, ghatmap)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(:, :), INTENT(IN), TARGET       :: g_hat
      INTEGER, DIMENSION(3), INTENT(IN), TARGET          :: npts
      INTEGER, INTENT(IN)                                :: nmaps
      INTEGER, DIMENSION(:, :), INTENT(INOUT), TARGET    :: ghatmap

      INTERFACE
         SUBROUTINE fft_grid_get_ghatmap_c(layout, g_hat, npts, nmaps, ghatmap) &
            BIND(C, name="fft_grid_get_ghatmap_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout, g_hat, npts, ghatmap
            INTEGER(C_INT), VALUE :: nmaps
         END SUBROUTINE fft_grid_get_ghatmap_c
      END INTERFACE

      CPASSERT(SIZE(g_hat, 1) == 3)
      CPASSERT(SIZE(ghatmap, 1) == SIZE(g_hat, 2))
      CPASSERT(SIZE(ghatmap, 2) == nmaps)
      CALL fft_grid_get_ghatmap_c(fft_grid%fft_grid, C_LOC(g_hat), C_LOC(npts), &
                                  INT(nmaps, C_INT), C_LOC(ghatmap))
   END SUBROUTINE fft_grid_get_ghatmap

! **************************************************************************************************
!> \brief Materialize the C-owned g_hatmap and expose it as a Fortran view
!> \param fft_grid ...
!> \param npts ...
!> \param g_hatmap ...
! **************************************************************************************************
   SUBROUTINE fft_grid_materialize_ghatmap(fft_grid, npts, g_hatmap)
      TYPE(fft_grid_type), INTENT(IN)                    :: fft_grid
      INTEGER, DIMENSION(3), INTENT(IN)                  :: npts
      INTEGER, DIMENSION(:, :), POINTER                  :: g_hatmap

      INTEGER(C_INT)                                     :: ng, nmaps
      TYPE(C_PTR)                                        :: ptr

      INTERFACE
         SUBROUTINE fft_grid_materialize_ghatmap_c(layout, npts, ghatmap, ng, nmaps) &
            BIND(C, name="fft_grid_materialize_ghatmap_F")
            IMPORT :: C_PTR, C_INT
            TYPE(C_PTR), VALUE :: layout
            INTEGER(C_INT), DIMENSION(3), INTENT(IN) :: npts
            TYPE(C_PTR) :: ghatmap
            INTEGER(C_INT) :: ng, nmaps
         END SUBROUTINE fft_grid_materialize_ghatmap_c
      END INTERFACE

      CPASSERT(C_ASSOCIATED(fft_grid%fft_grid))

      CALL fft_grid_materialize_ghatmap_c(fft_grid%fft_grid, INT(npts, C_INT), ptr, ng, nmaps)

      CALL c_f_pointer(ptr, g_hatmap, [MAX(INT(ng), 1), MAX(INT(nmaps), 1)])

   END SUBROUTINE fft_grid_materialize_ghatmap

END MODULE fft_api
