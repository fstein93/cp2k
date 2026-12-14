/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_GRID_TEST_H
#define FFT_GRID_TEST_H

/*******************************************************************************
 * \brief Function to test the 3D FFT backend.
 * \author Frederick Stein
 ******************************************************************************/
int fft_test_3d(void);
int fft_test_device_stream(void);
int fft_test_device_stream_r2c(void);
int fft_test_gspace_consistency(void);
int fft_test_cell_info_consistency(void);
int fft_test_info_consistency(void);

#endif /* FFT_GRID_TEST_H */

// EOF
