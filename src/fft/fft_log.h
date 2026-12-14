/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
#ifndef FFT_LOG_H
#define FFT_LOG_H

#define FFT_MAX_MESSAGE_LENGTH 4096

typedef void (*fft_print_func_t)(const char *, int, int);

/*******************************************************************************
 * \brief Set the callback used for FFT diagnostics.
 * \param print_func Output callback, or NULL to discard diagnostics.
 * \param output_unit Destination output unit passed to the callback.
 * \author Frederick Stein
 ******************************************************************************/
void fft_log_set_print_func(fft_print_func_t print_func, const int output_unit);

/*******************************************************************************
 * \brief Format and emit one FFT diagnostic through the configured callback.
 * \param format printf-style format string.
 * \param ... Optional format arguments.
 * \author Frederick Stein
 ******************************************************************************/
void fft_log_printf(const char *format, ...);

#endif /* FFT_LOG_H */

// EOF
