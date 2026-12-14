/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include "fft_log.h"

#include <stdarg.h>
#include <stdio.h>

static fft_print_func_t log_print_func = NULL;
static int log_output_unit = 0;

/*******************************************************************************
 * \brief Set the callback used for FFT diagnostics.
 * \param print_func Output callback, or NULL to discard diagnostics.
 * \param output_unit Destination output unit passed to the callback.
 * \author Frederick Stein
 ******************************************************************************/
void fft_log_set_print_func(fft_print_func_t print_func,
                            const int output_unit) {
  log_print_func = print_func;
  log_output_unit = output_unit;
}

/*******************************************************************************
 * \brief Format and emit one FFT diagnostic through the configured callback.
 * \param format printf-style format string.
 * \param ... Optional format arguments.
 * \author Frederick Stein
 ******************************************************************************/
void fft_log_printf(const char *format, ...) {
  if (log_print_func == NULL)
    return;
  char buffer[FFT_MAX_MESSAGE_LENGTH];
  va_list args;
  va_start(args, format);
  const int length = vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  if (length > 0) {
    log_print_func(
        buffer, length < (int)sizeof(buffer) ? length : (int)sizeof(buffer) - 1,
        log_output_unit);
  }
}

// EOF
