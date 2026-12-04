#!/bin/bash -e

# TODO: Review and if possible fix shellcheck errors.
# shellcheck disable=all

[ "${BASH_SOURCE[0]}" ] && SCRIPT_NAME="${BASH_SOURCE[0]}" || SCRIPT_NAME=$0
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_NAME")/.." && pwd -P)"

source "${SCRIPT_DIR}"/common_vars.sh
source "${SCRIPT_DIR}"/tool_kit.sh
source "${SCRIPT_DIR}"/signal_trap.sh
source "${INSTALLDIR}"/toolchain.conf
source "${INSTALLDIR}"/toolchain.env

[ "${with_ucx}" = "__DONTUSE__" ] && exit 0
[ -f "${BUILDDIR}/setup_ucx" ] && rm "${BUILDDIR}/setup_ucx"

! [ -d "${BUILDDIR}" ] && mkdir -p "${BUILDDIR}"
cd "${BUILDDIR}"

case "${with_ucx}" in
  __INSTALL__)
    report_error ${LINENO} "Building UCX with the toolchain is not supported. Use --with-ucx=system or --with-ucx=<prefix>."
    exit 1
    ;;
  __SYSTEM__)
    echo "==================== Finding UCX from system paths ===================="
    ucx_header="$(find_in_paths "ucx/ucx.h" $INCLUDE_PATHS)"
    ucx_lib="$(find_in_paths "libucx.*" $LIB_PATHS)"
    ;;
  *)
    echo "==================== Linking UCX to user paths ===================="
    pkg_install_dir="${with_ucx}"
    UCX_LIBDIR="${pkg_install_dir}/lib"
    [ -d "${pkg_install_dir}/lib64" ] && UCX_LIBDIR="${pkg_install_dir}/lib64"
    check_dir "${UCX_LIBDIR}"
    check_dir "${pkg_install_dir}/include"
    ucx_header="${pkg_install_dir}/include/ucx/ucx.h"
    ucx_lib="$(find_in_paths "libucx.*" UCX_LIBDIR)"
    ;;
esac

if [ "${ucx_header}" = "__FALSE__" ] || ! [ -f "${ucx_header}" ]; then
  report_error ${LINENO} "Could not find ucx/ucx.h."
  exit 1
fi
if [ "${ucx_lib}" = "__FALSE__" ] || ! [ -f "${ucx_lib}" ]; then
  report_error ${LINENO} "Could not find libucx."
  exit 1
fi

UCX_ROOT="$(dirname "$(dirname "${ucx_header}")")"
if [ "$(basename "${UCX_ROOT}")" = "include" ]; then
  UCX_ROOT="$(dirname "${UCX_ROOT}")"
fi

# UCX must be built with CUDA support for CUDA-aware MPI.
ucx_info_bin="${UCX_ROOT}/bin/ucx_info"
[ -x "${ucx_info_bin}" ] || ucx_info_bin="$(command -v ucx_info || true)"
if [ -n "${ucx_info_bin}" ]; then
  if ! "${ucx_info_bin}" -d 2> /dev/null | grep -qi cuda; then
    report_warning ${LINENO} "UCX at ${UCX_ROOT} does not report CUDA transports; CUDA-aware MPI may not work."
  fi
else
  report_warning ${LINENO} "ucx_info not found; cannot verify that UCX was built with CUDA support."
fi

cat << EOF > "${BUILDDIR}/setup_ucx"
export UCX_ROOT="${UCX_ROOT}"
prepend_path CMAKE_PREFIX_PATH "${UCX_ROOT}"
prepend_path PATH "${UCX_ROOT}/bin"
prepend_path LD_LIBRARY_PATH "${UCX_ROOT}/lib"
EOF
filter_setup "${BUILDDIR}/setup_ucx" "${SETUPFILE}"

load "${BUILDDIR}/setup_ucx"
write_toolchain_env "${INSTALLDIR}"

report_timing "ucx"

#EOF
