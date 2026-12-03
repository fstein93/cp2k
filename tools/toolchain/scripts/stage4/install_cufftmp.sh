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

[ -f "${BUILDDIR}/setup_cufftmp" ] && rm "${BUILDDIR}/setup_cufftmp"

! [ -d "${BUILDDIR}" ] && mkdir -p "${BUILDDIR}"
cd "${BUILDDIR}"

case "${with_cufftmp}" in
  __INSTALL__)
    report_error ${LINENO} "Installing cuFFTMp is not supported. Use --with-cufftmp=system or --with-cufftmp=<prefix>."
    exit 1
    ;;
  __SYSTEM__)
    echo "==================== Finding cuFFTMp from system paths ===================="
    cufftmp_header="$(find_in_paths "cufftmp/cufftMp.h" $INCLUDE_PATHS)"
    cufftmp_lib="$(find_in_paths "libcufftMp.*" $LIB_PATHS)"
    ;;
  __DONTUSE__) ;;
  *)
    echo "==================== Linking cuFFTMp to user paths ===================="
    pkg_install_dir="${with_cufftmp}"
    CUFFTMP_LIBDIR="${pkg_install_dir}/lib"
    [ -d "${pkg_install_dir}/lib64" ] && CUFFTMP_LIBDIR="${pkg_install_dir}/lib64"
    check_dir "${CUFFTMP_LIBDIR}"
    check_dir "${pkg_install_dir}/include"
    cufftmp_header="${pkg_install_dir}/include/cufftmp/cufftMp.h"
    [ -f "${cufftmp_header}" ] || cufftmp_header="${pkg_install_dir}/include/cufftMp.h"
    cufftmp_lib="$(find_in_paths "libcufftMp.*" CUFFTMP_LIBDIR)"
    ;;
esac

if [ "${with_cufftmp}" != "__DONTUSE__" ]; then
  if [ "${cufftmp_header}" = "__FALSE__" ] || ! [ -f "${cufftmp_header}" ]; then
    report_error ${LINENO} "Could not find cufftmp/cufftMp.h."
    exit 1
  fi
  if [ "${cufftmp_lib}" = "__FALSE__" ] || ! [ -f "${cufftmp_lib}" ]; then
    report_error ${LINENO} "Could not find libcufftMp."
    exit 1
  fi

  pkg_install_dir="$(dirname "$(dirname "${cufftmp_header}")")"
  if [ "$(basename "${pkg_install_dir}")" = "include" ]; then
    pkg_install_dir="$(dirname "${pkg_install_dir}")"
  fi
  CUFFTMP_ROOT="${pkg_install_dir}"

  # cuFFTMp requires the cuFFTMp-compatible NVSHMEM build. Prefer an explicit
  # root, then look for the HPC SDK "nvshmem_cufftmp_compat" layout, and
  # finally fall back to a regular NVSHMEM installation.
  CUFFTMP_NVSHMEM_ROOT="${CUFFTMP_NVSHMEM_ROOT:-${NVSHMEM_ROOT:-}}"
  if [ -z "${CUFFTMP_NVSHMEM_ROOT}" ]; then
    for candidate in \
      "${CUFFTMP_ROOT}"/../../../../comm_libs/*/nvshmem_cufftmp_compat \
      "${CUFFTMP_ROOT}"/../../../../REDIST/comm_libs/*/nvshmem_cufftmp_compat \
      "${CUFFTMP_ROOT}"/../../comm_libs/*/nvshmem_cufftmp_compat; do
      if [ -f "${candidate}/lib/libnvshmem_host.so" ] && [ -f "${candidate}/include/nvshmem.h" ]; then
        CUFFTMP_NVSHMEM_ROOT="${candidate}"
        break
      fi
    done
  fi
  if [ -z "${CUFFTMP_NVSHMEM_ROOT}" ]; then
    nvshmem_header="$(find_in_paths "nvshmem.h" $INCLUDE_PATHS)"
    nvshmem_lib="$(find_in_paths "libnvshmem_host.*" $LIB_PATHS)"
    if [ "${nvshmem_header}" != "__FALSE__" ] && [ -f "${nvshmem_header}" ] &&
      [ "${nvshmem_lib}" != "__FALSE__" ] && [ -f "${nvshmem_lib}" ]; then
      CUFFTMP_NVSHMEM_ROOT="$(dirname "$(dirname "${nvshmem_header}")")"
    fi
  fi
  if [ -z "${CUFFTMP_NVSHMEM_ROOT}" ] || ! [ -f "${CUFFTMP_NVSHMEM_ROOT}/include/nvshmem.h" ]; then
    report_error ${LINENO} \
      "Could not find the NVSHMEM build required by cuFFTMp. Use an HPC SDK providing nvshmem_cufftmp_compat or set CUFFTMP_NVSHMEM_ROOT."
    exit 1
  fi

  cat << EOF > "${BUILDDIR}/setup_cufftmp"
export CUFFTMP_ROOT="${CUFFTMP_ROOT}"
export CUFFTMP_NVSHMEM_ROOT="${CUFFTMP_NVSHMEM_ROOT}"
prepend_path CMAKE_PREFIX_PATH "${CUFFTMP_ROOT}"
prepend_path CMAKE_PREFIX_PATH "${CUFFTMP_NVSHMEM_ROOT}"
EOF
  filter_setup "${BUILDDIR}/setup_cufftmp" "${SETUPFILE}"
fi

load "${BUILDDIR}/setup_cufftmp"
write_toolchain_env "${INSTALLDIR}"

report_timing "cufftmp"

#EOF
