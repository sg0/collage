#!/bin/bash
# Build NVIDIA's nccl-tests on a Perlmutter login node, for the NCCL baseline
# (scripts/nccl_baseline_gpu.sbatch). Result: bin/nccl-tests/*_perf and
# bin/nccl-tests/env.sh (the modules the binaries were built with; the job
# script loads the same ones).
#
#   scripts/build_nccl_tests.sh
#   NCCL_MODULE=nccl/2.24.3 CUDA_MODULE=cudatoolkit/12.9 scripts/build_nccl_tests.sh
#   NCCL_HOME=$HOME/sw/nccl scripts/build_nccl_tests.sh     # your own NCCL build
#
# Knobs (environment):
#   NCCL_TESTS_REF   git tag or branch of nccl-tests (v2.22.0)
#   NCCL_TESTS_SRC   where to clone it ($COLLAGE_HOME/ext/nccl-tests)
#   NCCL_MODULE      NERSC's NCCL module (nccl: the site default, built with
#                    the AWS OFI plugin for Slingshot)
#   CUDA_MODULE      cudatoolkit module matching that NCCL (cudatoolkit: the
#                    default; NERSC's NCCL modules name their CUDA major, e.g. -cu13)
#   NCCL_HOME        skip the module and use this NCCL installation
#
# nccl-tests is built with MPI=1 against Cray MPICH, which it uses only to
# start the ranks and exchange the NCCL unique id; all data goes through NCCL.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export COLLAGE_HOME="${COLLAGE_HOME:-$(cd "$here/.." && pwd)}"
NCCL_TESTS_REF="${NCCL_TESTS_REF:-v2.22.0}"
NCCL_TESTS_SRC="${NCCL_TESTS_SRC:-$COLLAGE_HOME/ext/nccl-tests}"
DEST="$COLLAGE_HOME/bin/nccl-tests"

if ! type module >/dev/null 2>&1; then
    for f in /usr/share/lmod/lmod/init/bash /opt/cray/pe/lmod/lmod/init/bash; do
        [ -f "$f" ] && { source "$f"; break; }
    done
fi
type module >/dev/null 2>&1 || { echo "the 'module' command is not available"; exit 1; }

# the module set, kept so that the job loads exactly the same one
MODULES=(gpu "${CUDA_MODULE:-cudatoolkit}")
[ -z "${NCCL_HOME:-}" ] && MODULES+=("${NCCL_MODULE:-nccl}")
module load "${MODULES[@]}"
: "${CUDA_HOME:?cudatoolkit did not set CUDA_HOME}"

# NCCL: the module's variables, else the directory of the libnccl.so it put on the library path
find_nccl() {
    local v d
    for v in NCCL_HOME NCCL_DIR NCCL_ROOT NCCL_PATH NCCL_INSTALL_DIR; do
        d="${!v:-}"; [ -n "$d" ] && [ -f "$d/include/nccl.h" ] && { echo "$d"; return; }
    done
    local IFS=:
    for d in ${LD_LIBRARY_PATH:-}; do
        [ -e "$d/libnccl.so" ] && [ -f "$d/../include/nccl.h" ] && { (cd "$d/.." && pwd); return; }
    done
}
NCCL_HOME="$(find_nccl)"
[ -n "$NCCL_HOME" ] || { echo "cannot find NCCL (nccl.h + libnccl.so); set NCCL_HOME"; exit 1; }

# Cray MPICH for the current programming environment
MPI_HOME="${MPI_HOME:-${CRAY_MPICH_DIR:-${MPICH_DIR:-}}}"
[ -n "$MPI_HOME" ] && [ -f "$MPI_HOME/include/mpi.h" ] || { echo "cannot find Cray MPICH (mpi.h); set MPI_HOME"; exit 1; }

echo "nccl-tests $NCCL_TESTS_REF"
echo "  CUDA  : $CUDA_HOME"
echo "  NCCL  : $NCCL_HOME"
echo "  MPI   : $MPI_HOME"

if [ ! -d "$NCCL_TESTS_SRC/.git" ]; then
    git clone --quiet https://github.com/NVIDIA/nccl-tests.git "$NCCL_TESTS_SRC"
fi
git -C "$NCCL_TESTS_SRC" fetch --quiet --tags origin || true
git -C "$NCCL_TESTS_SRC" checkout --quiet "$NCCL_TESTS_REF"

# rpaths, so the job needs no LD_LIBRARY_PATH for MPI or NCCL (appended to the
# Makefile's own NVLDFLAGS: it extends the variable with +=)
export NVLDFLAGS="-Xlinker -rpath,$MPI_HOME/lib -Xlinker -rpath,$NCCL_HOME/lib"
make -C "$NCCL_TESTS_SRC" clean >/dev/null 2>&1 || true
make -C "$NCCL_TESTS_SRC" -j 8 MPI=1 MPI_HOME="$MPI_HOME" CUDA_HOME="$CUDA_HOME" NCCL_HOME="$NCCL_HOME" \
     NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80"

mkdir -p "$DEST"
cp "$NCCL_TESTS_SRC"/build/*_perf "$DEST/"
{
    echo "# written by build_nccl_tests.sh on $(date)"
    echo "# nccl-tests $(git -C "$NCCL_TESTS_SRC" describe --tags --always)"
    printf 'module load'; printf ' %q' "${MODULES[@]}"; echo
    echo "export NCCL_TESTS_NCCL_HOME=$NCCL_HOME"
    echo "export NCCL_TESTS_VERSION=$(git -C "$NCCL_TESTS_SRC" describe --tags --always)"
} > "$DEST/env.sh"
echo "built $(ls "$DEST" | grep -c _perf) tests in $DEST"
ls "$DEST"
