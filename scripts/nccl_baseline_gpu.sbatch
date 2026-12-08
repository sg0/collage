#!/bin/bash
# Study "nccl" (GPU nodes): the NCCL baseline. nccl-tests for every collective
# that has an NCCL counterpart, one rank per GPU, the same sizes, types, layouts
# and node settings as the collage GPU studies, so plots/plot_collage.py can
# draw NCCL next to collage's algorithms and native Cray MPICH.
#
#   scripts/build_nccl_tests.sh                         # once, on a login node
#   sbatch -A <account> -N 16 scripts/nccl_baseline_gpu.sbatch
#   ACCOUNT=<account> scripts/submit_study.sh nccl gpu  # 16 32 64 128 nodes
#   LAYOUTS="world node cross" MAX_BYTES=1G sbatch -A <account> -N 32 scripts/nccl_baseline_gpu.sbatch
#   DRYRUN=1 SLURM_JOB_NUM_NODES=16 bash scripts/nccl_baseline_gpu.sbatch
#
# Knobs: see nccl_sweep.sh. Results: $SCRATCH/collage_study/nccl/gpu_<N>N/raw/*.csv
#SBATCH -N 16
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 01:00:00
#SBATCH -J nccl-baseline-gpu
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --output=nccl_baseline_gpu_%j.out
# for the 80 GB A100 nodes (at most 256 nodes): #SBATCH -C gpu&hbm80g

set -uo pipefail
export COLLAGE_HOME="${COLLAGE_HOME:-$HOME/proj/collage}"
NCCL_TESTS_BIN="${NCCL_TESTS_BIN:-$COLLAGE_HOME/bin/nccl-tests}"
[ -f "$NCCL_TESTS_BIN/env.sh" ] || { echo "nccl-tests not built: run scripts/build_nccl_tests.sh"; exit 1; }

if ! type module >/dev/null 2>&1; then
    for f in /usr/share/lmod/lmod/init/bash /opt/cray/pe/lmod/lmod/init/bash; do
        [ -f "$f" ] && { source "$f"; break; }
    done
fi
# the modules nccl-tests was built with (NCCL and its OFI plugin settings come from NERSC's nccl module)
source "$NCCL_TESTS_BIN/env.sh"

export OMP_NUM_THREADS=1
# Cray MPICH only starts the ranks; nccl-tests is not linked with the GPU
# transport layer, so CUDA-aware MPI must stay off
export MPICH_GPU_SUPPORT_ENABLED=0
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# nccl-tests gives local rank i device i; scripts/nccl_gpu_map.sh reorders the
# visible GPUs inside each task so local rank i gets GPU_MAP[i], as collage's
# --gpu-map does (all four stay visible, so NCCL still sees NVLink)
export GPU_MAP="${GPU_MAP:-3,2,1,0}"

source "$COLLAGE_HOME/scripts/nccl_sweep.sh"
OUTDIR="${OUTDIR:-${SCRATCH:-$PWD}/collage_study/${STUDY}/gpu_${NODES}N}"
mkdir -p "$OUTDIR"
{
    echo "study $STUDY, job $JOBID: $NODES GPU nodes, $(date)"
    echo "nodes: ${SLURM_JOB_NODELIST:-?}"
    echo "nccl-tests ${NCCL_TESTS_VERSION:-?}, NCCL from ${NCCL_TESTS_NCCL_HOME:-?}"
    echo "GPU_MAP=$GPU_MAP MPICH_GPU_SUPPORT_ENABLED=$MPICH_GPU_SUPPORT_ENABLED"
    env | grep -E '^(NCCL|FI|CXI|MPICH_OFI)_' | sort | sed 's/^/  /'
    module list 2>&1 | sed 's/^/  /'
} > "$OUTDIR/job_${JOBID}.info" 2>&1
if [ "${DRYRUN:-0}" != 1 ] && [ ! -s "$OUTDIR/gpu_topology.txt" ]; then
    srun -N 1 -n 1 --gpus-per-node=4 --gpu-bind=none nvidia-smi topo -m > "$OUTDIR/gpu_topology.txt" 2>&1 || true
fi
nccl_sweep
