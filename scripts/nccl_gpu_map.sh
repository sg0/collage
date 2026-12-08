#!/bin/bash
# nccl_gpu_map.sh CMD [ARGS...] -- run CMD with the visible GPUs reordered by
# GPU_MAP, so that nccl-tests (local rank i -> device i) puts local rank i on
# GPU GPU_MAP[i], as collage's --gpu-map does. Slurm sets CUDA_VISIBLE_DEVICES
# for each step, so the order has to be applied inside the task. All GPUs stay
# visible, so NCCL still finds NVLink between them.
if [ -n "${GPU_MAP:-}" ]; then
    IFS=, read -r -a vis <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    IFS=, read -r -a map <<< "$GPU_MAP"
    if [ "${#vis[@]}" -eq "${#map[@]}" ]; then
        out=()
        for i in "${map[@]}"; do out+=("${vis[$i]}"); done
        CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${out[*]}")
        export CUDA_VISIBLE_DEVICES
    fi
fi
exec "$@"
