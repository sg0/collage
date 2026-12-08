#!/bin/bash
# nccl_sweep.sh -- the NCCL baseline sweep (nccl-tests), sourced by
# nccl_baseline_gpu.sbatch. It mirrors collage_sweep.sh, so the two results
# line up in plots/plot_collage.py:
#   - the same knobs where they mean the same thing (COLLS, TYPES, OPS, ROOT,
#     LAYOUTS, ITERS/WARMUP, STEP_MIN/SAFETY_MIN, FORCE, DRYRUN, OUTDIR, ...)
#   - message sizes in collage's meaning of "size" (per rank for allgather,
#     gather, scatter, alltoall, reduce_scatter[_block]; the message for the
#     others); the script converts them to nccl-tests' -b/-e
#   - the same node settings as the collage GPU studies (4 ranks per node,
#     -c 32 --cpu-bind=cores, all GPUs visible, local rank i on GPU_MAP[i])
#   - one step = one srun of one nccl-tests binary = one (collective, layout,
#     type, op) case over all sizes; resumable (a step with a CSV is skipped),
#     time-aware, recorded in manifest.tsv
#
# Each step writes nccl-tests' JSON (-J) and stdout, then converts them with
# tools/nccl2collage.py to a collage CSV (algorithm "nccl") in raw/.
#
# Collectives without an nccl-tests counterpart (allgatherv, alltoallv with
# collage's distributions, barrier) are skipped. NCCL's ReduceScatter has equal
# counts, so it stands for both reduce_scatter_block and reduce_scatter.

: "${COLLAGE_HOME:?set COLLAGE_HOME}"
NCCL_TESTS_BIN="${NCCL_TESTS_BIN:-$COLLAGE_HOME/bin/nccl-tests}"
NODES="${NODES:-${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}}"
JOBID="${SLURM_JOB_ID:-local$$}"
PPN=4
CORES_PER_NODE=64

COLLS="${COLLS:-allreduce reduce bcast allgather alltoall reduce_scatter reduce_scatter_block gather scatter}"
TYPES="${TYPES:-double}"
OPS="${OPS:-sum}"                       # sum prod max min avg (collage's user ops have no NCCL form)
ROOT="${ROOT:-0}"
LAYOUTS="${LAYOUTS:-world}"           # world node cross group:M (the --split-mask layouts NCCL_TESTS_SPLIT can express)
MIN_BYTES="${MIN_BYTES:-}"            # collage sizes; default: 8 B (16 B for per-rank sizes: nccl-tests' alignment)
MAX_BYTES="${MAX_BYTES:-4M}"          # collage's algos study goes to 4M; NCCL's interesting range is larger
FACTOR="${FACTOR:-2}"
MAX_BUF="${MAX_BUF:-8G}"              # cap on nccl-tests' largest buffer per GPU (A100: 40 GB)
ITERS="${ITERS:-50}"; WARMUP="${WARMUP:-5}"
CHECK="${CHECK:-0}"                   # 1: nccl-tests checks every result (-c 1)
PER_ITER="${PER_ITER:-1}"             # 1: -I 1, per-iteration timing (min/max columns)
PLACE="${PLACE:-out}"                 # out | in | best: out-of-place (as collage), in-place, or the faster
NCCL_EXTRA_ARGS="${NCCL_EXTRA_ARGS:-}"  # passed to every nccl-tests run, e.g. "-R 1" (registered buffers)
STEP_MIN="${STEP_MIN:-20}"; SAFETY_MIN="${SAFETY_MIN:-2}"
DRYRUN="${DRYRUN:-0}"; FORCE="${FORCE:-0}"
ALLOW_SOCKET="${ALLOW_SOCKET:-0}"     # 1: run even if NCCL falls back to TCP sockets
STUDY="${STUDY:-nccl}"
OUTDIR="${OUTDIR:-${SCRATCH:-$PWD}/collage_study/${STUDY}/gpu_${NODES}N}"
export GPU_MAP="${GPU_MAP:-3,2,1,0}"

declare -A NCCL_BIN=([allreduce]=all_reduce_perf [reduce]=reduce_perf [bcast]=broadcast_perf
                     [allgather]=all_gather_perf [alltoall]=alltoall_perf [gather]=gather_perf
                     [scatter]=scatter_perf [reduce_scatter]=reduce_scatter_perf
                     [reduce_scatter_block]=reduce_scatter_perf)
declare -A NCCL_TYPE=([double]=double [float]=float [float16]=half [bfloat16]=bfloat16 [float8_e4m3]=f8e4m3
                      [float8_e5m2]=f8e5m2 [int8]=int8 [uint8]=uint8 [int32]=int32 [uint32]=uint32
                      [int64]=int64 [uint64]=uint64)
PER_RANK=" allgather gather scatter alltoall reduce_scatter reduce_scatter_block "
REDUCTIONS=" allreduce reduce reduce_scatter reduce_scatter_block "

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

remaining_seconds() {
    local left
    [ -n "${SLURM_JOB_ID:-}" ] || { echo 999999999; return; }
    left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1)
    case "$left" in ""|UNLIMITED|NOT_SET|INVALID) echo 999999999; return ;; esac
    local d=0 h=0 m=0 s=0 rest="$left"
    if [[ "$rest" == *-* ]]; then d="${rest%%-*}"; rest="${rest#*-}"; fi
    IFS=: read -r -a p <<< "$rest"
    case ${#p[@]} in 3) h=${p[0]}; m=${p[1]}; s=${p[2]} ;; 2) m=${p[0]}; s=${p[1]} ;; 1) s=${p[0]} ;; esac
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}

# 4K, 16M, 2G, 1000 -> bytes
to_bytes() {
    local v=${1^^} m=1
    case "$v" in *K) m=1024; v=${v%K} ;; *M) m=$((1024 ** 2)); v=${v%M} ;; *G) m=$((1024 ** 3)); v=${v%G} ;; esac
    echo $(( v * m ))
}

# layout -> "NCCL_TESTS_SPLIT value|groups", or "-" when NCCL_TESTS_SPLIT cannot express it.
# Same groups as collage's --split-mask layouts (scripts/README.md, Layouts):
#   node    = one group per node      : color = rank / PPN
#   cross   = one rank per node       : color = rank % PPN
#   group:M = M consecutive ranks     : color = rank / M
layout_split() {
    local name=$1 ranks=$(( NODES * PPN )) arg="${1#*:}"
    case "$name" in
        world)   echo "|1" ;;
        node)    [ "$NODES" -ge 2 ] && echo "DIV $PPN|$NODES" || echo "-" ;;
        cross)   [ "$NODES" -ge 2 ] && echo "MOD $PPN|$PPN" || echo "-" ;;
        group:*) [ "$arg" -ge 2 ] && [ "$arg" -lt "$ranks" ] && [ $(( ranks % arg )) -eq 0 ] \
                     && echo "DIV $arg|$(( ranks / arg ))" || echo "-" ;;
        *)       echo "-" ;;
    esac
}

# Check, once per job, that NCCL uses the Slingshot plugin (libfabric/OFI) rather
# than falling back to TCP sockets, which would make a meaningless baseline.
net_check() {
    local lg="$OUTDIR/logs/nccl_net_check.log"
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET srun -N "$NODES" -n $(( NODES * PPN )) --ntasks-per-node=$PPN \
        -c 32 --cpu-bind=cores --gpus-per-node=4 --gpu-bind=none -t 5 \
        "$COLLAGE_HOME/scripts/nccl_gpu_map.sh" "$NCCL_TESTS_BIN/all_reduce_perf" -b 1M -e 1M -n 2 -w 1 -c 1 > "$lg" 2>&1
    local rc=$?
    local net; net=$(grep -m1 -oE "Using network .*" "$lg" | sed 's/^Using network //')
    log "NCCL network: ${net:-unknown} (rc=$rc, $lg)"
    grep -m1 -E "NCCL version" "$lg" | sed 's/^/    /'
    if [ "$rc" -ne 0 ]; then log "the NCCL check run failed: see $lg"; return 1; fi
    if [ "$NODES" -ge 2 ] && [[ "${net:-}" == Socket* ]] && [ "$ALLOW_SOCKET" != 1 ]; then
        log "NCCL fell back to TCP sockets: check the nccl module (AWS OFI plugin). ALLOW_SOCKET=1 runs anyway."
        return 1
    fi
    return 0
}

nccl_sweep() {
    mkdir -p "$OUTDIR/raw" "$OUTDIR/logs" "$OUTDIR/json"
    local manifest="$OUTDIR/manifest.tsv"
    [ -f "$manifest" ] || printf 'job\tstatus\trc\tseconds\tcsv\tcommand\n' > "$manifest"
    local ranks=$(( NODES * PPN )) planned=0 ran=0 skipped=0 failed=0 stopped=0
    local max_buf; max_buf=$(to_bytes "$MAX_BUF")

    log "NCCL baseline: $NODES GPU nodes ($ranks ranks), job $JOBID"
    log "  tests  : $NCCL_TESTS_BIN (${NCCL_TESTS_VERSION:-?})"
    log "  output : $OUTDIR"
    log "  layouts: $LAYOUTS   colls: $COLLS"

    if [ "$DRYRUN" != 1 ]; then net_check || { log "stopping"; return 1; }; fi

    for layout in $LAYOUTS; do
        local ls; ls=$(layout_split "$layout")
        if [ "$ls" = "-" ]; then log "skip layout $layout (not expressible with NCCL_TESTS_SPLIT, or does not fit)"; continue; fi
        local split=${ls%|*} groups=${ls#*|} n=$(( ranks / ${ls#*|} ))
        for coll in $COLLS; do
            local bin=${NCCL_BIN[$coll]:-}
            if [ -z "$bin" ]; then log "skip $coll (no nccl-tests counterpart)"; continue; fi
            [ -x "$NCCL_TESTS_BIN/$bin" ] || { log "skip $coll: $NCCL_TESTS_BIN/$bin not built"; continue; }
            local ops="-"; [[ "$REDUCTIONS" == *" $coll "* ]] && ops=$OPS
            for type in $TYPES; do
            local nt=${NCCL_TYPE[$type]:-}
            if [ -z "$nt" ]; then log "skip type $type (no NCCL type)"; continue; fi
            for op in $ops; do
                case "$op" in -|sum|prod|max|min|avg) ;; *) log "skip op $op (no NCCL form)"; continue ;; esac
                planned=$((planned + 1))
                local name="${coll}__gpu__ppn${PPN}__${layout//:/-}__${type}__${op}__nccl"
                local csv="$OUTDIR/raw/${name}.csv" lg="$OUTDIR/logs/${name}.log" js="$OUTDIR/json/${name}.json"
                if [ "$FORCE" != 1 ] && [ -s "$csv" ]; then skipped=$((skipped + 1)); continue; fi

                # collage sizes -> nccl-tests sizes (S); per-rank collectives: times the group size
                local lo hi mult=1
                [[ "$PER_RANK" == *" $coll "* ]] && mult=$n
                lo=$(to_bytes "${MIN_BYTES:-$([[ "$PER_RANK" == *" $coll "* ]] && echo 16 || echo 8)}")
                hi=$(to_bytes "$MAX_BYTES")
                lo=$(( lo * mult )); hi=$(( hi * mult ))
                # largest buffer nccl-tests allocates is about S (x2 out-of-place): keep within MAX_BUF
                while [ "$hi" -gt "$max_buf" ] && [ "$hi" -gt "$lo" ]; do hi=$(( hi / FACTOR )); done

                local args=(-b "$lo" -e "$hi" -f "$FACTOR" -g 1 -n "$ITERS" -w "$WARMUP" -c "$CHECK"
                            -d "$nt" -r "$ROOT" -a 1 -J "$js")
                [ "$op" != "-" ] && args+=(-o "$op")
                [ "$PER_ITER" = 1 ] && args+=(-I 1)
                # shellcheck disable=SC2206
                args+=($NCCL_EXTRA_ARGS)
                local cmd=(srun -N "$NODES" -n "$ranks" --ntasks-per-node=$PPN -c 32 --cpu-bind=cores
                           --gpus-per-node=4 --gpu-bind=none -t "$STEP_MIN" "$COLLAGE_HOME/scripts/nccl_gpu_map.sh" "$NCCL_TESTS_BIN/$bin" "${args[@]}")
                local envs=(); [ -n "$split" ] && envs=(env "NCCL_TESTS_SPLIT=$split")

                if [ "$DRYRUN" = 1 ]; then printf '%q ' "${envs[@]}" "${cmd[@]}"; echo; continue; fi
                local left; left=$(remaining_seconds)
                if [ "$left" -lt $(( (STEP_MIN + SAFETY_MIN) * 60 )) ]; then
                    log "stopping: $((left / 60)) min left, a step may take $STEP_MIN min (resubmit to resume)"
                    stopped=1; break 4
                fi
                log "run [$ranks ranks, $groups group(s) of $n] $name"
                rm -f "$js"
                local t0=$SECONDS rc=0
                "${envs[@]}" "${cmd[@]}" > "$lg" 2>&1 || rc=$?
                local dt=$(( SECONDS - t0 )) status=ok
                if [ "$rc" -eq 0 ]; then
                    local src="$js"; [ -s "$js" ] || src="$lg"   # older nccl-tests: parse stdout
                    python3 "$COLLAGE_HOME/tools/nccl2collage.py" "$src" -c "$coll" -o "$csv" \
                        --nodes "$NODES" --ppn "$PPN" --groups "$groups" --layoutname "$layout" --place "$PLACE" \
                        --tag "job=$JOBID;study=$STUDY;nodetype=gpu;layoutname=$layout" \
                        --note "nccl-tests ${NCCL_TESTS_VERSION:-?}" >> "$lg" 2>&1 || rc=$?
                fi
                if [ "$rc" -ne 0 ]; then
                    status=fail; failed=$((failed + 1))
                    grep -qiE "time limit|due to time" "$lg" && status=timeout
                    rm -f "$csv"
                    log "  -> $status (rc=$rc), see $lg"
                fi
                ran=$((ran + 1))
                printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$JOBID" "$status" "$rc" "$dt" "${csv##*/}" \
                    "$(printf '%q ' "${envs[@]}" "${cmd[@]}")" >> "$manifest"
            done; done
        done
    done
    if [ "$DRYRUN" = 1 ]; then log "dry run: $planned steps planned ($skipped already done)"; return 0; fi
    log "done: $planned planned, $ran run ($failed failed), $skipped already complete$([ $stopped = 1 ] && echo ', stopped early: resubmit to continue')"
}
