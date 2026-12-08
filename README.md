# COLLAGE — COLLective AlGorithm bEnchmark

`collage` benchmarks the collective algorithms from Open MPI's `coll/base`
component (commit `ec987ee891f9d9b91f21edde9eab3f991634f57d`). Each algorithm
is re-implemented as a sequence of sends, receives and local reductions, and a
transport layer carries the messages: MPI by default (CUDA-aware with `--gpu`),
or a stream-triggered or device-initiated one-sided transport (`--transport`).
You pick one collective, and `collage` times every algorithm for it (plus the
MPI library's own collective as a baseline) over a range of message sizes. By
default the range is 0 B to 4 MiB in powers of two. It can optionally check
each result against an exact reference.

The algorithm set is the one in the original headers. No algorithms were added.

I would like to acknowledge the implicit generosity and dedication of the MPI 
implementers, researchers, and, broadly the MPI Forum for continuing to steer 
HPC ahead.

## Layout

| file | contents |
|---|---|
| `utils.hpp` | type map, reduction ops, `CollBase` (dup'ed communicator, large-count-aware send/receive wrappers over the transport layer, local reductions), port of `coll_base_topo.c` (binary/k-ary, binomial, in-order binomial, in-order binary, k-nomial and chain trees) |
| `verify.hpp` | deep verification: per-step reduction checks, per-message checksums and their exchange, fault injection (`--check-steps`, `--check-msgs`, `--inject`) |
| `wire.hpp` | wire accounting: bytes each rank sends per call, counted in one untimed call (wirebw, traffic factor) |
| `trace.hpp`, `replay.hpp` | communication traces: recording (`--trace`), the trace format, and the host-driven replayer (`--replay`) |
| `allgather.hpp` … `scatter.hpp` | one class template per collective, `Coll<T>`, one member function per algorithm |
| `transport.hpp` | transport layer: how the algorithms' messages are issued — plain (CUDA-aware) MPI, stream-triggered through MPICH's, NVIDIA MPI-ACX's or Cray MPICH's enqueue APIs, or device-initiated one-sided UCX or NVSHMEM (`--transport`) |
| `onesided_transport.hpp`, `onesided_proto.hpp`, `onesided_device_ops.hpp`, `onesided_device.cu` | `--transport ucp` and `--transport shmem`: the device-initiated one-sided engine (host setup per back end: UCX or NVSHMEM), shared layouts, the GPU protocol (one copy, a few primitives per back end), and its kernels |
| `memory.hpp` | memory layer: host/GPU space, `Buf<T>` temporaries with a caching device allocator, overlap-safe copies, reduction dispatch |
| `gpu_ops.hpp`, `gpu_reduce.cu` | element-wise reduction operators and their CUDA kernels (built with `make CUDA=1`) |
| `lowp.hpp` | float16, bfloat16, float8_e4m3, float8_e5m2: storage types and their conversions (host and device) |
| `collage_op_plugin.h`, `examples/op_plugin_absmax.cu` | plugin ABI for custom reduction operators with a CUDA kernel (`-o plugin:PATH`), and a complete example |
| `bench.hpp` | one runner per collective (buffers, init, native reference, verification), the sweep/timing harness, CSV output |
| `bench.cpp` | command-line driver, runtime datatype dispatch |
| `tools/collage2goal.py`, `tools/collage2dumpi.py`, `tools/collage_trace.py` | trace converters for network simulators: GOAL (LogGOPSim, ATLAHS) and SST DUMPI (SST/macro), and the trace reader they share |
| `tools/nccl2collage.py` | nccl-tests results (JSON or stdout) → collage CSV rows (algorithm `nccl`), the NCCL baseline in the plots |
| `scripts/` | Slurm job scripts for parameter studies on NERSC Perlmutter (see [scripts/README.md](scripts/README.md)) |
| `plots/plot_collage.py` | seaborn figures from the CSV output of those studies (or any `--csv` file) |

The headers can also be used on their own:

```c++
#include "allreduce.hpp"
Allreduce<float> ar(MPI_COMM_WORLD);          // dups the communicator
ar.ring(sbuf, rbuf, count, MPI_SUM);           // or any MPI_Op, including user ops
```

## Build

```bash
make                    # uses mpicxx, C++17
make MPICXX=CC          # e.g. Cray wrappers
make NO_LARGE_COUNT=1   # MPI-3 libraries without MPI_Send_c & co.
make CUDA=1             # GPU buffers (--gpu); needs nvcc and a CUDA-aware MPI
make CUDA=1 CUDA_HOME=/opt/cuda CUDA_ARCH=-arch=sm_90
make CUDA=1 ST=cray     # + stream-triggered transport, see "Stream-triggered transports"
make CUDA=1 ST=mpich    #   (one of cray, mpich, acx per binary; mpi is always there)
make CUDA=1 ST=acx ACX_HOME=$HOME/mpi-acx CUDA_ARCH=-arch=sm_80
make CUDA=1 ST=ucp UCX_HOME=/opt/ucx CUDA_ARCH=-arch=sm_90   # device-initiated UCX (--transport ucp)
make CUDA=1 ST=nvshmem NVSHMEM_HOME=/opt/nvshmem CUDA_ARCH=-arch=sm_90   # device-initiated NVSHMEM (--transport shmem)
```

With an MPI-4 library, all counts go through the `MPI_*_c` large-count calls.
This means `size × 4 MiB` buffers work at any scale. Without MPI-4, any count
above `INT_MAX` raises an error.

## Run

```bash
# all allreduce algorithms, 0..4 MiB, float sum, verified against MPI_Allreduce
mpirun -np 128 ./collage -c allreduce -t float -o sum --check

# a non-builtin and a non-commutative reduction
mpirun -np 128 ./collage -c reduce -o user
mpirun -np 128 ./collage -c reduce -o user_nc

# a few bcast algorithms with a segment-size sweep (one column per value)
mpirun -np 256 ./collage -c bcast -a binomial,pipeline,knomial,native -s 0,8K,64K -k 2,4

# irregular alltoallv counts, explicit sizes, statistics to CSV
mpirun -np 64 ./collage -c alltoallv --vdist random --sizes 0,64,1K,64K,1M,4M --csv a2av.csv

# correctness only (fast, good for CI); exit status 2 on any mismatch
mpirun -np 7 ./collage -c reduce_scatter -o user_nc --check-only

./collage --list        # collectives, algorithms and the tunables each one uses
./collage --help
```

### Options

| option | meaning | default |
|---|---|---|
| `-c NAME` | collective: `allgather allgatherv allreduce alltoall alltoallv barrier bcast gather reduce reduce_scatter reduce_scatter_block scatter` | – |
| `-a LIST` | algorithms to run (`native` = the MPI library's collective) | all + native |
| `-t TYPE` | `int8 uint8 int16 uint16 int32 uint32 int64 uint64 float double`, and the low-precision `float16` (`half`, `fp16`), `bfloat16` (`bf16`), `float8_e4m3` (`float8`, `fp8`), `float8_e5m2` (see [Low-precision types](#low-precision-types)) | `double` |
| `-o OP` | `sum prod max min land lor lxor band bor bxor user user_nc`, or `plugin:PATH` (a custom operator with an optional CUDA kernel) | `sum` |
| `-m / -M / -f` | min bytes / max bytes / geometric factor | `0 / 4M / 2` |
| `--sizes LIST` | explicit sizes (overrides `-m/-M/-f`), e.g. `0,8,1K,4M` | – |
| `-r R` | root of `bcast reduce gather scatter` | `0` |
| `-s LIST` | segment size in bytes (`0` = no segmentation) | `0` |
| `--fanout LIST` | chains for `chain` algorithms | `4` |
| `-k LIST` | radix for `knomial` / `k_bruck` | `4` |
| `--max-reqs LIST` | outstanding-request limit (`0` = unlimited) | `0` |
| `--first-seg LIST` | first segment for gather `linear_sync` | `1K` |
| `--vdist D` | counts of the v-collectives: `uniform`, `random` (mean = size), `linear` | `uniform` |
| `-i / -w` | timed / warm-up iterations | `100 / 10` |
| `--iters-large / --warmup-large / --large` | same, for messages above `--large` | `20 / 5 / 64K` |
| `--max-mem B` | skip cases whose buffers exceed `B` per rank | `2G` |
| `--check`, `--check-only` | verify every algorithm's result (and time / don't time); on failure, print a rank × block error map | off |
| `--check-ref R` | `analytic` (computed from every rank's generated inputs, independent of MPI) or `native` (what the native collective produces) | `analytic` |
| `--check-steps` | also verify every local reduction step against a host reference: names the rank and step that computed wrong | off |
| `--check-msgs` | also checksum every message at both ends and compare per pair after the call: names the link that corrupted data | off |
| `--check-iters N` | also verify every Nth timed iteration (restaged and compared outside the timed region) | off |
| `--trace DIR` | record every algorithm, one call per size, to `DIR/rank-NNNNN.trace` (created if missing) | off |
| `--trace-times` | with `--trace`: also record each operation's start and end (ns), for the simulator converters | off |
| `--replay DIR` | run the recorded traces instead of the algorithms, as variants `replay:ALGO`, on this run's transport and memory space | off |
| `--inject SPEC` | deliberately corrupt `reduce:RANK:K[:ELEM]` (the K-th local reduction on RANK) or `msg:SRC:DST:K[:BYTE]` (the K-th message from SRC received on DST), to test the checks | off |
| `--bw LIST` | tables after the latency table, comma list of `alg`, `bus` (busbw), `wire` (wirebw), `traffic`; or `all`, `none` | `bus,wire` |
| `--no-wire` | do not count wire bytes (skips the one untimed counted call per cell) | off |
| `--csv FILE` | `avg/min/max` µs, algorithm and bus bandwidth per (variant, size) | – |
| `--split-mask M[:K\|:p]` | run on N/M concurrent communicators of M ranks; members consecutive, K apart, or randomised by p (see below) | off |
| `--gpu` | user buffers and all algorithm temporaries in GPU memory (needs `make CUDA=1`, CUDA-aware MPI) | off |
| `--gpu-reduce MODE` | local reductions on GPU data: `kernel`, `mpi` or `host` (see below) | `kernel` |
| `--assume-cuda-aware` | use device buffers even if the library does not report CUDA awareness | off |
| `--transport T` | with `--gpu`: `mpi` (CUDA-aware MPI, host-driven), stream-triggered `cray`, `mpich`, `acx`, or device-initiated one-sided `ucp`, `shmem` (needs a binary built with `ST=T`; `shmem` with `ST=nvshmem`) | `mpi` |
| `--st-peers P` | stream-triggered and one-sided transports: `inter` = queue only messages to other nodes, `all` = every message | `inter` (`ucp`, `shmem`: `all`) |
| `--mpich-progress-thread` | `--transport mpich`: start MPICH's stream progress thread | off |
| `--thread-multiple` | initialise MPI with `MPI_THREAD_MULTIPLE` for the plain transport too | off |
| `--ucp-heap BYTES` (`--shmem-heap`) | `--transport ucp`/`shmem`: device arena per rank, registered with UCX or on the NVSHMEM symmetric heap (all buffers live in it) | `4G` |
| `--ucp-slots R` (`--shmem-slots`) | `--transport ucp`/`shmem`: receives in flight per peer (receiver-ready ring depth) | `16` |
| `--ucp-timeout S` (`--shmem-timeout`) | `--transport ucp`/`shmem`: GPU-side timeout, reported as an error instead of a hang | `60` |

Tunable options take comma-separated lists. An algorithm that uses a tunable
gets one column per value, labelled for example `knomial[seg=8K,k=2]`.

### What "size" means

| collective | message size is … |
|---|---|
| bcast | bytes broadcast |
| reduce, allreduce | bytes reduced on each rank |
| allgather, gather | bytes contributed by each rank |
| scatter, reduce_scatter_block | bytes received by each rank |
| alltoall | bytes sent to each peer |
| alltoallv, allgatherv, reduce_scatter | *average* bytes per block (`--vdist`) |
| barrier | no data (single row) |

Sizes are rounded down to whole elements of `-t`.

### Output

```
# bytes      nonoverlapping recursivedoubling         ring ring_segmented ...  native
0                     81.18             60.15        44.66          44.99 ...   22.31
8                     83.69             45.86        42.88          54.85 ...   46.81
```

Each cell is the mean latency in µs, averaged over ranks (OSU convention). The
CSV file also has the min and max over ranks. Other cell values:

* `n/a`: the algorithm can't run in this configuration. Examples are
  `two_procs` on more than 2 ranks, or a commutative-only algorithm with
  `-o user_nc`. The reason is printed below the table.
* `skip`: the case would exceed `--max-mem`.
* `FAIL:...`: `--check` found wrong results.

### Bandwidth: algbw and busbw

After the latency table, collage prints the bus bandwidth of every cell in
GB/s. It follows the definitions of
[nccl-tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md):

* `algbw = S / time`, where S is the data the collective is defined over (below).
* `busbw = algbw * factor`. The factor turns algbw into the rate each rank's
  link must sustain under an optimal algorithm. Busbw can therefore be
  compared with the hardware's peak bandwidth, and across collectives and
  rank counts. Algbw drops as ranks are added even when the links are
  saturated.

| collective | S | busbw factor |
|---|---|---|
| allreduce | bytes reduced per rank | 2(n-1)/n |
| reduce_scatter, reduce_scatter_block | bytes received per rank × n (each rank's input) | (n-1)/n |
| allgather, allgatherv | bytes contributed per rank × n (the result) | (n-1)/n |
| alltoall, alltoallv | bytes sent to each peer × n (each rank's send buffer) | (n-1)/n |
| gather, scatter | bytes per rank × n (the root's buffer) | (n-1)/n |
| bcast, reduce | bytes broadcast / reduced | 1 |
| barrier | – | – |

n is the number of ranks in the communicator (the group size with
`--split-mask`). For the `v` variants, S uses the average size per rank
(`--vdist`). The factor depends only on the collective and n, never on the
algorithm or the reduction operation. So within a table, busbw ranks the
algorithms exactly as latency does, and an algorithm moving more data than
the optimum (e.g. linear, or `allgather_reduce`) shows a lower busbw.

#### Wire bandwidth and traffic factor (per algorithm)

Busbw says what an optimal algorithm would need; it does not say what an
algorithm actually put on the network. For that, collage counts the bytes
each rank sends to every other rank in one extra, untimed call per
(algorithm, size), before the warmup. What a rank receives is what the
others sent it, so no receive counting is needed. Messages to self are not
counted.

* **port bytes:** for each rank, the larger of the bytes it sent and the
  bytes it received. The count is per direction because links are
  full-duplex.
* **wire bytes:** the port bytes of the busiest rank.
* `wirebw = wire bytes / time`: how hard this algorithm drove the busiest
  port. Compare it with the link's peak in one direction.
* `traffic = wire bytes / S`: how much data the algorithm moves, relative to
  S. It depends only on the algorithm, its tunables, n and the root, not on
  timing. For allreduce at n = 8 it is 1.75 for `ring` and
  `redscat_allgather` (the optimum, equal to busbw's factor), 3 for
  `recursivedoubling` (log₂n) and 7 for `linear` (the root's port).

Read them next to busbw, not instead of it. An algorithm that moves
redundant data can show a high wirebw while finishing later; its traffic
factor shows why. As a guide:

| busbw | wirebw | meaning |
|---|---|---|
| near the link peak | near the link peak | bandwidth-optimal and saturating |
| low | near the link peak | the network is busy with extra traffic |
| low | low | bound by latency or synchronisation |

Sequential phases add up on the port. `nonoverlapping` allreduce (binomial
reduce, then binomial bcast) has traffic 3 = log₂8 per direction, while its
time has 2·log₂n·S of serialised transfers (COST_MODEL.md's β column
counts time on the critical path, not volume).

The counted call is the only place counting happens. In the timed iterations
the send wrappers test one flag that is off, so the timings are unaffected.
Native MPI is not counted (its traffic is invisible to collage) and shows `-`.
`--no-wire` skips the counted call.

#### Choosing the tables

`--bw` takes a comma list of `alg`, `bus`, `wire` and `traffic`, or `all` or
`none`. The default is `bus,wire`. The header states S, busbw's factor and,
with counting on, the wirebw definition.

With `--csv FILE`, one row per (algorithm variant, size) is written. It
includes:

* `algbw_MBps` and `busbw_MBps`;
* summed over the groups, `aggbw_MBps` and `aggbusbw_MBps`. Without
  `--split-mask` they equal the per-group values;
* `wire_bytes` and `wire_inter_bytes`. The second is the busiest port
  counting only messages to and from other nodes;
* `traffic`, `wirebw_MBps` and `aggwirebw_MBps`. The wire columns are empty
  for native MPI and with `--no-wire`.

A variant
label that names several swept tunables, such as `chain[seg=8K,fo=4]`,
contains commas and is quoted (RFC 4180), so CSV readers such as pandas read it
as one field.

The harness uses MPI collectives only for synchronisation (a barrier before
each timed iteration), statistics, and the `--check` bookkeeping. The
algorithms themselves only send and receive (through the transport layer),
use derived datatypes, and reduce locally.

### Concurrent groups (`--split-mask`)

```bash
# 32 ranks -> 4 communicators of 8 ranks, 4 rings running at the same time
mpiexec -n 32 ./collage -c allgather -a ring --split-mask=8       # consecutive
mpiexec -n 32 ./collage -c allgather -a ring --split-mask=8:4     # members 4 apart
mpiexec -n 32 ./collage -c allgather -a ring --split-mask=8:0.45  # randomised, p = 0.45
```

`--split-mask M[:K|:p]` splits the N processes into N/M communicators of M
ranks each; M must divide N. Every algorithm then runs on all groups at once.
Each group has its own instance of the collective, so `ring` gives N/M
independent rings and a rooted collective has one root per group. Think of the
ranks as laid out in a straight line. Which ranks form a group is set by the
optional suffix:

* **`M:K`: fixed stride.** The members of a group are exactly K ranks apart.
  The line is cut into blocks of M·K consecutive ranks, and each block holds K
  interleaved groups: `{b·MK + j + i·K : i = 0..M−1}` for `j = 0..K−1`. N must
  be divisible by M·K. `K = 1` (also what plain `M` means) gives consecutive
  ranks, and `K = N/M` gives `rank % (N/M)`. Example with N = 32 and
  `--split-mask=8:2`: `{0,2,…,14}`, `{1,3,…,15}`, `{16,18,…,30}`,
  `{17,19,…,31}`.
* **`M:p`: randomised members, p ∈ [0, 1].** The group size stays M, but the
  members are reshuffled from the consecutive layout. The tool performs about
  p·N/2 swaps. Each swap exchanges two not-yet-moved ranks from different
  groups that are at most `R = M·(N/M)^p` apart on the line. As a result,
  about a fraction p of all members end up outside their consecutive group:
  `8:0.5` is a 50-50 chance per member. Low p keeps groups nearly
  consecutive, and a foreign member typically comes from the adjoining group
  (at most about two groups away). High p moves almost every rank, over
  distances up to the whole line. This differs from `M:K`, where the distance
  between members is fixed. p is told apart from K by its decimal point:
  `8:1` is stride 1, `8:1.0` is p = 1, and `8:0.0` is the consecutive layout.
  The layout is drawn with `--seed` (default 42) on rank 0 and broadcast, so a
  given seed always reproduces the same groups.

Every run, with or without `--split-mask`, starts with a group-layout report.
Without the option, the report describes a single group of all N ranks on
`MPI_COMM_WORLD`:

```
# groups       : 4 concurrent communicators of 8 ranks, members 4 ranks apart (--split-mask 8:4)
# layout       : 4/4 groups non-consecutive, 75% of ranks outside their consecutive group,
#                mean member gap 4.00, max group span 28
# nodes        : 4 nodes, 8 ranks per node, block placement (consecutive ranks share a node)
#                each group spans 4..4 nodes (mean 4.00); 0/4 groups are intra-node
#   group 0    : {0,4,8,12,16,20,24,28}  (4 nodes)
#   ...
```

The report contains:

* how the groups were formed;
* how far the layout is from consecutive: the number of non-consecutive
  groups, the fraction of ranks outside their consecutive group, the mean gap
  between neighbouring members and the largest group span;
* how the ranks sit on nodes: the node count, ranks per node, and whether
  the launcher placed ranks in blocks or round-robin;
* how many nodes each group spans, and how many groups stay inside one node;
* the first four groups' members, each with its node count.

Nodes are identified by host name (`MPI_Get_processor_name`). The report shows
how a given layout interacts with the launcher's placement. For example,
`8:4` spreads every group over 4 nodes with block placement, but keeps each
group on a single node with round-robin placement.

Inside a group, ranks are ordered by world rank, and `--root` is the rank
*within* a group.

* All groups start each timed iteration together: the barrier before every
  iteration is on `MPI_COMM_WORLD`. The groups therefore contend for the
  network and shared links, which is the point of the mode.
* **Latency table:** a group's latency is the mean over its ranks. Each cell
  is the mean of that over the groups.
* **Aggregate bandwidth tables** (after the per-group bandwidth tables,
  following `--bw`): the sum over groups of the group's busbw, wirebw or
  algbw (`S / group latency`), in GB/s.
* **CSV:** adds `groups`, `group_ranks`, `layout` (`consecutive`, `stride=K`
  or `random:p=P:seed=S`), `group_min_us` / `group_max_us` (the fastest and
  slowest group) and the `agg*` bandwidth columns.
* `--check` verifies every group's result; deep-check findings and the error
  map are labelled `group G:`.

How groups map onto nodes depends on how the launcher places ranks. For
example, with 8 ranks per node packed by core, `--split-mask 8` puts each
group inside one node, `--split-mask 8:K` with K ≥ 8 spreads each group over
8 nodes, and `M:p` gives everything in between.

### GPU buffers (`--gpu`)

```bash
make CUDA=1
mpirun -np 16 ./collage -c allreduce --gpu --check            # device buffers, CUDA reduction kernels
mpirun -np 16 ./collage -c allreduce --gpu --gpu-reduce mpi    # let MPI_Reduce_local reduce device data
mpirun -np 64 ./collage -c allgather -a ring --gpu --split-mask=8
```

With `--gpu`, every buffer an algorithm touches is in GPU memory, not only
the user buffers. MPI calls receive device pointers, which is why the library
must be CUDA-aware. The algorithms are unchanged, but the three things they do
outside MPI are routed through `memory.hpp`:

| what | host build / no `--gpu` | `--gpu` |
|---|---|---|
| temporary buffers (`Buf<T>`) | `new T[n]()` | `cudaMalloc`, served from a caching pool so that per-call temporaries cost no `cudaMalloc` after warm-up |
| local copies (rotations, self blocks, packing) | `memmove` | `cudaMemcpyAsync` + stream sync; overlapping ranges go through a temporary, since `cudaMemcpy` is undefined for overlap |
| local reductions | `MPI_Reduce_local` | `--gpu-reduce`: `kernel` = CUDA kernels for every predefined op × type (default); `mpi` = `MPI_Reduce_local` on device pointers (only if your library supports it); `host` = stage through pinned host memory |

User-defined ops (`-o user`, `-o user_nc`) are always reduced on the host,
because their function is CPU code. The run reports how many local reductions
on rank 0 took each path. Indexed derived datatypes are still passed to MPI
(alltoall `bruck`, allgatherv `bruck`/`neighborexchange`/`basic_default`,
reduce_scatter_block `recursivedoubling`). This relies on the library
supporting non-contiguous datatypes in device memory, which Open MPI and MPICH
do.

* **Which GPU.** Each process uses device `local rank % visible devices`. The
  local rank is read from the launcher's environment before `MPI_Init`
  (`OMPI_COMM_WORLD_LOCAL_RANK`, `MV2_COMM_WORLD_LOCAL_RANK`,
  `MPI_LOCALRANKID`, `PMI_LOCAL_RANK`, `PALS_LOCAL_RANKID`, `SLURM_LOCALID`,
  `FLUX_TASK_LOCAL_ID`), because several CUDA-aware MPIs set up their CUDA
  context inside `MPI_Init`. Otherwise it comes from an `MPI_COMM_TYPE_SHARED`
  split after init. If the launcher binds one GPU per process
  (`CUDA_VISIBLE_DEVICES`, `--gpus-per-task=1`), every process simply uses its
  only visible device. The header names rank 0's device and the source of the
  local rank.
* **CUDA awareness.** The library is asked: Open MPI via
  `MPIX_Query_cuda_support()`, MPICH ≥ 4 via `MPIX_GPU_query_support()`. If
  any rank answers "no", the run stops, because device pointers would crash a
  non-CUDA-aware library. `--assume-cuda-aware` overrides that.
  "Unknown" (no query available) gives a warning and continues.
* **Timing.** With the default transport, every local copy and kernel
  synchronises the stream before returning (stream-triggered transports
  queue them instead, see below), because the next step is usually an MPI call on the same buffer.
  This is the same constraint an MPI library's own GPU path has, so the
  timings include it. Inputs are generated on the host and uploaded, and
  `--check` downloads results. Neither transfer is inside the timed region.
* **Baseline.** `native` passes the same device buffers to the library's own
  collective, i.e. its CUDA-aware path.
* **Memory.** `--max-mem` then limits GPU memory per process. Cached device
  blocks are released before `MPI_Finalize`.
* **Caveats.** Whether the native collective (and therefore `--check`)
  supports a user-defined op on device buffers depends on the library; prefer
  predefined ops on GPUs. The `mpi` reduce mode likewise depends on the
  library accepting device pointers in `MPI_Reduce_local`.

### Stream-triggered transports (`--transport`)

```bash
make CUDA=1 ST=cray                       # Perlmutter (Slingshot), Cray MPICH
srun -N 16 --ntasks-per-node=4 ./collage -c allreduce --gpu --transport cray --check
make CUDA=1 ST=acx ACX_HOME=~/mpi-acx     # InfiniBand/RoCE, e.g. Open MPI / HPC-X
mpirun -np 64 ./collage -c allreduce --gpu --transport acx --check
make CUDA=1 ST=mpich                      # MPICH >= 4.1 built with CUDA (any network)
MPIR_CVAR_CH4_RESERVE_VCIS=1 mpirun -np 64 ./collage -c bcast --gpu --transport mpich
```

By default (`--transport mpi`), the host drives every algorithm. It waits for
each local copy or reduction kernel, then calls CUDA-aware MPI. With a
stream-triggered transport, the algorithm runs **in stream order** instead.
Its sends, receives and waits are queued on the CUDA stream together with the
copies and reduction kernels. The host only queues work, and the GPU stream
(through the library) triggers the communication when it reaches it. The
algorithms themselves are unchanged. All the transport-specific code is in
`transport.hpp`.

| `--transport` | library | API used | typical system |
|---|---|---|---|
| `mpi` | any CUDA-aware MPI | `MPI_Send`, `MPI_Irecv`, … | everywhere (default) |
| `cray` | HPE Cray MPICH | `MPIX_Create_queue`, `MPIX_Enqueue_send/recv`, `MPIX_Enqueue_start` (trigger), `MPIX_Enqueue_wait` | Slingshot 11 (Perlmutter, Frontier) |
| `mpich` | MPICH ≥ 4.1 with CUDA | `MPIX_Stream_create` (bound to the CUDA stream), `MPIX_Stream_comm_create`, `MPIX_{Isend,Irecv,Wait,Waitall}_enqueue` | any MPICH network (UCX on InfiniBand, OFI) |
| `acx` | [NVIDIA MPI-ACX](https://github.com/NVIDIA/mpi-acx) | `MPIX_Init`, `MPIX_{Isend,Irecv,Wait,Waitall}_enqueue` with `MPIX_QUEUE_CUDA_STREAM` | InfiniBand/RoCE with Open MPI, HPC-X, MVAPICH |

* **Only messages to other nodes are queued** (`--st-peers inter`, the
  default). Messages to peers on the same node keep CUDA-aware MPI, which
  moves them with CUDA IPC over NVLink/PCIe. Before such a call, the host waits
  for the stream, because the call may read or write data that queued work is
  still using. `--st-peers all` queues every message. Nodes are identified by
  `MPI_Get_processor_name`. The footer reports, for rank 0, how many messages
  were queued, how many were plain, and how often the host had to wait.
* **Thread level.** All three libraries call MPI from their own threads:
  MPI-ACX's proxy thread, and MPICH's GPU host functions or progress thread.
  collage therefore initialises MPI with `MPI_THREAD_MULTIPLE` whenever a
  stream-triggered transport is selected, and stops if the library provides
  less. `--thread-multiple` gives the plain transport the same thread level,
  for an apples-to-apples baseline.
* **Timing.** The timed region of one call covers queueing everything, then
  waiting for the stream once (`xport::drain()`). Local copies and kernels no
  longer synchronise individually. Only a user-defined op (reduced on the host),
  `--gpu-reduce mpi`/`host`, or a plain on-node call makes the host wait in the
  middle of an algorithm.
* **Mapping of MPI calls.** A blocking send or receive becomes a queued
  isend/irecv plus a queued wait, so the *stream* blocks, not the host.
  `MPI_Ssend` and `MPI_Issend` become standard sends on the queued path, because
  the enqueue APIs have no synchronous mode. Persistent requests (alltoall(v)
  `linear`) are emulated and started as queued isend/irecv. The host cannot see which
  queued operation finishes first, so `MPI_Waitany` (alltoall `linear_sync`)
  makes the stream wait for every active request, then reports the completed
  ones one per call. `linear_sync` therefore advances window by window.
* **Statuses and datatypes.** A queued receive's `MPI_Status` exists only
  once the stream has run, so it is kept by the layer and handed over when an
  algorithm asks for the count, after waiting for the stream. Derived datatypes,
  which some algorithms free right after the call, are duplicated for queued
  operations until the end of the call.
* **Not applicable on the queued path** (reported as `n/a`): barrier `linear`
  (its `MPI_ANY_SOURCE` receive cannot match stream-queued messages). On
  `cray` also bcast `scatter_allgather`, bcast `scatter_allgather_ring` and
  scatter `binomial`, which need receive counts that Cray queues do not report.
  `acx` and `cray` take `int` counts, so cases above `INT_MAX` elements are
  skipped.
* **Library-specific notes.**
  * `cray`: `MPIX_Enqueue_start` triggers everything queued since the previous
    start. collage starts lazily, just before the next wait, copy, kernel or
    host wait, so all the messages of one algorithm step go out with one
    trigger. `MPIX_Enqueue_wait` waits for everything started on a queue. One shared
    queue would therefore make a wait cover operations that must stay
    outstanding: a ring's send would also wait for the next step's
    pre-posted receive, and the ring would deadlock. So every operation gets
    its own queue from a pool. The pool grows to the largest number of
    operations one call issues (e.g. 2(p−1) for a ring allreduce) and is
    reused from call to call. The MPI requests are released at the end of each
    call. Check that your system tolerates that many queues. HPE's man pages show
    HIP streams and are inconsistent about `MPIX_Create_queue`'s arguments.
    If yours differ, override them with
    `-DCOLLAGE_CRAY_CREATE_QUEUE(s,q)=...` / `-DCOLLAGE_CRAY_FREE_QUEUE(q)=...`.
  * `mpich`: MPICH needs a spare VCI for the stream
    (`MPIR_CVAR_CH4_RESERVE_VCIS=1`). MPICH's own tests also use
    `MPIR_CVAR_CH4_ENABLE_STREAM_WORKQ=1 MPIR_CVAR_GPU_HAS_WAIT_KERNEL=1` with
    `--mpich-progress-thread`.
  * `acx`: MPI-ACX is a prototype. Its README says it does not yet guarantee
    MPI's non-overtaking order. Segmented algorithms send several messages
    with the same tag to the same peer, so check with `--check` before trusting
    timings. Build MPI-ACX with partitioned support, and give `CUDA_ARCH` the
    architecture MPI-ACX was built for: its relocatable device code is
    device-linked into collage.
* **Native baseline.** `native` still calls the library's own CUDA-aware
  collective from the host, so every figure compares queued algorithms with the
  host-driven library collective and, via a second run with `--transport mpi`,
  with the same algorithm host-driven. The CSV has a `transport` column (`mpi`,
  `cray`, `mpich`, `acx`, or with `:all` for `--st-peers all`), and
  `plots/plot_collage.py --kind transport` plots the speedup of each transport
  over `mpi`.

### Device-initiated one-sided transports (`--transport ucp`, `--transport shmem`)

```bash
# UCX >= 1.20 built --with-cuda (GDA on ConnectX)
make CUDA=1 ST=ucp UCX_HOME=/opt/ucx CUDA_ARCH=-arch=sm_90
mpirun -np 64 -x UCX_TLS=rc_gda,cuda_ipc,rc,self ./collage -c allreduce --gpu --transport ucp --check

# NVSHMEM (3.x: libnvshmem_host + libnvshmem_device; 2.x: NVSHMEM_LIBS=-lnvshmem)
make CUDA=1 ST=nvshmem NVSHMEM_HOME=/opt/nvshmem CUDA_ARCH=-arch=sm_90
mpirun -np 64 -x NVSHMEM_IB_ENABLE_IBGDA=1 ./collage -c allreduce --gpu --transport shmem --check
```

The stream-triggered transports above still leave MPI, and the host CPU that
progresses it, in the path of every message. These two remove both. After a
bootstrap through MPI, the **GPU issues every transfer and every signal
itself**; the host only launches kernels, and no MPI call and no host progress
happen while a collective runs. They share one protocol and one engine and
differ only in the library underneath (a build-time choice, `ST=ucp` or
`ST=nvshmem`):

| | `ucp` | `shmem` |
|---|---|---|
| library | UCX GPU device API (UCP device API, UCX >= 1.20) | NVSHMEM device API |
| network | GPUDirect-Async (`rc_gda`) on ConnectX InfiniBand/RoCE | IBGDA on ConnectX (`NVSHMEM_IB_ENABLE_IBGDA=1`); otherwise NVSHMEM's proxy transports (IB/RoCE, or libfabric on Slingshot, where a host proxy thread posts the GPU's operations) |
| same node | UCX CUDA-IPC lanes | NVLink/PCIe peer access to the symmetric heap |
| arena | `cudaMalloc` + `ucp_mem_map`, rkeys exchanged once | one `nvshmem_malloc` (symmetric: no keys) |
| "data before signal" | wait for each put to complete, then increment | put-with-signal (`nvshmemx_putmem_signal_nbi_block`), a fence between length and payload, and one `nvshmem_quiet` per pass of the kernel |
| run header | UCX device API generation | NVSHMEM version, `NVSHMEM_REMOTE_TRANSPORT`, `NVSHMEM_IB_ENABLE_IBGDA` |

The algorithms are the same code. Their `send`/`recv`/`isend`/`irecv`/`wait`
become a zero-copy rendezvous made of one-sided operations:

| step | who | operation |
|---|---|---|
| receive posted | receiver GPU | put a receiver-ready descriptor {arena offset, capacity, tag} into the sender's control area, then increment the sender's ready counter |
| send completes | sender GPU | wait for the ready counter, put the length and the payload straight into the receiver's buffer, then increment the receiver's data counter, ordered after both puts |
| receive completes | receiver GPU | wait for the data counter |

* **One arena per rank** (`--ucp-heap`, alias `--shmem-heap`). The device
  memory pool draws from it, so every buffer an algorithm uses (the user
  buffers and all temporaries) is reachable by peers as an offset into the
  peer's arena. There is no per-message registration. `--max-mem` and the
  arena size must agree; the footer reports the arena's peak use. shmem sets
  `NVSHMEM_SYMMETRIC_SIZE` to the arena plus 256 MiB unless it is already set.
* **Matching.** Message k from s to r matches receive k from s at r: both
  sides count in program order. The tag travels with the descriptor and the
  sender checks it, so a mismatch is reported as an error, not silently
  delivered to the wrong buffer. Up to `--ucp-slots` (`--shmem-slots`)
  receives per peer may be in flight; a receiver waits before reusing a ring
  slot. Each communicator (each `CollBase`) has its own control area: two
  counters and four small rings per peer, about 1 KiB per peer with 16 slots.
* **Kernels.** `irecv` launches a receiver-ready kernel at once (so the
  sender is never kept waiting by the receiver's host). `isend` only records
  the operation. `wait`/`waitall` launch one progress kernel, which completes
  whichever of its operations is ready first, like `MPI_Waitall`.
  `MPI_Waitany` follows the stream transports' rule (all active requests,
  reported one per call). Kernels are one block of 128 threads; communication
  calls are block-cooperative (UCX block level, NVSHMEM `*_block`).
* **Derived datatypes** (the indexed types of Bruck & co.) are flattened on
  the host. A pack kernel gathers a send into contiguous arena scratch, and an
  unpack kernel scatters a receive after it completes.
* **Status and errors.** Receive counts (`MPI_Get_count`) come from the
  length the sender put. Tag mismatches, truncation, UCX errors and timeouts
  (`--ucp-timeout`/`--shmem-timeout`, so a protocol deadlock reports instead
  of hanging) are written by the GPU to mapped host memory and raised at the
  end of the call.
* **Peer scope.** All peers, including those on the same node, go through the
  one-sided transport by default. `--st-peers inter` keeps on-node peers on
  CUDA-aware MPI (the host then waits for the stream before those calls, as
  with the other transports). The CSV `transport` column reads `ucp`/`shmem`,
  or `ucp:inter`/`shmem:inter`.
* **Not applicable:** barrier `linear` (a wildcard receive cannot be matched
  in program order).
* **UCX versions.** The device API changed after 1.20.
  * UCX 1.20.x has one descriptor list per endpoint
    (`ucp_device_mem_list_create`, `ucp_device_put_single`).
  * UCX 1.21 and later have separate local and remote lists
    (`ucp_device_local_mem_list_create`, `ucp_device_remote_mem_list_create`,
    `ucp_device_put`).
  * collage picks the right one from `UCP_API_VERSION`, and the run header
    says which.
* **Ordering.** UCX documents no ordering between a put and a later counter
  increment, so `ucp` waits for each put to complete
  (`ucp_device_progress_req`) before it increments the peer's counter: one
  completion round trip per message. `shmem` relies on NVSHMEM's documented
  put-with-signal ordering instead and completes its operations once per
  kernel pass (`nvshmem_quiet`), so puts to several peers overlap.
* **Requirements, ucp.** UCX built `--with-cuda`, with its GDA transport for
  the network (a ConnectX NIC UCX supports for GDA, plus `nvidia_peermem`;
  UCX 1.20 checks for it). A GPU-aware UCX configuration must offer device
  lanes; otherwise setup stops with "UCX found no GPU device lanes". UCX has
  no device lanes on Slingshot.
* **Requirements, shmem.** NVSHMEM with its MPI bootstrap plugin built
  against the MPI collage uses (collage initialises NVSHMEM with
  `NVSHMEMX_INIT_WITH_MPI_COMM` on a duplicate of `MPI_COMM_WORLD`, so PE =
  world rank). The kernels are compiled with `-rdc=true` and device-linked
  with `libnvshmem_device`, for the architecture in `CUDA_ARCH` (default
  `sm_80`). Only `onesided_device.cu` includes the NVSHMEM headers. IBGDA needs
  a ConnectX NIC and `NVSHMEM_IB_ENABLE_IBGDA=1`; without it NVSHMEM falls back
  to its proxy thread, which is still device-initiated from the kernel's point
  of view but host-posted on the wire. On Perlmutter (Slingshot), `shmem` runs
  through NVSHMEM's libfabric transport with that proxy: a device-API
  comparison point next to `cray`, not IBGDA.

## Reduction operations

`-o` accepts all predefined operations that make sense for the element type.
Bitwise operations are rejected for `float`/`double`. Two user-defined
operations are also available:

* `user`: element-wise sum registered with `MPI_Op_create` (commutative). It
  measures the cost of a non-builtin reduction kernel.
* `user_nc`: `f(a, b) = a`, which is associative but **non-commutative**. It
  exercises the order-preserving paths: in-order binary trees, the
  non-commutative branches of recursive doubling and butterfly, and the
  upstream fallbacks.
* `plugin:PATH`: your own operator from a shared library, with an optional
  CUDA kernel. See [Custom operators with a device kernel](#custom-operators-with-a-device-kernel).

On GPU data, `user` and `user_nc` run as device kernels (sum and copy) with
`--gpu-reduce kernel`. MPI itself only knows their host functions, so the
native baseline and `--gpu-reduce mpi|host` stage them through the host.

Algorithms that upstream documents or implements as commutative-only report
`n/a` for non-commutative ops instead of returning wrong results. These are:
reduce `chain/pipeline/binary/binomial/knomial`, allreduce
`ring/ring_segmented/allgather_reduce`, and reduce_scatter
`recursivehalving/ring`. Where upstream itself falls back for non-commutative
ops (e.g. `redscat_gather` → `linear`), the fallback is kept.

Any `MPI_Op` can be passed to the headers directly.

### Custom operators with a device kernel

An `MPI_Op` made with `MPI_Op_create` is a host function: MPI cannot run it
on device memory. collage keeps a registry that maps such an op to a device
reduction, so the algorithms can run it on the GPU (`memory.hpp`):

```cpp
// inout = in (op) inout, queued on collage's stream; return 0, or nonzero to
// fall back to the host function for this call
int my_reduce(const void* in, void* inout, size_t count, MPI_Datatype dt,
              void* stream /* cudaStream_t */, void* ctx);

MPI_Op op;
MPI_Op_create(&my_host_fn, /*commute=*/1, &op);   // MPI and host-side reductions
mem::register_device_op(op, &my_reduce, ctx);     // GPU reductions in every algorithm
Allreduce<float> ar(comm);  ar.ring(sbuf, rbuf, count, op);
mem::unregister_device_op(op);
```

From the benchmark, `-o plugin:./libmyop.so` loads the same pair from a
shared library that exports `collage_op_plugin_get()` (`collage_op_plugin.h`).
It provides:

* `name`, shown as `plugin:<name>` in the output and the CSV.
* `commute`. With 0, the algorithms that need commutativity report `n/a`, as
  for `user_nc`.
* `host_fn`, the `MPI_User_function` (required).
* `device_fn` (optional). It queues the kernel on collage's stream.
* `init` (optional). It receives collage's type name, such as `"bfloat16"`,
  so a plugin can tell the low-precision types apart, since they travel as
  `MPI_UINT16_T`/`MPI_UINT8_T`. It can also reject a type.

```bash
nvcc -O3 -std=c++17 -arch=sm_80 -shared -Xcompiler -fPIC -I$MPI_HOME/include -I. \
     -o libabsmax.so examples/op_plugin_absmax.cu
srun ./collage -c allreduce -t bfloat16 -o plugin:./libabsmax.so --gpu --check
```

The device launcher must queue its work on the given stream and return. It
must not synchronise or call MPI. With the stream-triggered and one-sided
transports, the reduction is one step of a stream-ordered sequence that also
holds the sends and receives. The run header says how the op is reduced, and
the footer counts kernel, MPI and host-staged reductions. A launcher that
returns nonzero, `--gpu-reduce mpi|host`, and the native baseline all use the
host function.

`--check` compares the algorithms against the analytic reference, which folds
every rank's small-integer `sum` inputs with your host function (or, with
`--check-ref native`, against MPI's own collective with the same op). Your host and device functions must
therefore agree, and the op must be associative. If it is not exact (for
example, floating-point arithmetic other than min/max), the comparison is
exact only when the order of the reduction does not change the result.

### Low-precision types

`-t float16`, `bfloat16`, `float8_e4m3` and `float8_e5m2` (OCP 8-bit formats;
E4M3 is the "FN" variant with no infinity and a maximum of 448, E5M2 is
IEEE-like with a maximum of 57344). MPI has no standard datatypes for them, so:

* **Data movement.** The elements travel as a predefined integer of the same
  size (`MPI_UINT16_T`, `MPI_UINT8_T`). That is byte-exact, works with every
  transport, and keeps derived datatypes (Bruck's indexed types) predefined
  underneath.
* **Reductions.** collage re-creates `sum prod max min land lor lxor` for each
  type with `MPI_Op_create`. Each step converts both operands to float,
  applies the operator, and rounds back once (round-to-nearest-even). The
  8-bit formats saturate to their largest finite value (like CUDA's
  `__NV_SATFINITE`); float16 and bfloat16 overflow to infinity. Bitwise ops
  are rejected, and `user`/`user_nc` work as for the other types. The native
  baseline uses the same ops, so it runs MPI's algorithm with a user-defined
  op. With `--gpu` that relies on the MPI library handling user ops on device
  buffers (MPICH-based libraries stage them through the host).
* **GPU reductions.** The same operators have CUDA kernels: `--gpu-reduce
  kernel` (the default) runs them on the device. `mpi` and `host` stage
  through the host, since the MPI op is a host function. Device code converts
  with CUDA's intrinsics (`cuda_fp16.h`, `cuda_fp8.h`, so CUDA ≥ 11.8;
  hardware conversion on sm_89+). These round like the host code.
  `-DCOLLAGE_LOWP_SOFT` keeps the portable conversion on the device too.
  Accumulation is per step: a reduction over p ranks rounds p − 1 times,
  which is what a collective in these formats does. Accuracy therefore
  depends on the algorithm's reduction order, which is part of what you can
  measure here.
* **Verification.** `--check` compares bit for bit. To make every reduction
  order give the same bits, the inputs are chosen so that all partial results
  stay exactly representable. Sums use sparse ±1 terms; this stays exact up to
  about 1,400 ranks for the 16-bit types and about 500 for the 8-bit ones.
  Products use ±1 with a rare 2. min/max, logical ops and copies are exact by
  construction.

## Algorithms

| collective | algorithms (tunables) |
|---|---|
| allgather | recursivedoubling, sparbit, ring, neighborexchange, linear, k_bruck (k), direct_messaging |
| allgatherv | bruck, sparbit, ring, neighborexchange, two_procs, basic_default |
| allreduce | nonoverlapping (s, m), recursivedoubling, ring, ring_segmented (s), linear, redscat_allgather, allgather_reduce |
| alltoall | inplace, pairwise, bruck, linear_sync (m), two_procs, linear |
| alltoallv | inplace, pairwise, linear |
| barrier | doublering, recursivedoubling, bruck, two_procs, linear, tree |
| bcast | bintree (s), pipeline (s), chain (s, f), binomial (s), split_bintree (s), linear, knomial (s, k), scatter_allgather, scatter_allgather_ring |
| gather | binomial, linear_sync (first-seg), linear |
| reduce | chain (s, f, m), pipeline (s, m), binary (s, m), binomial (s, m), in_order_binary (s, m), linear, redscat_gather, knomial (k) |
| reduce_scatter | nonoverlapping (s, m), recursivehalving, ring, butterfly |
| reduce_scatter_block | basic_linear, recursivedoubling, recursivehalving, butterfly (→ butterfly_pof2 for 2^n ranks) |
| scatter | binomial, linear, linear_nb (m) |

Built-in fallbacks are kept as upstream wrote them. For example,
recursive-doubling allgather becomes `k_bruck(2)` on non-power-of-two sizes,
neighbor exchange becomes `ring` on odd sizes, and `scatter_allgather` becomes
`linear` when `count < size`.

**Composite algorithms.** Upstream, these call "whatever collective is
selected on the communicator". Here they are wired to fixed collage
sub-algorithms, so nothing reaches the MPI library's collectives:

| algorithm | sub-steps used here |
|---|---|
| allreduce `nonoverlapping` | reduce `binomial` (`in_order_binary` if non-commutative) + bcast `binomial`, both with `-s` |
| allreduce `allgather_reduce` | allgather `recursivedoubling` + local reductions |
| allgather `linear` | gather `linear` + bcast `linear` (coll/basic behaviour) |
| allgatherv `basic_default` | linear gatherv + linear bcast of an indexed datatype |
| reduce_scatter `nonoverlapping` | reduce `binomial`/`in_order_binary` + linear scatterv |
| reduce_scatter_block `basic_linear` | reduce `linear` + scatter `linear` |

To use different sub-steps, change the corresponding line in the header.

## Verification

```bash
mpirun -np 64 ./collage -c allreduce --check                              # result + error map
mpirun -np 64 ./collage -c allreduce --check --check-steps --check-msgs   # + every step and message
mpirun -np 8  ./collage -c allreduce -a ring --check-only --check-steps --check-msgs \
              --inject reduce:3:2                                         # prove it finds a faulty PE
```

In the verification pass, each algorithm runs once per size, before timing,
on freshly generated inputs and poisoned outputs. There are three layers. The
first is always on with `--check`; the other two are opt-in, because they
make the pass slower.

**1. Result and error map (`--check`).** Every rank compares its whole result
with a reference.

* **The reference.** By default it is analytic. The inputs are a
  deterministic function of (rank, element), so every rank computes its exact
  expected result itself, without communicating. Reductions fold every rank's
  inputs in MPI's canonical order with the same op (`MPI_Reduce_local`). The
  reference therefore does not depend on the native collective being right,
  and the native collective is checked like any other variant.
  `--check-ref native` uses the native result instead.
* **The error map.** On a failure, rank 0 gathers which result blocks are
  wrong on which rank and prints a map. The columns are the P blocks of the
  result, or for allgather(v), gather and alltoall(v), the rank each block
  came from. The pattern says where to look:
  * A block wrong on every rank that holds it went wrong before it was
    distributed: in its reduction (the reduce-scatter half of ring or
    Rabenseifner allreduce), or at the first rank that sent it.
  * Blocks wrong on one rank only point at that rank's receive path or its
    last local copy.
  * Each failing rank also reports its first wrong element, with the value
    it got and the value expected.

  The map alone often can't tell computation from transit. A block reduced
  wrong and a block corrupted on its first hop look the same once the
  allgather has spread them. Layers 2 and 3 separate the two.

**2. Every reduction step (`--check-steps`).** Every algorithm reduces
through one function (`mem::reduce`). In the verification pass, each call is
checked:
* it snapshots both operands to the host;
* it computes the reference with the op's host function;
* it runs the real reduction (CUDA kernel, plugin kernel or `MPI_Reduce_local`);
* it compares the result element by element, bit for bit.

A mismatch is reported at once, with the rank, the step and the operands:

```
#   rank 3: compute: local reduction #2 (171 elements into rbuf[171]): 1 wrong,
#           first rbuf[176]: 0 (op) 5 gave 16843103, expected 5
```

**3. Every message (`--check-msgs`).**
* **Sender:** every message an algorithm sends is checksummed when it is posted.
  The checksum is position-sensitive and 64-bit, taken over the packed bytes,
  so derived datatypes work too.
* **Receiver:** the received data is checksummed when the receive completes.
* **After the call:** the ranks exchange their records with one
  `MPI_Alltoallv` and match them per (communicator, source, destination,
  tag, sequence number), the order in which MPI matches messages.

This reports corrupted messages, messages that were sent but never received
(or the reverse), and truncation:

```
#   rank 4: transit: rank 3 -> rank 4 (tag 105, message #0 of that tag, 4096 bytes):
#           corrupted (checksum sent 580763811049259571, received 2165571346653481463)
```

Layers 2 and 3 need to read device data at the exact point of each step. In
the verification pass the host therefore waits for the stream at each
checked step. The stream-triggered and one-sided transports then behave like
host-blocking MPI, which every algorithm is correct under; the timed
iterations are unaffected. The footer reports how many steps and messages
were verified. Wildcard receives (barrier `linear`) are not matched.

**Other options.**
* `--check-iters N` repeats layer 1 on every Nth timed iteration, for faults
  that only appear under load. The inputs are restaged and the result is
  compared outside the timed region.
* `--inject` corrupts one reduction result or one received message on
  purpose: one byte is flipped, after the step, or before the receiver's
  checksum. Use it to confirm on your system that a fault is caught and
  attributed to the right rank and link.

The comparison is exact for data movement and for the low-precision types.
Floating-point reductions allow 1e-5 (float) or 1e-12 (double) relative
error, although the generated inputs keep them exact in practice. The full
matrix was run with MPICH 4.2.3 and passed. It covered 1–8 ranks, all
collectives and algorithms, all operations, several types, roots, segment
sizes, radices, request limits and count distributions.

## Traces and replay

```bash
mpirun -np 64 ./collage -c allreduce --trace tr                    # record (host, any transport)
mpirun -np 64 ./collage -c allreduce --replay tr --gpu --transport cray --check   # replay elsewhere
```

`--trace DIR` adds one pass per (algorithm, size), before verification.
Every rank writes the operations it performs, in program order, to
`DIR/rank-NNNNN.trace`:
* sends (`S`, synchronous `Z`) and receives (`R`), with communicator, peer,
  tag, buffer, offset and size;
* the waits that complete them (`W`, waitany `Y`);
* local reductions (`X`) and copies (`C`);
* allocations and frees of temporary buffers (`A`, `F`).

The format is plain text, one operation per line, and is documented at the
top of `trace.hpp`. Derived datatypes (Bruck's indexed types) are recorded as
byte blocks.

`--replay DIR` runs these traces instead of the algorithms. Each recorded
algorithm becomes a variant `replay:<algorithm>`, timed, verified and
reported like any other, next to the native collective. Every operation goes
through the same send/receive/reduce layer the algorithms use, so a trace
recorded on one configuration replays on any other with the same rank
counts:
* host or `--gpu` memory;
* any transport (`mpi`, `cray`, `mpich`, `acx`, `ucp`, `shmem`);
* a different MPI library.

The replay must match the recording's collective, type, op, root, count
distribution and rank counts, and stops with an error if it doesn't. `-a`
filters by algorithm name.

What a replay keeps and what it drops:
* **Kept, exactly:** every message's size, peer, tag and communicator; the
  dependencies (which wait completes which request); the reductions and
  copies, with their buffers and offsets. `--check` (and `--check-steps`,
  `--check-msgs`) verify a replayed result like an algorithm's.
* **Dropped:** the algorithm's decisions. Persistent requests replay as one
  nonblocking operation per start. `MPI_Waitany` replays as a waitany over
  the same requests, but the operations after it are the ones recorded. An
  algorithm whose control flow depends on received counts replays the path
  it took when recorded.
* **Timing differences:** a replay does no tree or schedule computation and
  creates its derived datatypes once, outside the timed region. Replay
  times are therefore a little below the algorithm's own, and the gap is the
  cost of the algorithm's bookkeeping.

`--trace-times` also records when each operation starts and ends, in ns from
the start of the call on that rank (` @ t0 t1` at the end of each line). The
replayer ignores the times. The simulator converters below use them.

### Simulators: LogGOPSim / ATLAHS (GOAL) and SST/macro (DUMPI)

Two converters in `tools/` turn a trace into the input of a network
simulator. They are plain Python 3 with no dependencies, and they write one
schedule per recorded (algorithm, size). Peers become world ranks, so traces
taken with `--split-mask` simulate every group at once.

```bash
mpirun -np 64 ./collage -c allreduce -a ring,rabenseifner --sizes 1M --trace tr --trace-times

# LogGOPSim, or the LogGOPSim and htsim back ends of ATLAHS
tools/collage2goal.py tr -o goal                 # goal/ring-1048576.goal, ...
txt2bin -i goal/ring-1048576.goal -o ring.bin
LogGOPSim -f ring.bin -L 3000 -o 1000 -g 1000 -G 1 -S 65536

# SST/macro
tools/collage2dumpi.py tr -o dumpi               # needs sst-dumpi's ascii2dumpi on PATH
cd dumpi/ring-1048576 && sstmac -f sstmac.ini    # edit the machine model in sstmac.ini
```

How the operations map:

| trace | GOAL (`collage2goal.py`) | DUMPI (`collage2dumpi.py`) |
|---|---|---|
| `S`, `Z`, `R` | `send` / `recv`, size in bytes | `MPI_Isend` / `MPI_Issend` / `MPI_Irecv`, `MPI_BYTE` on `MPI_COMM_WORLD` |
| `W` | a `calc 0` join that `requires` the completed operations | `MPI_Wait` (one request) or `MPI_Waitall` |
| `Y` | a join on the request that completed when recorded | `MPI_Waitany` with that index |
| `X`, `C` | `calc` nodes | time between calls, which SST/macro replays as compute |
| `A`, `F` | dropped | dropped |

* **Messages.** Derived datatypes become the bytes they cover. The tag
  folds in the communicator, `(cid << 20) | tag`, so messages of different
  recorded communicators never match. A wildcard source stays -1.
* **Order.** In GOAL, every operation requires the last blocking point
  before it (a wait, reduction or copy), which keeps the host's program
  order. The real overlap is kept too: everything posted between two waits
  can be in flight at once. DUMPI keeps the call sequence as recorded.
* **Compute** (`--compute`):
  * `measured` (the default for a timed trace) uses the recorded durations.
    In DUMPI it keeps the recorded wall-clock time of every call.
  * `model` uses bytes / `--reduce-gbs` or `--copy-gbs` (1 GB/s = 1 byte/ns).
  * `zero` models communication only.

  For GOAL, `--gaps` also turns the host time no record covers (the
  algorithm's bookkeeping) into `calc` nodes.
* **Repetition.** `--iters N` chains N instances of the call. `--call` and
  `--bytes` select one.
* **Units.** LogGOPSim's times are ns.
  * Upstream LogGOPSim takes `G` (ns per byte) as an integer.
  * ATLAHS's copy accepts a fraction (`-G 0.04` is 25 GB/s).
  * `-S` sets the eager/rendezvous threshold.
* **SST/macro.** The generated `sstmac.ini` is a small packet-level (pisces)
  1-D torus, sized to the trace. Replace its `node`, `switch` and `topology`
  blocks with a model of your machine (SST/macro ships several under
  `configurations/`).

  Keep the `mpi` block it sets (`max_vshort_msg_size` = `max_eager_msg_size`).
  SST/macro's middle "eager1" protocol, 513 B to 8 KiB by default, matches a
  message only when its payload arrives. A smaller message sent after it on
  the same tag then overtakes it, which breaks MPI's ordering; gather
  `linear_sync` hits this. With the two thresholds equal, messages are eager
  up to the threshold and rendezvous above it, and order is preserved.

Measured compute times come from the recording host. On an oversubscribed or
noisy machine, prefer `--compute model`.

## Cost model

[COST_MODEL.md](COST_MODEL.md) has two tables, latency (α) and bandwidth
(β, plus γ for reductions), giving the Hockney cost of every algorithm above.
They include the tunables (`-s`, `--fanout`, `-k`, `--max-reqs`,
`--first-seg`), the fallbacks, and a recipe for fitting α, β and γ with collage
itself.

## Job launch scripts

`scripts/` holds job scripts for three studies on 16–128 CPU or GPU nodes:
every algorithm (`algos`), concurrent groups via `--split-mask` (`split`), and
algorithm tunables (`tunables`). A fourth job, `nccl`, runs NVIDIA's
nccl-tests on the same GPU nodes and placement. Its results are plotted as a
baseline next to collage's algorithms and native MPI (`tools/nccl2collage.py`
converts them). `plots/plot_collage.py` turns their CSV
output into figures. Build, submission and plotting are described in
[scripts/README.md](scripts/README.md).

## License

collage is distributed under the 3-clause BSD license. The algorithm headers
are derived from Open MPI and also carry Open MPI's BSD license and copyright
notices. See [LICENSE](LICENSE) for both.

collage can be built against UCX (BSD-3-Clause), MPI-ACX, MPICH or Cray MPICH, 
NVSHMEM, and CUDA, each under its own license and none of them included.
