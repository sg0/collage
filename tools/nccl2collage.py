#!/usr/bin/env python3
"""nccl-tests results -> collage CSV rows (the NCCL baseline in collage's plots).

    nccl2collage.py RESULT [RESULT ...] -c COLLECTIVE -o OUT.csv
                    [--nodes N --ppn P --groups G --layoutname NAME --tag TAG]
                    [--place out|in|best]

RESULT is the JSON file nccl-tests writes with -J (nccl-tests >= 2.17), or
its stdout log. Every row becomes one collage CSV row with algorithm and
variant "nccl", so plots/plot_collage.py draws NCCL next to collage's
algorithms and native MPI (see the README in scripts/).

Sizes. collage's "bytes" column follows the collective's meaning of size
(README, "size semantics"). nccl-tests prints S, the size algbw is defined
over. The two differ for the collectives whose collage size is per rank:

    collective                         collage bytes    nccl-tests size
    allreduce, reduce, bcast           message          message
    allgather, gather                  per rank         per rank x n  (the result)
    scatter                            per rank         per rank x n  (the root's input)
    alltoall                           per peer         per peer x n  (a rank's send buffer)
    reduce_scatter(_block)             per rank result  per rank x n  (a rank's input)

so the converter divides nccl-tests' size by the group size n for those.
algbw = S / time and busbw = algbw x nccl-tests' factor, recomputed from the
time (nccl-tests prints them rounded to 0.01 GB/s; the definitions are collage's);
with concurrent groups (NCCL_TESTS_SPLIT) the aggregate columns are the
per-group value times the number of groups, as nccl-tests' README says.

Time is nccl-tests' average over ranks (-a 1, the default) of the out-of-place
run (--place in: in-place; best: the faster of the two). min/max come from
the per-iteration statistics when the run used -I 1, otherwise they repeat
the average.
"""
import argparse
import csv
import json
import os
import re
import sys

PER_RANK = {"allgather", "gather", "scatter", "alltoall", "reduce_scatter", "reduce_scatter_block"}
REDUCTIONS = {"allreduce", "reduce", "reduce_scatter", "reduce_scatter_block"}


def bus_factor(coll, n):
    """nccl-tests' busbw factor (doc/PERFORMANCE.md), the same as collage's"""
    if coll == "allreduce":
        return 2.0 * (n - 1) / n
    if coll in ("bcast", "reduce"):
        return 1.0
    return (n - 1) / n


def nccl_version(v):
    """22902 -> 2.29.2 (NCCL_VERSION_CODE); strings pass through"""
    try:
        c = int(v)
    except (TypeError, ValueError):
        return v
    return f"{c // 10000}.{c % 10000 // 100}.{c % 100}" if c >= 20900 else f"{c // 1000}.{c % 1000 // 100}.{c % 100}"
TYPES = {"float": ("float", 4), "double": ("double", 8), "half": ("float16", 2), "bfloat16": ("bfloat16", 2),
         "f8e4m3": ("float8_e4m3", 1), "f8e5m2": ("float8_e5m2", 1), "int8": ("int8", 1), "uint8": ("uint8", 1),
         "int32": ("int32", 4), "uint32": ("uint32", 4), "int64": ("int64", 8), "uint64": ("uint64", 8)}
COLUMNS = ("collective,algorithm,variant,type,op,ranks,nodes,ranks_per_node,buffers,gpu_reduce,transport,groups,"
           "group_ranks,layout,root,bytes,count,status,avg_us,min_us,max_us,group_min_us,group_max_us,algbw_MBps,"
           "aggbw_MBps,busbw_MBps,aggbusbw_MBps,wire_bytes,wire_inter_bytes,traffic,wirebw_MBps,aggwirebw_MBps,"
           "tag,note").split(",")


def num(x):
    try:
        v = float(x)
        return v if v == v else None  # NaN
    except (TypeError, ValueError):
        return None


def from_json(path):
    with open(path) as fh:
        js = json.load(fh)
    rows = []
    for r in js.get("results") or []:
        rec = {"size": int(r["size"]), "type": r.get("type", "").strip(), "redop": r.get("redop", "").strip(),
               "root": str(r.get("root", "0")).strip()}
        for place in ("out_of_place", "in_place"):
            p = r.get(place)
            if isinstance(p, dict):
                t = p.get("time", p.get("cpu_time"))
                rec[place] = dict(time=num(t), alg=num(p.get("alg_bw")), bus=num(p.get("bus_bw")),
                                  wrong=num(p.get("nwrong")))
                it = r.get(place + "_per_iter")
                if isinstance(it, dict):
                    rec[place]["min"], rec[place]["max"] = num(it.get("min_us")), num(it.get("max_us"))
        rows.append(rec)
    meta = {"nccl_version": js.get("nccl_version"), "devices": js.get("config", {}).get("devices") or js.get("devices")}
    return rows, meta


LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(-?\d+)\s+(.*)$")


def from_log(path):
    """the stdout table: size count type redop root, then time algbw busbw #wrong for out-of-place and in-place"""
    rows, version = [], None
    with open(path) as fh:
        for line in fh:
            m = re.search(r"NCCL version (\S+)", line) or re.search(r"nccl-library=(\d+)", line)
            if m and not version:
                version = m.group(1)
            if line.startswith("#"):
                continue
            m = LINE.match(line)
            if not m:
                continue
            rest = m.group(6).split()
            rec = {"size": int(m.group(1)), "type": m.group(3), "redop": m.group(4), "root": m.group(5)}
            for place, off in (("out_of_place", 0), ("in_place", 4)):
                if len(rest) >= off + 4:
                    rec[place] = dict(time=num(rest[off]), alg=num(rest[off + 1]), bus=num(rest[off + 2]),
                                      wrong=num(rest[off + 3]))
            rows.append(rec)
    return rows, {"nccl_version": version}


def pick(rec, place):
    o, i = rec.get("out_of_place"), rec.get("in_place")
    if place == "out":
        return o or i
    if place == "in":
        return i or o
    cands = [p for p in (o, i) if p and p.get("time")]
    return min(cands, key=lambda p: p["time"]) if cands else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("-c", "--collective", required=True, help="collage's name of the collective")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--ppn", type=int, default=4)
    ap.add_argument("--groups", type=int, default=1, help="concurrent groups (NCCL_TESTS_SPLIT)")
    ap.add_argument("--layoutname", default="world")
    ap.add_argument("--tag", default="", help="collage-style tag, e.g. job=...;study=nccl;nodetype=gpu")
    ap.add_argument("--note", default="")
    ap.add_argument("--place", choices=["out", "in", "best"], default="out")
    a = ap.parse_args()

    coll = a.collective
    ranks = a.nodes * a.ppn
    groups = max(1, a.groups)
    if ranks % groups:
        sys.exit(f"{ranks} ranks do not split into {groups} equal groups")
    n = ranks // groups
    layout_col = {"world": "-", "node": "consecutive", "cross": f"stride{a.ppn}"}.get(a.layoutname,
                  "consecutive" if a.layoutname.startswith("group") else a.layoutname)
    tag = a.tag + ("" if "layoutname=" in a.tag else f";layoutname={a.layoutname}")
    tag = tag.lstrip(";")

    out_rows = []
    for path in a.results:
        try:
            rows, meta = from_json(path) if path.endswith(".json") else from_log(path)
        except (OSError, ValueError, KeyError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            continue
        ver = nccl_version(meta.get("nccl_version"))
        note = "; ".join(x for x in ((f"nccl {ver}" if ver else "nccl"), a.note) if x)
        for rec in rows:
            p = pick(rec, a.place)
            if not p or not p.get("time"):
                continue
            tname, esize = TYPES.get(rec["type"], (rec["type"], 0))
            size = rec["size"]
            nbytes = size // n if coll in PER_RANK else size
            if nbytes <= 0:
                continue
            wrong = p.get("wrong")
            status = "FAIL" if wrong not in (None, 0.0) else "ok"
            t = p["time"]
            # S / time, unrounded (bytes/us = MB/s); nccl-tests prints two decimals of GB/s
            alg = size / t
            bus = alg * bus_factor(coll, n)
            mn, mx = p.get("min") or t, p.get("max") or t
            root = rec["root"] if rec["root"].lstrip("-").isdigit() else "0"
            out_rows.append({
                "collective": coll, "algorithm": "nccl", "variant": "nccl", "type": tname,
                "op": (rec["redop"] or "sum") if coll in REDUCTIONS else "-",
                "ranks": ranks, "nodes": a.nodes, "ranks_per_node": a.ppn, "buffers": "gpu", "gpu_reduce": "-",
                "transport": "nccl", "groups": groups, "group_ranks": n, "layout": layout_col,
                "root": max(0, int(root)), "bytes": nbytes, "count": nbytes // esize if esize else 0,
                "status": status, "avg_us": f"{t:.3f}", "min_us": f"{mn:.3f}", "max_us": f"{mx:.3f}",
                "group_min_us": f"{t:.3f}", "group_max_us": f"{t:.3f}",
                "algbw_MBps": f"{alg:.2f}", "aggbw_MBps": f"{alg * groups:.2f}",
                "busbw_MBps": f"{bus:.2f}", "aggbusbw_MBps": f"{bus * groups:.2f}",
                "wire_bytes": "", "wire_inter_bytes": "", "traffic": "", "wirebw_MBps": "", "aggwirebw_MBps": "",
                "tag": tag, "note": note})
    if not out_rows:
        sys.exit(f"no results in {', '.join(a.results)}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(out_rows)
    print(f"{a.out}: {len(out_rows)} rows")


if __name__ == "__main__":
    main()
