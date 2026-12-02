#!/usr/bin/env python3
"""Small downstream IC influence-maximization study for the journal revision.

Uses the frozen benchmark's actual estimators, not gradient approximations.
All estimators use CELF; for SWE-NO this is a heuristic, not certified lazy greedy.
Run from the repository root. See --help. Results are resumable per completed
method, with independent MC live-edge realizations shared by every seed set
on a given graph. Use --edge-model weighted_cascade or heterogeneous_dirichlet
for the separate unscaled WC and Dirichlet studies.
Never use MC outcomes to choose estimator parameters.
"""
import argparse
import csv
import hashlib
import heapq
import json
import os
import platform
import sys
import time
from pathlib import Path

# Default to one CPU thread so selection timings are comparable.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import networkx as nx
import numba
import numpy as np
from numba import njit
from GraphIC import ICGraph, Naive, dmp_est, dmp_est_r2, modified_ALE, swe_no
from utilities import load_bidirectional_graph
from edge_probabilities import generate_edge_probabilities
from ic_calibration import make_base_probabilities
from synthetic_benchmark import generate_benchmark_graph

METHODS = ("WD", "IPL", "NM", "SWE-NO", "DMP", "DMP2")
NETWORKS = ("NetHEPT", "WattsStrogatz", "HolmeKim")
# T denotes the argument to the repository implementation, not necessarily
# the physical horizon. DMP and DMP2 read out after T message updates (T+1).
# Fixed, pilot-informed choices, not a new IM-specific hyperparameter search.
PARAMS = {
    "NetHEPT": {"IPL": (5, 0), "NM": (8, 0), "SWE-NO": (7, 2),
                "DMP": (10, 0), "DMP2": (10, 0)},
    "WattsStrogatz": {"IPL": (3, 0), "NM": (5, 0), "SWE-NO": (6, 0),
                      "DMP": (8, 0), "DMP2": (8, 0)},
    "HolmeKim": {"IPL": (4, 0), "NM": (7, 0), "SWE-NO": (7, 0),
                 "DMP": (9, 0), "DMP2": (9, 0)},
}
VERSION = 1
DIRICHLET_KAPPA = 0.5


def dirichlet_edge_seed(graph_seed):
    return int(graph_seed) + 2_000_000


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def graph_digest(g):
    h = hashlib.sha256()
    h.update(str(g.n).encode())
    for arr in (g.src, g.dst, g.prob):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def make_graph(family, seed, args):
    if family == "NetHEPT":
        g = load_bidirectional_graph(str(args.nethept), one_based=False,
                                     plain_header=True, prob_dtype=np.float64)
        if (g.n, g.m) != (15229, 62752):
            raise ValueError(f"Unexpected NetHEPT size: n={g.n}, arcs={g.m}; "
                             "expected 15229 nodes and 62752 arcs.")
    else:
        g, _ = generate_benchmark_graph(
            graph_family=family, n=args.n, target_mean_degree=4,
            graph_seed=seed, ICGraph=ICGraph, ws_beta=0.10,
            holme_kim_triad_prob=0.50, prob_dtype=np.float64)
    # getattr preserves compatibility with nethept_depth_check.py.
    model = getattr(args, "edge_model", "constant")
    if model == "weighted_cascade":
        g.prob[:] = generate_edge_probabilities(g, method="weighted_cascade")
    elif model == "heterogeneous_dirichlet":
        g.prob[:] = make_base_probabilities(
            g, edge_model=model, heterogeneous_seed=dirichlet_edge_seed(seed),
            dirichlet_concentration=DIRICHLET_KAPPA)
    elif model == "constant":
        g.prob.fill(args.p)
    else:
        raise ValueError(f"Unknown edge model: {model}")
    if not np.all(np.isfinite(g.prob) & (g.prob >= 0) & (g.prob <= 1)):
        raise ValueError("Invalid edge probabilities")
    if model != "constant":
        indeg = np.bincount(g.dst, minlength=g.n)
        incoming = np.bincount(g.dst, weights=g.prob, minlength=g.n)
        np.testing.assert_allclose(incoming, (indeg > 0).astype(float),
                                   rtol=1e-12, atol=1e-12)
    if np.any(g.src == g.dst):
        raise ValueError("Unexpected self-loop")
    return g


def estimator(g, method, params):
    t, l = params
    def score(prior):
        if method == "IPL":
            v = modified_ALE(g, prior, num_steps=t)
        elif method == "NM":
            v = Naive(g, prior, T=t)
        elif method == "SWE-NO":
            v = swe_no(g, prior, T=t, layers=l)
        elif method == "DMP":
            v = dmp_est(g, prior, T=t)
        elif method == "DMP2":
            v = dmp_est_r2(g, prior, T=t)
        else:
            raise ValueError(method)
        total = float(np.sum(v, dtype=np.float64))
        if not np.isfinite(total):
            raise RuntimeError(f"Nonfinite objective: {method}")
        return total
    return score


def select(g, method, params, budgets):
    start = time.perf_counter()
    checkpoints = {}
    selected = []
    calls = 0
    if method == "WD":
        # Static weighted out-degree, not degree discount.
        weights = np.bincount(g.src, weights=g.prob, minlength=g.n)
        order = np.lexsort((np.arange(g.n), -weights))
        for k in budgets:
            checkpoints[str(k)] = {
                "seeds": order[:k].tolist(), "runtime_sec": time.perf_counter()-start,
                "calls": 0, "estimated_spread": None}
        return checkpoints

    score = estimator(g, method, params)
    prior = np.zeros(g.n, dtype=np.float64)
    base = score(prior)
    calls += 1
    heap = []
    # Entries contain negative gain, dense node ID, selection iteration,
    # and absolute objective after adding the candidate.
    for u in range(g.n):
        prior[u] = 1.0
        value = score(prior)
        prior[u] = 0.0
        calls += 1
        heap.append((-(value-base), u, 0, value))
    heapq.heapify(heap)
    print(f"  {method}: singleton initialization, {calls} calls, "
          f"{time.perf_counter()-start:.1f}s", flush=True)

    while len(selected) < max(budgets):
        neg_gain, u, stamp, value = heapq.heappop(heap)
        step = len(selected)
        if stamp != step:
            prior[u] = 1.0
            value = score(prior)
            prior[u] = 0.0
            calls += 1
            heapq.heappush(heap, (-(value-base), u, step, value))
            continue
        selected.append(u)
        prior[u] = 1.0
        base = value
        k = len(selected)
        if k in budgets:
            checkpoints[str(k)] = {
                "seeds": selected.copy(), "runtime_sec": time.perf_counter()-start,
                "calls": calls, "estimated_spread": base}
        if k in budgets or k % 5 == 0:
            print(f"  {method}: k={k}, calls={calls}, "
                  f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    return checkpoints


@njit(cache=True)
def mc_batch(indptr, dst, prob, seed_sets, lengths, n_trials, seed):
    """Sample each directed arc independently once per trial, then reuse it
    for BFS from each seed set. Return exact cascade counts for each trial."""
    np.random.seed(seed)
    n = len(indptr) - 1
    m = len(dst)
    count_sets = len(lengths)
    result = np.empty((n_trials, count_sets), dtype=np.int32)
    live = np.empty(m, dtype=np.bool_)
    seen = np.zeros(n, dtype=np.int32)
    queue = np.empty(n, dtype=np.int32)
    stamp = 0
    for trial in range(n_trials):
        for e in range(m):
            live[e] = np.random.random() < prob[e]
        for j in range(count_sets):
            stamp += 1
            tail = 0
            for i in range(lengths[j]):
                u = seed_sets[j, i]
                if seen[u] != stamp:
                    seen[u] = stamp
                    queue[tail] = u
                    tail += 1
            head = 0
            while head < tail:
                u = queue[head]
                head += 1
                for e in range(indptr[u], indptr[u+1]):
                    v = dst[e]
                    if live[e] and seen[v] != stamp:
                        seen[v] = stamp
                        queue[tail] = v
                        tail += 1
            result[trial, j] = tail
    return result


def compare(x, y):
    """Paired MC mean difference and delta-method CI for relative gain."""
    diff = x-y
    delta = float(diff.mean())
    se = float(diff.std(ddof=1)/np.sqrt(len(diff)))
    ratio = float(x.mean()/y.mean())
    rse = float((x-ratio*y).std(ddof=1)/np.sqrt(len(x))/y.mean())
    return delta, se, 100*(ratio-1), 100*rse


def evaluate(g, selections, budgets, args, folder, mc_seed):
    keys = [(method, k) for k in budgets for method in METHODS]
    # Deduplicate identical seed sets across methods and budgets.
    unique = {}
    inverse = []
    for method, k in keys:
        s = tuple(sorted(selections[method][str(k)]["seeds"]))
        if s not in unique:
            unique[s] = len(unique)
        inverse.append(unique[s])
    lens = np.array([len(s) for s in unique], dtype=np.int32)
    seeds = np.full((len(unique), max(budgets)), -1, dtype=np.int32)
    for s, i in unique.items():
        seeds[i, :len(s)] = s

    path = folder / "mc_counts.npz"
    if path.exists():
        with np.load(path) as old:
            counts = old["counts"]
            if (not np.array_equal(old["seed_sets"], seeds)
                or not np.array_equal(old["lengths"], lens)
                or counts.shape != (args.mc_trials, len(keys))):
                raise ValueError("MC cache does not match selections; use a fresh output directory")
            mc_seconds = float(old["runtime_sec"])
    else:
        start = time.perf_counter()
        blocks = []
        rng = np.random.default_rng(mc_seed)
        for offset in range(0, args.mc_trials, 1000):
            size = min(1000, args.mc_trials-offset)
            block = mc_batch(g.out_indptr, g.dst, g.prob, seeds, lens,
                             size, int(rng.integers(0, 2**31-1)))
            blocks.append(block[:, inverse])
            if (offset+size) % 5000 == 0 or offset+size == args.mc_trials:
                print(f"  MC: {offset+size}/{args.mc_trials}, "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
        counts = np.concatenate(blocks)
        mc_seconds = time.perf_counter()-start
        tmp = folder / "mc_counts.tmp.npz"
        np.savez_compressed(tmp, counts=counts, seed_sets=seeds, lengths=lens,
                            methods=np.array([m for m,k in keys]),
                            budgets=np.array([k for m,k in keys]),
                            runtime_sec=mc_seconds)
        tmp.replace(path)
    rows = []
    for i, (method, k) in enumerate(keys):
        x = counts[:, i].astype(np.float64)
        y = counts[:, keys.index(("WD", k))].astype(np.float64)
        dmp = counts[:, keys.index(("DMP", k))].astype(np.float64)
        delta, se, gain, gain_se = compare(x, y)
        dd, ds, dg, dgs = compare(x, dmp)
        ck = selections[method][str(k)]
        rows.append(dict(method=method, k=k, mc_spread=float(x.mean()),
                         mc_se=float(x.std(ddof=1)/np.sqrt(len(x))),
                         gain_vs_wd_pct=gain, gain_vs_wd_ci_low=gain-1.96*gain_se,
                         gain_vs_wd_ci_high=gain+1.96*gain_se,
                         difference_vs_wd=delta, difference_vs_wd_se=se,
                         gain_vs_dmp_pct=dg, gain_vs_dmp_ci_low=dg-1.96*dgs,
                         gain_vs_dmp_ci_high=dg+1.96*dgs,
                         difference_vs_dmp=dd, difference_vs_dmp_se=ds,
                         selection_sec=ck["runtime_sec"], estimator_calls=ck["calls"],
                         estimated_spread=ck["estimated_spread"],
                         mc_shared_runtime_sec=mc_seconds,
                         seeds=json.dumps(ck["seeds"])))
    return rows


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_case(family, rep, args):
    graph_seed = args.seed + 10000*NETWORKS.index(family) + rep
    mc_seed = args.seed + 1000000 + 10000*NETWORKS.index(family) + rep
    folder = args.out / f"{family}_r{rep:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    g = make_graph(family, graph_seed, args)
    params = PARAMS[family]
    budgets = args.budgets
    manifest = dict(version=VERSION, network=family, replicate=rep,
                    n=g.n, arcs=g.m, p=args.p, graph_seed=graph_seed,
                    mc_seed=mc_seed, mc_trials=args.mc_trials, budgets=budgets,
                    parameters={m:list(p) for m,p in params.items()},
                    graph_sha256=graph_digest(g), dtype=str(g.prob.dtype))
    # Keep the original constant-model manifest unchanged for resumption.
    if args.edge_model == "weighted_cascade":
        manifest.update(edge_model="weighted_cascade", p=None, wc_alpha=1.0)
    elif args.edge_model == "heterogeneous_dirichlet":
        manifest.update(edge_model=args.edge_model, p=None,
                        dirichlet_concentration=DIRICHLET_KAPPA,
                        edge_seed=dirichlet_edge_seed(graph_seed),
                        dirichlet_alpha=1.0)
    meta = folder / "config.json"
    if meta.exists():
        if json.loads(meta.read_text()) != manifest:
            raise ValueError(f"Configuration changed for {folder}; use a fresh --out")
    else:
        atomic_json(meta, manifest)
    if (folder / "results.csv").exists():
        print(f"Skipping completed {folder.name}", flush=True)
        return
    model_label = {
        "constant": f"p={args.p}",
        "weighted_cascade": "WC (alpha=1)",
        "heterogeneous_dirichlet": f"Dirichlet (kappa={DIRICHLET_KAPPA}, alpha=1)",
    }[args.edge_model]
    print(f"{folder.name}: n={g.n}, arcs={g.m}, {model_label}", flush=True)
    selections = {}
    prep_path = folder / "preprocessing.json"
    if prep_path.exists():
        prep = json.loads(prep_path.read_text())
    else:
        prep = None
    for method in METHODS:
        path = folder / f"{method}.json"
        if path.exists():
            selections[method] = json.loads(path.read_text())
            print(f"  Resuming completed {method}", flush=True)
            continue
        if method in ("DMP", "DMP2"):
            start = time.perf_counter()
            g.ensure_reverse()
            reverse = time.perf_counter()-start
            if method == "DMP" and prep is None:
                prep = {"reverse_sec": reverse}
                atomic_json(prep_path, prep)
            if method == "DMP2":
                start = time.perf_counter()
                g.ensure_incoming()
                triangles = g.ensure_r2_triangles()
                triangle_sec = time.perf_counter()-start
                prep = dict(prep or {})
                prep.setdefault("reverse_sec", reverse)
                prep.update(triangle_index_sec=triangle_sec,
                            triangle_states=len(triangles[0]))
                atomic_json(prep_path, prep)
        selections[method] = select(g, method, params.get(method), budgets)
        atomic_json(path, selections[method])
    rows = evaluate(g, selections, budgets, args, folder, mc_seed)
    common = dict(network=family, replicate=rep, n=g.n, arcs=g.m, p=args.p,
                  graph_seed=graph_seed, mc_trials=args.mc_trials,
                  reverse_sec=(prep or {}).get("reverse_sec"),
                  triangle_index_sec=(prep or {}).get("triangle_index_sec"),
                  triangle_states=(prep or {}).get("triangle_states"))
    if args.edge_model == "weighted_cascade":
        common.update(edge_model="weighted_cascade", p=None, wc_alpha=1.0)
    elif args.edge_model == "heterogeneous_dirichlet":
        common.update(edge_model=args.edge_model, p=None,
                      dirichlet_concentration=DIRICHLET_KAPPA,
                      edge_seed=dirichlet_edge_seed(graph_seed),
                      dirichlet_alpha=1.0)
    rows = [dict(common, **r, T=params.get(r["method"], (None,None))[0],
                 L=params.get(r["method"], (None,None))[1]) for r in rows]
    write_csv(folder / "results.csv", rows)
    print(f"Saved {folder / 'results.csv'}", flush=True)


def summarize(out):
    rows = []
    for path in sorted(out.glob("*_r*/results.csv")):
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    if rows:
        write_csv(out / "results.csv", rows)
        print(f"Combined {len(rows)} rows: {out / 'results.csv'}", flush=True)


def self_test():
    # Deterministic two-arc path: common MC must produce exact counts.
    indptr = np.array([0,1,2,2], dtype=np.int64)
    dst = np.array([1,2], dtype=np.int32)
    prob = np.ones(2, dtype=np.float64)
    sets = np.array([[0, -1], [1, -1], [0,2]], dtype=np.int32)
    lens = np.array([1,1,2], dtype=np.int32)
    counts = mc_batch(indptr, dst, prob, sets, lens, 10, 42)
    np.testing.assert_array_equal(counts, np.tile([3,2,3], (10,1)))
    # Warm topology JIT outside the measured graph preprocessing.
    g = ICGraph.from_edges(3, [0,1,1,2,2,0], [1,0,2,1,0,2],
                           [.3]*6, prob_dtype=np.float64)
    g.ensure_reverse()
    g.ensure_incoming()
    g.ensure_r2_triangles()
    for method in METHODS[1:]:
        f = estimator(g, method, (2,1 if method=="SWE-NO" else 0))
        assert abs(f(np.zeros(3))) < 1e-10
        assert abs(f(np.ones(3))-3) < 1e-10
    print("MC deterministic-path and estimator sanity checks passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--edge-model",
                        choices=("constant", "weighted_cascade", "heterogeneous_dirichlet"),
                        default="constant",
                        help="WC and Dirichlet use normalized incoming weights without calibration")
    parser.add_argument("--nethept", type=Path, default=Path("data/NetHEHT.txt"))
    parser.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS))
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--p", type=float, default=0.30)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10,50])
    parser.add_argument("--mc-trials", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny synthetic end-to-end run; use separate --out")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        suffix = {"constant": "", "weighted_cascade": "_wc",
                  "heterogeneous_dirichlet": "_dirichlet"}[args.edge_model]
        if args.smoke:
            suffix += "_smoke"
        args.out = Path("results/downstream_im" + suffix)
    if args.smoke:
        args.networks = ["WattsStrogatz", "HolmeKim"]
        args.n, args.replicates, args.budgets, args.mc_trials = 40, 1, [2,4], 100
        if args.out == Path("results/downstream_im"):
            args.out = Path("results/downstream_im_smoke")
    args.budgets = sorted(set(args.budgets))
    if args.summarize_only:
        summarize(args.out)
        return
    if (min(args.budgets) < 1 or max(args.budgets)>min(args.n,15229)
        or args.n<5 or args.replicates<1 or args.mc_trials<2 or not 0<=args.p<=1
        or not 0<=args.seed<2**31-2000000):
        parser.error("Invalid graph size, budget, seed, probability or trial count")
    # Refuse to mix model-specific outputs even when graph selections differ.
    for path in args.out.glob("*_r*/config.json"):
        previous = json.loads(path.read_text())
        if previous.get("edge_model", "constant") != args.edge_model:
            parser.error("Output contains another edge model; use a different --out")
    if "NetHEPT" in args.networks and not args.nethept.is_file():
        parser.error(f"Missing NetHEPT file: {args.nethept}")
    args.out.mkdir(parents=True, exist_ok=True)
    numba.set_num_threads(1)
    atomic_json(args.out / "environment.json", dict(
        python=sys.version, platform=platform.platform(),
        numpy=np.__version__, numba=numba.__version__, networkx=nx.__version__,
        numba_threads=numba.get_num_threads(),
        thread_env={k:os.environ.get(k) for k in ("OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS")}))
    self_test()
    for family in args.networks:
        reps = 1 if family=="NetHEPT" else args.replicates
        for rep in range(1,reps+1):
            run_case(family, rep, args)
            summarize(args.out)


if __name__ == "__main__":
    main()
