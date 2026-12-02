"""Compare DMP orders against same-depth and eventual IC marginals."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from GraphIC import ICGraph, dmp_est, dmp_est_r2
from ic_calibration import make_base_probabilities, scaled_edge_probabilities
from synthetic_benchmark import generate_benchmark_graph, make_exact_seed_prior


# Archived graph seed, edge seed, seed-set seed, MC seed, mean edge probability,
# and eventual secondary activation for the five held-out benchmark instances.
REPLICATES = {
    "r00": (456231661, 1779940475, 4230361410, 1562400691, 0.149793, 0.341292),
    "r01": (4225753933, 1972893333, 1710151888, 1697235017, 0.149736, 0.333002),
    "r02": (2287339593, 433972743, 2824794193, 595154826, 0.149749, 0.336923),
    "r03": (300857412, 1493393560, 3853316269, 1628592364, 0.149817, 0.338800),
    "r04": (1156818142, 3711357197, 3240029569, 1470223884, 0.149708, 0.354855),
}


@njit
def activation_counts(indptr, dst, prob, seeds, trials, max_depth, rng):
    n = len(indptr) - 1
    arrivals = np.zeros((max_depth + 1, n), dtype=np.int64)
    eventual = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    distance = np.empty(n, dtype=np.int32)
    for _ in range(trials):
        distance[:] = -1
        head = 0
        tail = len(seeds)
        for i in range(tail):
            v = seeds[i]
            queue[i] = v
            distance[v] = 0
            arrivals[0, v] += 1
            eventual[v] += 1
        while head < tail:
            u = queue[head]
            head += 1
            for edge in range(indptr[u], indptr[u + 1]):
                v = dst[edge]
                if distance[v] == -1 and rng.random() < prob[edge]:
                    depth = distance[u] + 1
                    distance[v] = depth
                    queue[tail] = v
                    tail += 1
                    eventual[v] += 1
                    if depth <= max_depth:
                        arrivals[depth, v] += 1
    return arrivals, eventual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replicate", choices=REPLICATES)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="100 cascades instead of 50,000; not for manuscript results")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("results/matched_horizons_smoke" if args.smoke else "results/matched_horizons") / args.replicate
    if (args.output / "summary.json").exists():
        parser.error("Output already contains a result; use a fresh --output directory")
    graph_seed, edge_seed, seedset_seed, mc_seed, edge_mean, archived_secondary = (
        REPLICATES[args.replicate]
    )
    n, alpha, trials, max_depth = 5000, 1.5, 100 if args.smoke else 50000, 20
    graph, _ = generate_benchmark_graph(
        graph_family="WattsStrogatz",
        n=n,
        target_mean_degree=10,
        graph_seed=graph_seed,
        ICGraph=ICGraph,
        ws_beta=0.10,
    )
    edge_shape = make_base_probabilities(
        graph, edge_model="heterogeneous_dirichlet", heterogeneous_seed=edge_seed,
        dirichlet_concentration=0.5,
    )
    graph.prob = scaled_edge_probabilities(edge_shape, alpha).astype(graph.prob.dtype)
    if graph.m != 50000 or abs(graph.prob.mean() - edge_mean) > 1e-6:
        raise ValueError("Reconstructed graph or edge probabilities differ from archive")
    prior, seeds = make_exact_seed_prior(n, 0.01, seedset_seed)

    arrivals, eventual = activation_counts(
        graph.out_indptr, graph.dst, graph.prob, seeds, trials, max_depth,
        np.random.default_rng(mc_seed),
    )
    counts = arrivals.cumsum(axis=0)
    if (
        counts[0].sum() != len(seeds) * trials
        or np.any(counts[:, seeds] != trials)
        or np.any(np.diff(counts, axis=0) < 0)
        or np.any(counts[-1] > eventual)
    ):
        raise AssertionError("Invalid IC activation counts")
    finite_mc = counts / trials
    eventual_mc = eventual / trials
    achieved_secondary = float((eventual_mc.sum() - len(seeds)) / (n - len(seeds)))
    if not args.smoke and abs(achieved_secondary - archived_secondary) > 0.01:
        raise ValueError("Eventual spread is inconsistent with the archived instance")

    estimates = np.empty((2, max_depth, n), dtype=np.float64)
    rows = []
    for depth in range(1, max_depth + 1):
        # The final node readout adds one step beyond the cavity updates.
        first = dmp_est(graph, prior, T=depth - 1)
        second = dmp_est_r2(graph, prior, T=depth - 1)
        estimates[:, depth - 1] = (first, second)
        row = {
            "depth": depth,
            "cavity_updates": depth - 1,
            "dmp2_above_dmp_max": float(np.maximum(second - first, 0).max()),
            "dmp2_above_dmp_nodes_gt_1e_6": int(np.count_nonzero(second - first > 1e-6)),
        }
        for method, estimate in (("dmp", first), ("dmp2", second)):
            finite_error = estimate - finite_mc[depth]
            eventual_error = estimate - eventual_mc
            row[f"{method}_finite_rmse"] = float(np.sqrt(np.mean(finite_error ** 2)))
            row[f"{method}_eventual_rmse"] = float(np.sqrt(np.mean(eventual_error ** 2)))
            row[f"{method}_finite_bias"] = float(finite_error.mean())
            row[f"{method}_eventual_bias"] = float(eventual_error.mean())
        rows.append(row)
    if any(row["dmp2_above_dmp_nodes_gt_1e_6"] for row in rows):
        raise AssertionError("DMP ordering differs beyond numerical tolerance")

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "node_marginals.npz", depths=np.arange(1, max_depth + 1),
        seed_nodes=seeds, mc_counts_by_time=counts[1:], mc_counts_eventual=eventual,
        dmp=estimates[0], dmp2=estimates[1], mc_trials=trials,
    )
    result = {
        "replicate": args.replicate, "n": n, "alpha": alpha,
        "mc_trials": trials, "mc_seed": mc_seed,
        "archived_secondary_activation": archived_secondary,
        "achieved_secondary_activation": achieved_secondary,
        "horizons": rows,
    }
    summary = json.dumps(result, indent=2)
    (args.output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
