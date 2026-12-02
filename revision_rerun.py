"""Replay archived held-out instances without pilot calibration or parameter tuning.

Run from repository root: python revision_rerun.py ARCHIVE.zip OUTPUT_DIR
Use --limit for a smoke run. Original archives are never modified.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from GraphIC import (
    ICGraph, optimized_independent_cascade, dmp_est, dmp_est_r2, dmp_inf,
    swe, swe_cavity, swe_no, swe_no_cavity, swe_hib_cavity,
    additive_swe, additive_swe_cavity, Naive, ALE_heuristic, ALE2,
    modified_ALE, modified_ALE2, cavity_ALE, modified_ALE_cavity, SPM, SP1M, sss,
)
from utilities import evaluate_predictions, load_dataset
from ic_calibration import make_base_probabilities, scaled_edge_probabilities, edge_probability_summary
import synthetic_benchmark as sb
import real_world_benchmark as rb

def run_method_fixed(method, graph, prior_probs, params, diagnostics=None):
    T = params.get("T")
    layers = params.get("layers")

    if method == "dmp_est":
        return dmp_est(graph, prior_probs, T=T)

    if method == "dmp_est_r2":
        return dmp_est_r2(graph, prior_probs, T=T)

    if method == "swe":
        return swe(graph, prior_probs, T=T)

    if method == "swe_cavity":
        return swe_cavity(graph, prior_probs, T=T)

    if method == "additive_swe":
        return additive_swe(graph, prior_probs, num_steps=T)

    if method == "additive_swe_cavity":
        return additive_swe_cavity(graph, prior_probs, num_steps=T)

    if method == "swe_no":
        return swe_no(
            graph,
            prior_probs,
            T=T,
            a=1.0,
            layers=layers,
        )

    if method == "swe_no_cavity":
        return swe_no_cavity(
            graph,
            prior_probs,
            T=T,
            a=1.0,
            layers=layers,
        )

    if method == "swe_hib_cavity":
        return swe_hib_cavity(
            graph,
            prior_probs,
            T=T,
            eps=1e-20,
        )

    if method == "Naive":
        return Naive(
            graph,
            prior_probs,
            T=T,
            eps=1e-20,
        )

    if method == "ALE_heuristic":
        return ALE_heuristic(
            graph,
            prior_probs,
            num_steps=T,
            diagnostics=diagnostics,
        )

    if method == "ALE2":
        return ALE2(
            graph,
            prior_probs,
            num_steps=T,
            diagnostics=diagnostics,
        )

    if method == "modified_ALE":
        return modified_ALE(
            graph,
            prior_probs,
            num_steps=T,
            diagnostics=diagnostics,
        )

    # IPL2 in the paper; retained implementation name for compatibility.
    if method == "modified_ALE2":
        return modified_ALE2(
            graph,
            prior_probs,
            num_steps=T,
            diagnostics=diagnostics,
        )

    if method == "cavity_ALE":
        return cavity_ALE(
            graph,
            prior_probs,
            num_steps=T,
        )

    if method == "modified_ALE_cavity":
        return modified_ALE_cavity(
            graph,
            prior_probs,
            num_steps=T,
        )

    if method == "SPM":
        return SPM(graph, prior_probs)

    if method == "SP1M":
        return SP1M(graph, prior_probs)

    if method == "dmp_inf":
        return dmp_inf(
            graph,
            prior_probs,
            eps=1e-20,
            max_iter=100,
            diagnostics=diagnostics,
        )

    if method == "sss":
        return sss(
            graph,
            prior_probs,
            tol=1e-8,
            max_iter=100,
            eps=1e-12,
            diagnostics=diagnostics,
        )

    raise ValueError(f"Unknown benchmark method: {method}")




CLIPPING = {"ALE_heuristic", "modified_ALE", "ALE2", "modified_ALE2"}
CONVERGENCE = {"dmp_inf", "sss"}


def read_archive(path):
    with ZipFile(path) as z:
        def read(name):
            files = [p for p in z.namelist() if Path(p).name == name and "/analysis/" not in p]
            if len(files) != 1:
                raise ValueError(f"Expected exactly one {name}: {files}")
            return pd.read_csv(z.open(files[0]), float_precision="round_trip")
        return tuple(read(n + ".csv") for n in
                     ("graphs", "instances", "selected_hyperparameters", "benchmark_results"))


def validate_manifests(graphs, instances, selected, old):
    for df, keys in [(graphs, ["graph_id"]), (instances, ["instance_id"]),
                     (selected, ["setting_id", "method"]), (old, ["instance_id", "method"])]:
        if df.duplicated(keys).any():
            raise ValueError(f"Duplicate manifest keys: {keys}")
    held = instances[(instances["split"] == "test") & (instances["status"] == "ok")]
    joined = old.merge(held[["instance_id", "setting_id"]], on=["instance_id", "setting_id"],
                       validate="many_to_one", how="left", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Archived benchmark includes unknown held-out instance")
    if set(held["instance_id"]) != set(old["instance_id"]):
        raise ValueError("Archived successful held-out instances and benchmark rows differ")
    if not set(held["graph_id"]).issubset(graphs["graph_id"]):
        raise ValueError("Missing archived graph metadata")
    expected = held[["instance_id", "setting_id"]].merge(selected[["setting_id", "method"]], on="setting_id")
    if set(zip(expected.instance_id, expected.method)) != set(zip(old.instance_id, old.method)):
        raise ValueError("Archived evaluation grid differs from selected settings")
    lookup = {(r.setting_id, r.method): json.loads(r.params_json)
              for r in selected.itertuples(index=False)}
    for row in old.itertuples(index=False):
        if lookup.get((row.setting_id, row.method)) != json.loads(row.params_json):
            raise ValueError(f"Frozen parameter mismatch: {row.instance_id}, {row.method}")
    return lookup


def reconstruct_graph(row):
    if "dataset" in row and pd.notna(row["dataset"]):
        graph = load_dataset(row["dataset"], seed=int(row["load_seed"]))
    else:
        graph, meta = sb.generate_benchmark_graph(
            graph_family=row["graph_family"], n=int(row["n"]),
            target_mean_degree=float(row["target_mean_degree"]),
            graph_seed=int(row["graph_seed"]), ICGraph=ICGraph)
        if meta["generator_params"] != json.loads(row["generator_params_json"]):
            raise ValueError("Synthetic generator parameters changed")
    if (graph.n, graph.m) != (int(row["n"]), int(row["m"])):
        raise ValueError(f"Graph size changed: {row['graph_id']}")
    return graph


def reconstruct_instance(graph, row):
    prior, selected = rb.make_exact_seed_prior(
        graph.n, float(row["requested_seed_fraction"]), int(row["seedset_seed"]),
        dtype=np.float32)
    if len(selected) != int(row["seed_count"]):
        raise ValueError("Seed count changed")
    base = make_base_probabilities(graph, edge_model=row["edge_model"],
                                   heterogeneous_seed=int(row["edge_seed"]),
                                   dirichlet_concentration=float(row["dirichlet_concentration"]))
    inst = copy.copy(graph)
    inst.prob = scaled_edge_probabilities(base, row["alpha"]).astype(graph.prob.dtype)
    for k, value in edge_probability_summary(inst.prob).items():
        if k in row and pd.notna(row[k]) and not np.isclose(value, row[k], rtol=1e-5, atol=1e-7):
            raise ValueError(f"Edge probability mismatch: {k}: {value} vs {row[k]}")
    start = time.perf_counter()
    truth = rb.probability_array(optimized_independent_cascade(
        inst, prior, int(row["mc_num_sim"]), seed=int(row["mc_seed"])), graph.n)
    mc_time = time.perf_counter() - start
    mask = prior == 1
    if not np.all(truth[mask] == 1):
        raise ValueError("MC seed values not one")
    return inst, prior, truth, mc_time


def auc_metadata(truth, mask):
    ref = truth[~mask]
    q = float(np.percentile(ref, 95))
    positive = int(np.count_nonzero(ref >= q))
    return dict(n_nonseed=len(ref), auc_threshold=q, auc_n_positive=positive,
                auc_positive_fraction=positive / len(ref),
                auc_defined=0 < positive < len(ref))


def measure_method(method, graph, prior, truth, params, *, warm=True):
    # Warm/precompute outside the timed interval, consistently for all methods.
    graph.ensure_incoming()
    graph.ensure_reverse()
    if method == "dmp_est_r2":
        graph.ensure_r2_triangles()
    if warm:
        run_method_fixed(method, graph, prior, params)
    start = time.perf_counter()
    pred = rb.probability_array(run_method_fixed(method, graph, prior, params), graph.n)
    runtime = time.perf_counter() - start
    mask = prior == 1
    all_metrics = evaluate_predictions(pred, truth)
    metrics = evaluate_predictions(pred, truth, seed_mask=mask)
    diag = {}
    if method in CLIPPING | CONVERGENCE:
        check = rb.probability_array(run_method_fixed(method, graph, prior, params, diag), graph.n)
        if not np.array_equal(pred, check):
            raise ValueError("Diagnostics changed predictions")
    for key in ("layer_raw_min", "layer_raw_max", "final_residual"):
        if key in diag and not np.isfinite(diag[key]):
            diag[key] = None
    if method in CLIPPING:
        den = diag["layer_entries"]
        for side in ("below_zero", "above_one"):
            diag[f"layer_{side}_rate"] = diag[f"layer_{side}_count"] / den if den else None
    seed_exact = bool(np.all(pred[mask] == 1))
    if seed_exact:
        frac = np.mean(~mask)
        if not np.isclose(metrics["RMSE"] * np.sqrt(frac), all_metrics["RMSE"], atol=1e-12):
            raise ValueError("RMSE seed-exclusion invariant failed")
        if not np.isclose(metrics["MAE"] * frac, all_metrics["MAE"], atol=1e-12):
            raise ValueError("MAE seed-exclusion invariant failed")
    return pred, dict(**metrics, **{f"{k}_all": v for k, v in all_metrics.items()},
                      **diag, **auc_metadata(truth, mask),
                      seed_exact=seed_exact, runtime_sec=runtime)


def atomic_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def run(archive, output, limit=None, save_vectors=True):
    graphs, instances, selected, old = read_archive(archive)
    lookup = validate_manifests(graphs, instances, selected, old)
    output.mkdir(parents=True, exist_ok=True)
    import subprocess
    with archive.open("rb") as f:
        archive_sha = hashlib.file_digest(f, "sha256").hexdigest()
    config = dict(archive_sha256=archive_sha,
                  version=1, limit=limit, save_vectors=save_vectors,
                  python=platform.python_version(), numpy=np.__version__,
                  pandas=pd.__version__, platform=platform.platform(),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    manifest = output / "rerun_config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Output directory belongs to a different rerun")
    elif any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    else:
        manifest.write_text(json.dumps(config, indent=2))
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    rows = instances.set_index("instance_id", drop=False)
    graph_rows = graphs.set_index("graph_id", drop=False)
    ids = old["instance_id"].drop_duplicates().tolist()
    if limit is not None:
        ids = ids[:limit]
    current_id = None
    warmed = set()
    for iid in ids:
        target = checkpoints / (iid + ".csv")
        if target.exists():
            continue
        row = rows.loc[iid]
        if row["graph_id"] != current_id:
            graph = reconstruct_graph(graph_rows.loc[row["graph_id"]])
            graph.ensure_incoming()
            graph.ensure_reverse()
            if "dmp_est_r2" in old["method"].values:
                graph.ensure_r2_triangles()
            current_id = row["graph_id"]
        inst, prior, truth, mc_time = reconstruct_instance(graph, row)
        # Keep reference drift visible rather than assuming bit-identical MC.
        reference = dict(mc_runtime_sec=mc_time, mc_mean=float(truth.mean()),
                         archived_mc_mean=row["true_mean"],
                         mc_mean_delta=float(truth.mean() - row["true_mean"]),
                         mc_mean_matches=bool(np.isclose(truth.mean(), row["true_mean"], rtol=0, atol=1e-7)),
                         actual_seed_count=int(np.count_nonzero(prior == 1)),
                         alpha=float(row["alpha"]))
        vectors = dict(seed_indices=np.flatnonzero(prior == 1), mc_marginals=truth)
        reference.update({f"replay_{k}": v for k,v in rb.probability_vector_summary("true", truth).items()})
        reference["replay_true_secondary_activation"] = rb.secondary_activation(truth, prior)
        reference.update(auc_metadata(truth, prior == 1))
        results = []
        for prev in old[old["instance_id"] == iid].itertuples(index=False):
            params = lookup[(prev.setting_id, prev.method)]
            result = dict(instance_id=iid, setting_id=prev.setting_id,
                          method=prev.method, params_json=json.dumps(params, sort_keys=True),
                          param_T=params.get("T"), param_layers=params.get("layers"),
                          archived_RMSE=prev.RMSE, archived_MAE=prev.MAE,
                          archived_status=prev.status, **reference)
            if hasattr(prev, "dataset"):
                result["dataset"] = prev.dataset
            try:
                warm_key = (prev.method, inst.prob.dtype.str)
                pred, metrics = measure_method(prev.method, inst, prior, truth, params,
                                               warm=warm_key not in warmed)
                warmed.add(warm_key)
                if prev.status == 'ok':
                    metrics['archived_rmse_matches'] = bool(np.isclose(metrics['RMSE_all'], prev.RMSE, rtol=1e-5, atol=2e-7))
                    metrics['archived_mae_matches'] = bool(np.isclose(metrics['MAE_all'], prev.MAE, rtol=1e-5, atol=2e-7))
                vectors[prev.method] = pred
                result.update(metrics, status="ok", error_type="", error_message="")
            except Exception as exc:
                result.update(status="error", error_type=type(exc).__name__, error_message=str(exc))
            results.append(result)
        if save_vectors:
            temp = target.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **vectors)
            os.replace(temp, target.with_suffix(".npz"))
        atomic_csv(pd.DataFrame(results), target)
        print(iid, pd.Series([r["status"] for r in results]).value_counts().to_dict(), flush=True)
    result = pd.concat([pd.read_csv(checkpoints / (iid + ".csv")) for iid in ids], ignore_index=True)
    atomic_csv(result, output / "benchmark_results.csv")
    # Preserve original metadata separately; do not mix archived MC timings
    # with newly measured analytical inference runtimes in the revised outputs.
    atomic_csv(instances, output / "archived_instances.csv")
    replayed = instances[instances.instance_id.isin(ids)].copy()
    reference_rows = result.drop_duplicates("instance_id").set_index("instance_id")
    replayed = replayed.set_index("instance_id")
    for field in ("mc_runtime_sec", "true_mean", "true_std", "true_q10", "true_q50",
                  "true_q90", "true_secondary_activation"):
        if field in replayed:
            replayed["archived_" + field] = replayed[field]
        source = field if field == "mc_runtime_sec" else "replay_" + field
        if source in reference_rows:
            replayed[field] = reference_rows[source]
    for field in ("n_nonseed", "auc_threshold", "auc_n_positive", "auc_positive_fraction", "auc_defined"):
        replayed[field] = reference_rows[field]
    atomic_csv(replayed.reset_index(), output / "instances.csv")
    atomic_csv(graphs, output / "graphs.csv")
    atomic_csv(selected, output / "selected_hyperparameters.csv")
    # Explicit validation report: archived failures are not silently dropped.
    compare = result[result["archived_status"] == "ok"]
    check = {"n_rows": len(result), "n_errors": int(result.status.ne("ok").sum()),
             "n_archived_successes": len(compare),
             "n_mc_mean_mismatches": int((~result["mc_mean_matches"].eq(True)).sum()),
             "n_rmse_mismatches": int((~compare["archived_rmse_matches"].eq(True)).sum()) if "archived_rmse_matches" in compare else len(compare),
             "n_mae_mismatches": int((~compare["archived_mae_matches"].eq(True)).sum()) if "archived_mae_matches" in compare else len(compare)}
    (output / "validation_summary.json").write_text(json.dumps(check, indent=2))
    print("Replay validation:", check, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-vectors", action="store_true")
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    run(a.archive, a.output, a.limit, not a.no_vectors)
