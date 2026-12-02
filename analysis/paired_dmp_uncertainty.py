"""Summarize paired DMP₂ gains with stratified block-bootstrap intervals.

Pass paired_instance_results.csv or the ZIP archive containing it.
"""
import argparse
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def read_pairs(path):
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path)
    with ZipFile(path) as archive:
        matches = [
            name for name in archive.namelist()
            if Path(name).name == "paired_instance_results.csv"
        ]
        if len(matches) != 1:
            raise ValueError("Expected exactly one paired_instance_results.csv in the ZIP")
        with archive.open(matches[0]) as file:
            return pd.read_csv(file)


def summarize(pairs):
    delta = pairs["delta"].to_numpy()
    return {
        "n_pairs": len(pairs),
        "n_graphs": pairs["graph_id"].nunique(),
        "median_rmse_reduction": float(np.median(delta)),
        "median_relative_reduction": float(pairs["relative"].median()),
        "dmp2_win_rate": float(np.mean(delta > 0)),
        "tie_rate": float(np.mean(delta == 0)),
    }


def block_bootstrap(pairs, samples, rng, strata_columns, block_column):
    strata = [
        [graph[["delta", "relative"]].to_numpy() for _, graph in stratum.groupby(block_column)]
        for _, stratum in pairs.groupby(strata_columns, sort=True)
    ]
    medians = np.empty((samples, 2))
    for i in range(samples):
        draw = [
            graphs[index]
            for graphs in strata
            for index in rng.integers(len(graphs), size=len(graphs))
        ]
        medians[i] = np.nanmedian(np.concatenate(draw), axis=0)
    interval = np.nanquantile(medians, (0.025, 0.975), axis=0)
    return {
        "rmse_ci95_lo": interval[0, 0],
        "rmse_ci95_hi": interval[1, 0],
        "relative_ci95_lo": interval[0, 1],
        "relative_ci95_hi": interval[1, 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional directory for CSV output")
    args = parser.parse_args()
    if args.bootstrap <= 0:
        parser.error("--bootstrap must be positive")

    pairs = read_pairs(args.input)
    if pairs.duplicated(["source_type", "instance_id"]).any():
        raise ValueError("Expected one row per benchmark instance")
    required = ["source_type", "graph_id", "domain", "RMSE_r1", "RMSE_r2"]
    if pairs[required].isna().any().any():
        raise ValueError("Incomplete paired benchmark rows")
    pairs["delta"] = pairs["RMSE_r1"] - pairs["RMSE_r2"]
    pairs["relative"] = pairs["delta"] / pairs["RMSE_r1"].where(pairs["RMSE_r1"] > 0)
    synthetic = pairs[pairs["source_type"] == "synthetic"]
    real = pairs[pairs["source_type"] == "real"]
    if synthetic.empty or real.empty or synthetic["target_mean_degree"].isna().any():
        raise ValueError("Expected synthetic and real pairs with synthetic degree strata")

    rng = np.random.default_rng(args.seed)
    print(f"Synthetic graph bootstrap ({args.bootstrap:,} samples, seed {args.seed})")
    synthetic_rows = [
        {"group": name, **summarize(rows), **block_bootstrap(
            rows, args.bootstrap, rng, ["domain", "target_mean_degree"], "graph_id"
        )}
        for name, rows in [("Overall", synthetic), *synthetic.groupby("domain", sort=True)]
    ]
    print(pd.DataFrame(synthetic_rows).to_string(index=False, float_format=lambda x: f"{x:.8g}"))

    # The real benchmark reuses seed draws and heterogeneous weights within
    # each dataset and replicate, so keep every setting of that replicate together.
    real = real.assign(replicate=real["instance_id"].str.extract(r"__test__r(\d+)$")[0])
    if real["replicate"].isna().any():
        raise ValueError("Could not identify held-out real-network replicate blocks")
    print("\nReal networks: replicate-block bootstrap conditional on the fixed networks")
    real_rng = np.random.default_rng(args.seed)
    real_rows = [
        {"network": network, **summarize(rows), **block_bootstrap(
            rows, args.bootstrap, real_rng, "domain", "replicate"
        )}
        for network, rows in [("Overall", real), *real.groupby("domain", sort=True)]
    ]
    print(pd.DataFrame(real_rows).to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(synthetic_rows).to_csv(args.out / "table6_synthetic.csv", index=False)
        pd.DataFrame(real_rows).to_csv(args.out / "table6_real.csv", index=False)
    effects = [row["median_rmse_reduction"] for row in real_rows[1:]]
    positive = sum(effect > 0 for effect in effects)
    negative = sum(effect < 0 for effect in effects)
    nonzero = positive + negative
    tail = sum(comb(nonzero, k) for k in range(min(positive, negative) + 1))
    p_value = min(1.0, 2 * tail / 2**nonzero)
    print(f"Two-sided sign test of network medians: {positive} positive, "
          f"{negative} negative, {len(effects)-nonzero} ties, p={p_value:.6g}. "
          "Descriptive for these selected benchmark networks.")


if __name__ == "__main__":
    main()
