"""Summarize real-world DMP2 relative RMSE gains by seed fraction and diffusion.

Pass paired_instance_results.csv or the ZIP archive containing it.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.input.suffix.lower() == ".zip":
        with ZipFile(args.input) as archive:
            matches = [name for name in archive.namelist()
                       if Path(name).name == "paired_instance_results.csv"]
            if len(matches) != 1:
                raise ValueError("Expected exactly one paired_instance_results.csv")
            with archive.open(matches[0]) as file:
                pairs = pd.read_csv(file)
    else:
        pairs = pd.read_csv(args.input)

    # WikiVote only has feasible weak-diffusion settings in this benchmark.
    real = pairs.loc[(pairs["source_type"] == "real") &
                     (pairs["domain"] != "WikiVote")].copy()
    if real.empty or real.duplicated("instance_id").any():
        raise ValueError("Expected unique real-world paired instances")
    s, g = "requested_seed_fraction", "target_secondary_activation"
    counts = real.groupby(["domain", s, g]).size().unstack([s, g])
    if counts.shape != (6, 12) or counts.isna().any().any():
        raise ValueError("Expected six networks with all twelve regimes")

    # Relative reductions are invariant to seed exclusion when seeds are exact.
    base = real["RMSE_r1"].where(real["RMSE_r1"] > 0)
    real["relative_pct"] = 100 * (real["RMSE_r1"] - real["RMSE_r2"]) / base
    grouped = real.groupby([s, g])["relative_pct"]
    print("Median paired relative RMSE reduction (%)")
    print(grouped.median().unstack().to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nValid relative reductions per cell:")
    print(grouped.count().unstack().to_string())


if __name__ == "__main__":
    main()
