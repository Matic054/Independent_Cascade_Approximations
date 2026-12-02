# Revised held-out evaluation

Use the original ZIP archives as read-only manifests. From the repository root
(with the original real-world dataset files in `data/`):

```bash
python revision_rerun.py /path/to/real_world_benchmark.zip results/real_world_revision
python revision_rerun.py /path/to/synthetic_benchmark.zip results/synthetic_revision
```

For a limited test append `--limit 1` and use a different output directory.
The original selected configurations and method lists are read from the archive;
the stored graph/seed/edge/MC seeds and calibrated alpha are replayed directly.
There is no new tuning or pilot calibration. Original files are untouched.

`RMSE`, `MAE`, `Pearson`, `Spearman`, `AUC` refer to non-seed nodes;
the `*_all` columns retain the old metric definitions for regression checks.
Single-class AUC and constant-vector correlations are undefined (CSV blank).
Clipping counts refer to all propagated node-layer entries; final additive
clipping is separate and also recorded on non-seed nodes. ALE/ALE2 have T-1
updates; IPL/IPL2 have T. Empty layer denominators yield undefined rates.
Diagnostics are measured in a separate untimed execution.
The per-instance NPZ files preserve lossless MC and prediction vectors.
Use `--no-vectors` only if storage is prohibitive.
The original instance manifest is retained as archived_instances.csv; instances.csv
contains the replayed held-out metadata with fresh MC timings and AUC label counts.
The output manifest prevents resuming incompatible configurations. Completed
instance checkpoints are atomic; for failed method rows inspect the errors and
delete that instance's checkpoint CSV before retrying. Do not mix different
commits or environments. Compare archived RMSE/MAE and MC means before trusting
the revised results: graph size/edge statistics alone cannot prove identity.

The smoke workflow uses three archived instance fixtures and the original MC
budgets, and checks frozen configurations, metrics, clipping, resume and
archived all-node errors. It does not launch the full benchmark.
