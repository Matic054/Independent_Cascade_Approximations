# Journal revision: reproduction instructions

Use Python 3.12. The archived replay and smoke tests use NumPy 2.2.6, Numba 0.61.2, pandas 2.2.3, NetworkX 3.4.2, SciPy 1.15.3 and scikit-learn 1.6.1. Figure scripts use Matplotlib 3.10.8 and Jinja2 3.1.6 (pandas LaTeX export). Install the tested environment with pip install -r requirements-reproduction.txt. Run commands from the repository root, and set NUMBA_NUM_THREADS, OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 for the recorded single-thread protocol.

## Principal benchmark (Sections 5–6, Appendix C)

The original benchmark notebook and drivers implement the calibration and original held-out protocol. Keep the original all-node calibration objective and frozen hyperparameters. Do not select hyperparameters on the test split. The revised held-out replay evaluates non-seed nodes and records clipping and convergence diagnostics. Download the seven source graphs described in data/README.md. Supply the original benchmark ZIP files (four required manifests: graphs.csv, instances.csv, selected_hyperparameters.csv, benchmark_results.csv).

```bash
python revision_rerun.py /path/to/real_world_benchmark.zip results/real_world_revision --no-vectors
python revision_rerun.py /path/to/synthetic_benchmark.zip results/synthetic_revision --no-vectors
```

Inspect validation_summary.json in each output directory. Expected counts: 18,240 real-world evaluations; 43,200 synthetic evaluations (six archived failures). Require no MC mean or archived all-node RMSE/MAE discrepancies. New wall-clock measurements are hardware-dependent; do not overwrite or relabel historical timing data. For exact numerical reproduction of reported timing and frontier membership use the original revised-result CSVs, not newly measured timings.

## Analysis (no new cascade simulation)

Place the archived corrected benchmark CSVs in results/real_world_revision and results/synthetic_revision, or use the freshly replayed results above. The former is required for reproducing the exact reported runtime measurements.

```bash
python analysis/revision_supplementary_analysis.py --out results/paper --clustering
python analysis/paired_dmp_uncertainty.py results/paper/paired_instance_results.csv --bootstrap 10000 --seed 42 --out results/paper
python analysis/plot_clustering_improvement.py results/paper/synthetic_clustering_rmse.csv results/paper/real_clustering_rmse.csv
python make_paper_benchmark_outputs.py --real results/real_world_revision/benchmark_results.csv --synthetic results/synthetic_revision/benchmark_results.csv --out results/paper
python -c "from analysis.paper_analysis import generate_all; generate_all('.')"
python make_network_statistics_table.py --output results/paper/table4.tex --csv results/paper/table4.csv
```

The supplementary analysis validates the complete grid. With --clustering it reconstructs the original graphs (requires the raw real networks). Without it, it does not simulate or reconstruct graphs. Table 5: seed_diffusion_interaction_pct.csv (excludes WikiVote); Table 6: paired bootstrap command; Tables 7 and 9 and Figure 3: pooled medians and RMSE boxplots; Table 8: clipping_by_diffusion.csv and clipping_overall.csv (pooled counts, multiply rates by 100); Table 10: pareto_frequency_all_methods.csv (successful evaluations as denominators). The general analysis also produces the domain, seed-fraction, target-diffusion, model and paired summaries for Section 6.

## Figure 1: matched propagation horizons

```bash
for rep in r00 r01 r02 r03 r04; do
  python dmp_matched_horizons.py "$rep" --output "results/matched_horizons/$rep"
done
python analysis/plot_matched_horizons.py results/matched_horizons/r*/summary.json
```

The figure in the manuscript uses all-node RMSE and the replicate with median eventual RMSE reduction at depth 12 as the connected curve (not a pointwise median across replicates). The runner uses 50,000 shared MC cascades for each of five archived instances. For a quick end-to-end check only, use python dmp_matched_horizons.py r03 --smoke; it writes 100-trial results to a separate smoke directory. The implementation uses T cavity updates followed by a node readout: effective depth T+1.

## Table 11: downstream IM (Section 6.6)

```bash
python downstream_im_study.py --edge-model constant --p 0.30 --n 1000 --replicates 3 --budgets 10 50 --mc-trials 50000 --seed 20261130 --out results/downstream_im
python analysis/summarize_downstream_im.py results/downstream_im/results.csv
```

The runner uses calibrated estimator parameters, float64 probabilities, shared MC outcomes and one greedy trajectory per method. NetHEPT requires data/NetHEHT.txt. The manuscript contains 84 evaluations. Other edge models supported by the historical runner are not part of this manuscript.

## Table C1: preprocessing

On Linux with lscpu, after downloading the seven source graphs:
```bash
python profile_dmp2_preprocessing.py --out results/dmp2_preprocessing
```
The script records three fresh triangle-index builds per graph, retained index bytes, and hardware metadata. Report the median build time and decimal MB (bytes / 1e6). Timings on different hardware are not expected to match.

## Section 5.1: partial MIA benchmark

The preliminary MIA comparison was run using the standard benchmark scripts. The MIA implementation is retained in `GraphIC.py`; no separate MIA experiment or analysis script is required. MIA was excluded from the principal benchmark, so it is not included in the default corrected held-out replay.

## Archived data and checksums

The following verified archives are separate from the source tree. They are not yet hosted by this repository; obtain the archives from the authors. SHA-256 is computed on the ZIP bytes, independent of the local filename.

| Archive | SHA-256 |
|---|---|
| `real_world_benchmark.zip` | `571fec3053adb44ae0aaa6683e95b76b8fa35b268e58eb1b3fe4e5341a593c5f` |
| `synthetic_benchmark.zip` | `43c2f88a394bca4af7aba92439970b017d1c298a5f29a101d97121da3fd31465` |
| `revision_analysis_complete.zip` | `0decb50f5e0e58047fc74fbb1d1bb3a9d013df91dd1e69f0b5716121fb748c89` |
| `downstream_im.zip` | `372b5f24a1b53e8374ef042378cb83061256a1a97b39a6baf29d2b3bb96af541` |
| `real_world_benchmark_mia.zip` | `ff37f0d2aebd3484bbb50bde9654a0ebc49943b75f6ed1defa3755a4abad68a6` |

Extract `revision_analysis_complete.zip` outside the source tree and copy its `results/real_world_revision` and `results/synthetic_revision` directories into the repository's `results/` directory. It also contains archived analysis and clustering summaries. To regenerate Figure 2 without reconstructing the graphs, supply the archived `analysis_revision_extra/synthetic_clustering_rmse.csv` and `analysis_revision_extra/real_clustering_rmse.csv` directly to the plotting script. The downstream archive contains `downstream_im/results.csv` and per-realization Monte Carlo counts. The historical matched-horizon summaries and preprocessing timings are additional archived outputs, not included in these five ZIP files.

The six synthetic failures are retained in the original results, not silently imputed. Smoke tests exercise the code and compact archived fixtures; they are not a full reproduction of the published experiment.
