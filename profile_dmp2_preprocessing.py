"""Measure triangle-index construction and hardware metadata for Table C1."""
import csv
import gc
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
from copy import copy
from pathlib import Path
from time import perf_counter

from utilities import load_dataset

expected_sizes = {
    "NetHept": (15229, 62752),
    "WikiVote": (7115, 103689),
    "Enron": (36692, 367662),
    "Epinions": (75879, 508837),
    "Slashdot": (82168, 870161),
    "CondMat": (23133, 186878),
    "citHepTh": (27770, 352768),
}
import argparse
parser = argparse.ArgumentParser(description="Reproduce Table C1 (Linux).")
parser.add_argument("--out", type=Path, default=Path("results/dmp2_preprocessing"))
parser.add_argument("--datasets", nargs="+", choices=list(expected_sizes), default=list(expected_sizes))
args = parser.parse_args()
output = args.out
output.mkdir(parents=True, exist_ok=True)
def git_commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

hardware = {
    "cpu": json.loads(subprocess.check_output(["lscpu", "--json"], text=True)),
    "affinity_logical_cpus": len(os.sched_getaffinity(0)),
    "memory": Path("/proc/meminfo").read_text().splitlines()[0],
    "os": platform.freedesktop_os_release()["PRETTY_NAME"],
    "kernel": platform.release(),
    "runner_image": os.environ.get("ImageOS"),
    "image_version": os.environ.get("ImageVersion"),
    "python": platform.python_version(),
    "packages": {
        name: importlib.metadata.version(name) for name in
        ("numpy", "numba", "pandas", "scipy", "scikit-learn")
    },
    "thread_settings": {
        name: os.environ.get(name) for name in
        ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
    },
    "commit": git_commit(),
}
(output / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
fields = {x["field"].rstrip(":"): x["data"] for x in hardware["cpu"]["lscpu"]}
hardware_summary = {
    "cpu_model": fields.get("Model name"),
    "architecture": fields.get("Architecture"),
    "logical_cpus": hardware["affinity_logical_cpus"],
    "cores_per_socket": fields.get("Core(s) per socket"),
    "threads_per_core": fields.get("Thread(s) per core"),
    "memory": hardware["memory"],
    "os": hardware["os"],
    "image_version": hardware["image_version"],
}
print(json.dumps({"hardware_summary": hardware_summary}), flush=True)

# Warm JIT compilation without timing a benchmark network.
from GraphIC import ICGraph
ICGraph.from_edges(2, [0, 1], [1, 0], [0.5, 0.5]).ensure_reverse()

rows = []
for dataset in args.datasets:
    expected = expected_sizes[dataset]
    started = perf_counter()
    graph = load_dataset(dataset)
    load_sec = perf_counter() - started
    if (graph.n, graph.m) != expected:
        raise ValueError(f"Unexpected graph size for {dataset}: {(graph.n, graph.m)}")
    started = perf_counter()
    graph.ensure_incoming()
    graph.ensure_reverse()
    adjacency_sec = perf_counter() - started

    durations, state_sizes = [], []
    for _ in range(3):
        candidate = copy(graph)
        if candidate._r2_prev is not None:
            raise AssertionError("Triangle index was already cached")
        gc.collect()
        started = perf_counter()
        arrays = candidate.ensure_r2_triangles()
        durations.append(perf_counter() - started)
        state_sizes.append((len(arrays[0]), sum(x.nbytes for x in arrays)))
        del arrays, candidate
    if len(set(state_sizes)) != 1:
        raise AssertionError("Triangle index size changed across repetitions")
    states, bytes_used = state_sizes[0]
    row = {
        "dataset": dataset, "nodes": graph.n, "arcs": graph.m,
        "directed_triangle_states": states, "index_bytes": bytes_used,
        "graph_load_sec": load_sec, "adjacency_setup_sec": adjacency_sec,
        "triangle_build_1_sec": durations[0], "triangle_build_2_sec": durations[1],
        "triangle_build_3_sec": durations[2],
        "triangle_build_median_sec": statistics.median(durations),
    }
    rows.append(row)
    print(json.dumps({"dataset_timing": row}), flush=True)

with (output / "network_timings.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
