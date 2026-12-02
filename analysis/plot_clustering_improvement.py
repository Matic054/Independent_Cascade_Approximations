"""Figure 2 from the graph-level clustering summaries (no simulations)."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

def plot(synthetic, real, output):
    synth, rw = pd.read_csv(synthetic), pd.read_csv(real)
    # Earlier archived summaries encode target degree in graph_id only.
    if "target_mean_degree" not in synth:
        if "graph_id" not in synth:
            raise ValueError("Expected target_mean_degree or archived graph_id")
        synth["target_mean_degree"] = pd.to_numeric(
            synth.graph_id.str.extract(r"__d(4|10|20)__test__r\d+$")[0], errors="coerce"
        )
    if not synth.target_mean_degree.isin([4, 10, 20]).all():
        raise ValueError("Unexpected or missing target mean degree")
    families = ["ErdosRenyi", "BarabasiAlbert", "HolmeKim", "StochasticBlockModel", "WattsStrogatz"]
    labels = ["Erdős–Rényi", "Barabási–Albert", "Holme–Kim", "SBM", "Watts–Strogatz"]
    colors = dict(zip(families, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))
    markers = {4:"o", 10:"s", 20:"^"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, g, letter in zip(axes.flat, (.10,.35,.60), "ABC"):
        d = synth[synth.target_secondary_activation.round(2).eq(g)]
        if len(d) != 75:
            raise ValueError(f"Expected 75 synthetic topologies at g={g}, got {len(d)}")
        for (family, degree), q in d.groupby(["domain","target_mean_degree"]):
            ax.scatter(q.clustering,q.median_rmse_reduction,color=colors[family],marker=markers[degree],s=22,alpha=.8)
        rho = d.clustering.corr(d.median_rmse_reduction,method="spearman")
        ax.set_title(f"{letter}  Synthetic, g* = {g:.2f} (ρ = {rho:.2f})",loc="left",fontsize=10)
        ax.set_yscale("symlog",linthresh=1e-7)
        ax.axhline(0,color="grey",lw=.7)
    ax=axes[1,1]
    if len(rw)!=7:
        raise ValueError("Expected seven real topologies")
    ax.scatter(rw.clustering,rw.median_rmse_reduction,s=25)
    for row in rw.itertuples():
        ax.annotate(row.domain,(row.clustering,row.median_rmse_reduction),xytext=(4,4),textcoords="offset points",fontsize=7)
    rho=rw.clustering.corr(rw.median_rmse_reduction,method="spearman")
    ax.set_title(f"D  Real networks (ρ = {rho:.2f})",loc="left",fontsize=10)
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.set_xlabel("Average local clustering")
    for ax in axes[:,0]:
        ax.set_ylabel("Median paired RMSE reduction")
    handles=[Line2D([],[],marker="o",color=colors[f],linestyle="None",label=l) for f,l in zip(families,labels)]
    handles += [Line2D([],[],marker=m,color="grey",linestyle="None",label=f"Mean degree {d}") for d,m in markers.items()]
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.08,1,1))
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("synthetic",type=Path)
    p.add_argument("real",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/paper/clustering_improvement.pdf"))
    a=p.parse_args()
    plot(a.synthetic,a.real,a.out)
