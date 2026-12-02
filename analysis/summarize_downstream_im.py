"""Table 11 and DMP2-versus-DMP paired comparisons from the constant-p study."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = ["WD","IPL","NM","SWE-NO","DMP","DMP2"]
NETWORKS = ["NetHEPT","WattsStrogatz","HolmeKim"]

def summarize(df, full=True):
    keys=["network","replicate","k","method"]
    if df.duplicated(keys).any():
        raise ValueError("Duplicate IM rows")
    if full:
        expected={(f,r,k,m) for f in NETWORKS for r in range(1,2 if f=="NetHEPT" else 4) for k in (10,50) for m in METHODS}
        if set(df[keys].itertuples(index=False,name=None)) != expected:
            raise ValueError("Expected the complete 84-row constant-p experiment")
        if not (np.allclose(df.p,.30) and df.mc_trials.eq(50000).all()):
            raise ValueError("Not the manuscript configuration")
    if "edge_model" in df and not df.edge_model.fillna("constant").eq("constant").all():
        raise ValueError("Only constant transmission probabilities belong in Table 11")
    wide=df.pivot(index=keys[:3],columns="method",values="mc_spread")
    if wide.isna().any().any() or set(wide.columns)!=set(METHODS):
        raise ValueError("Incomplete paired IM results")
    gain=100*wide.sub(wide.WD,axis=0).div(wide.WD,axis=0)
    table=gain.groupby(["network","k"]).median().T.reindex(METHODS)
    table=table.reindex(columns=[(f,k) for f in NETWORKS for k in sorted(df.k.unique()) if (f,k) in table.columns])
    comparison=pd.DataFrame({"spread_dmp":wide.DMP,"spread_dmp2":wide.DMP2,"difference":wide.DMP2-wide.DMP,"relative_pct":100*(wide.DMP2-wide.DMP)/wide.DMP})
    return table, comparison

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/paper"))
    p.add_argument("--smoke",action="store_true",help="Allow small test output, not paper results")
    a=p.parse_args()
    table,paired=summarize(pd.read_csv(a.input),full=not a.smoke)
    a.out.mkdir(parents=True,exist_ok=True)
    table.to_csv(a.out/"table11_im_gain_pct.csv")
    paired.to_csv(a.out/"im_dmp2_vs_dmp.csv")
    print(table.round(2).to_string())
    print("Wins/ties/losses:",(paired.difference>0).sum(),(paired.difference==0).sum(),(paired.difference<0).sum())
    print("Median relative improvement (%):",paired.relative_pct.median())
