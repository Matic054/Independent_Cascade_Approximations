"""Small deterministic tests for revision analysis and manuscript figure generation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from GraphIC import ICGraph, cavity_ALE
from dmp_matched_horizons import activation_counts
from analysis.revision_supplementary_analysis import frontier, clipping_summary
from analysis.plot_clustering_improvement import plot
from analysis.paired_dmp_uncertainty import block_bootstrap
from make_paper_benchmark_outputs import process_one
from analysis.paper_analysis import paired_instances, plot_pooled_rmse_boxplot

ROOT = Path(__file__).resolve().parents[1]

class ReleaseTests(unittest.TestCase):
    def test_cavity_ale_horizon_and_clipping_order(self):
        # One propagation update is one edge. Layer zero is not an update.
        g = ICGraph.from_edges(3,[0,1],[1,2],[.4,.5])
        np.testing.assert_allclose(cavity_ALE(g,[1,0,0],1),[1,.4,0],atol=1e-7)
        np.testing.assert_allclose(cavity_ALE(g,[1,0,0],2),[1,.4,.2],atol=1e-7)
        # Raw incoming mass 1.5 at node 2; removing the reverse contribution
        # of .1 must leave 1.4 before clipping the cavity state to 1.
        # A half-probability return edge exposes incorrect early clipping.
        g = ICGraph.from_edges(4,[0,1,3,2],[2,2,2,0],[1,1,1,.5])
        np.testing.assert_allclose(cavity_ALE(g,[.1,.7,0,.7],2)[0],.6,atol=1e-7)

    def test_matched_horizon_counts(self):
        arrivals,eventual=activation_counts(np.array([0,1,2,2]),np.array([1,2]),np.ones(2),np.array([0]),10,1,np.random.default_rng(42))
        np.testing.assert_array_equal(arrivals,[[10,0,0],[0,10,0]])
        np.testing.assert_array_equal(eventual,[10,10,10])

    def test_frontier_and_bootstrap(self):
        df=pd.DataFrame(dict(source_type=["real"]*4,instance_id=["a"]*4,method=list("abcd"),runtime_sec=[1,1,2,3],RMSE=[.2,.2,.1,.3]))
        self.assertEqual(frontier(df).on_frontier.tolist(),[True,True,True,False])
        p=pd.DataFrame(dict(domain=["WS"]*4,target_mean_degree=[4]*4,graph_id=["a","a","b","b"],delta=[.2]*4,relative=[.5]*4))
        v=block_bootstrap(p,20,np.random.default_rng(42),["domain","target_mean_degree"],"graph_id")
        self.assertAlmostEqual(v["relative_ci95_lo"],.5)
        self.assertAlmostEqual(v["relative_ci95_hi"],.5)

    def test_clipping_pooled_not_mean(self):
        p=pd.DataFrame(dict(method=["ALE","ALE"],RMSE=[.1,.2],layer_entries=[2,10],layer_above_one_count=[1,1],layer_below_zero_count=[0,0],layer_raw_min=[0.,0.],layer_raw_max=[2.,2.]))
        out=clipping_summary(p,["method"])
        self.assertAlmostEqual(out.iloc[0].layer_above_one_pooled_rate,2/12)

    def test_paper_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)
            data=pd.DataFrame(dict(setting_id=["s__s0.01__g0.10"]*2,instance_id=["a","a"],method=["dmp_est","dmp_est_r2"],RMSE=[.02,.01],MAE=[.01,.005],Pearson=[.9,.95],Spearman=[.9,.95],AUC=[.9,.95],runtime_sec=[.1,.2],status=["ok","ok"],n_nonseed=[10,10]))
            data.to_csv(t/"benchmark.csv",index=False)
            process_one(t/"benchmark.csv",t,"test","Smoke",by_g=False)
            self.assertTrue((t/"test_pooled_rmse.pdf").stat().st_size>100)
            result=pd.read_csv(t/"test_pooled_metric_medians.csv")
            self.assertEqual(result.iloc[0].method,"dmp_est_r2")
            self.assertAlmostEqual(result.iloc[0].RMSE,.01)

    def test_grouped_analysis_exact_ties(self):
        df=pd.DataFrame(dict(instance_id=["a","a","b","b"],method=["dmp_est","dmp_est_r2"]*2,RMSE=[.02,np.nextafter(.02,0),.02,.02],MAE=[.01]*4,Spearman=[.9]*4,Pearson=[.9]*4,AUC=[.9]*4,runtime_sec=[.1]*4))
        paired=paired_instances(df,"dmp_est_r2","dmp_est")
        self.assertEqual(paired.a_wins.tolist(),[True,False])
        self.assertEqual(paired.tie.tolist(),[False,True])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"plot.png"
            plot_pooled_rmse_boxplot(df,p,"Smoke")
            self.assertTrue(p.stat().st_size>100)

    def test_clustering_figure(self):
        families=["ErdosRenyi","BarabasiAlbert","HolmeKim","StochasticBlockModel","WattsStrogatz"]
        rows=[dict(graph_id=f"{f}__d{d}__test__r{r:02d}",domain=f,target_mean_degree=d,target_secondary_activation=g,clustering=.01+.02*i+.001*r,median_rmse_reduction=.001*(i+1)) for g in (.1,.35,.6) for i,f in enumerate(families) for d in (4,10,20) for r in range(5)]
        real=[dict(domain=str(i),clustering=.1*i,median_rmse_reduction=.001*i) for i in range(7)]
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)
            pd.DataFrame(rows).to_csv(t/"synthetic.csv",index=False)
            pd.DataFrame(real).to_csv(t/"real.csv",index=False)
            plot(t/"synthetic.csv",t/"real.csv",t/"figure.pdf")
            self.assertTrue((t/"figure.pdf").stat().st_size>100)
            # Historical archive omits the explicit target degree column.
            pd.DataFrame(rows).drop(columns="target_mean_degree").to_csv(t/"legacy.csv",index=False)
            plot(t/"legacy.csv",t/"real.csv",t/"legacy.pdf")
            self.assertTrue((t/"legacy.pdf").stat().st_size>100)

    def test_matched_horizon_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)
            files=[]
            for r in range(5):
                p=t/f"r{r:02d}.json"
                p.write_text(json.dumps({"replicate":f"r{r:02d}","horizons":[dict(depth=d,dmp_finite_rmse=.01*d,dmp2_finite_rmse=.008*d,dmp_eventual_rmse=.1+.001*r,dmp2_eventual_rmse=.09) for d in range(1,21)]}))
                files.append(str(p))
            subprocess.run([sys.executable,str(ROOT/"analysis/plot_matched_horizons.py"),*files,"--out",str(t/"figure.pdf")],check=True)
            self.assertTrue((t/"figure.pdf").stat().st_size>100)

if __name__=="__main__":
    unittest.main()
