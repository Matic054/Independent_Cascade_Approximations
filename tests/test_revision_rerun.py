"""Unit tests plus replay of three archived held-out instances (not a full benchmark)."""
import os
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from GraphIC import ICGraph, SP1M
from revision_rerun import (auc_metadata, evaluate_predictions, measure_method,
                            run, validate_manifests)


class RevisionTests(unittest.TestCase):
    def test_nonseed_metrics_and_ties(self):
        truth = np.array([1., 0., .5, 1., 1.])
        pred = np.array([.1, .1, .7, .9, .8])
        mask = np.array([True, False, False, False, False])
        got = evaluate_predictions(pred, truth, seed_mask=mask)
        expected = evaluate_predictions(pred[1:], truth[1:])
        for k in expected:
            self.assertAlmostEqual(got[k], expected[k])
        self.assertAlmostEqual(got["RMSE"], np.sqrt((.01+.04+.01+.04)/4))
        self.assertAlmostEqual(got["AUC"], 1.)
        self.assertEqual(auc_metadata(truth, mask)["auc_n_positive"], 2)
        self.assertEqual(auc_metadata(truth, mask)["auc_positive_fraction"], .5)
        constant = evaluate_predictions(np.ones(3), np.ones(3))
        self.assertTrue(all(np.isnan(constant[k]) for k in ("AUC","Pearson","Spearman")))
        with self.assertRaises(ValueError):
            evaluate_predictions(np.array([np.nan, .2]), np.ones(2))

    def test_clipping(self):
        # Four deterministic seed inputs to node 4: first-order raw 4,
        # second-order raw 4-6=-2. Node 5 has a single incoming seed.
        graph = ICGraph.from_edges(6, [0,1,2,3,0], [4,4,4,4,5], [1,1,1,1,1])
        prior = np.array([1.,1.,1.,1.,0.,0.])
        truth = np.ones(6)
        for method, steps, lower, upper in [
            ("ALE_heuristic",2,0,1), ("modified_ALE",1,0,1),
            ("ALE2",2,1,0), ("modified_ALE2",1,1,0)]:
            pred, diag = measure_method(method,graph,prior,truth,{"T":steps})
            self.assertEqual(diag["propagation_updates"],1)
            self.assertEqual(diag["layer_entries"],6)
            self.assertEqual(diag["layer_below_zero_count"],lower)
            self.assertEqual(diag["layer_above_one_count"],upper)
            self.assertAlmostEqual(diag["layer_below_zero_rate"],lower/6)
            self.assertAlmostEqual(diag["layer_above_one_rate"],upper/6)
            self.assertEqual(pred[4],0 if lower else 1)
        _, diag = measure_method("ALE2",graph,prior,truth,{"T":1})
        self.assertEqual(diag["layer_entries"],0)
        self.assertIsNone(diag["layer_below_zero_rate"])
        # Seed 0 receives a propagated contribution; non-seed 2 receives
        # two contributions over two layers. Final clipping is not layer clipping.
        cycle = ICGraph.from_edges(3,[0,0,1,1],[1,2,0,2],[1,1,1,1])
        for method in ("ALE_heuristic","ALE2"):
            _, d = measure_method(method,cycle,np.array([1.,0.,0.]),np.ones(3),{"T":3})
            self.assertEqual(d["layer_above_one_count"],0)
            self.assertEqual(d["final_above_one_count"],2)
            self.assertEqual(d["final_nonseed_above_one_count"],1)

    def test_sp1m(self):
        graph = ICGraph.from_edges(4,[0,1],[1,2],[.4,.5])
        pred = SP1M(graph,np.array([1.,0.,0.,0.]))
        np.testing.assert_allclose(pred,[1,.4,.2,0],atol=1e-7)
        graph = ICGraph.from_edges(3,[0,0,1],[1,2,2],[.5,.4,.6])
        np.testing.assert_allclose(SP1M(graph,[1,0,0]),[1,.5,.58],atol=1e-7)


# Compact fixtures transcribed from original graphs.csv, instances.csv,
# selected_hyperparameters.csv and benchmark_results.csv (uploaded archives).
COMMON = dict(split="test",status="ok",edge_model="constant",
              dirichlet_concentration=.5,requested_seed_fraction=.01)
FIXTURES = [
    (dict(graph_id="realbench__NetHept", n=15229,m=62752,dataset="NetHept",load_seed=3546534901),
     dict(instance_id="NetHept__heterogeneous_dirichlet__s0.200__g0.60__test__r00",
          setting_id="NetHept__heterogeneous_dirichlet__s0.200__g0.60",graph_id="realbench__NetHept",
          edge_model="heterogeneous_dirichlet",requested_seed_fraction=.2,
          edge_seed=90904865,seed_count=3046,seedset_seed=2657023443,alpha=1.75,
          edge_prob_mean=.335762685521835,edge_prob_std=.372668559835671,
          edge_prob_q50=.153298228979111,edge_prob_q90=1.,edge_prob_q99=1.,edge_prob_max=1.,
          edge_prob_frac_ge_0_1=.576810300866905,edge_prob_frac_ge_0_25=.409612442631311,
          edge_prob_frac_ge_0_5=.282461116777154,true_mean=.671716466390877,
          mc_num_sim=30000,mc_seed=2660659942),
     [("swe_no",4,1,.075100811192389,.039760783861315),
      ("swe_no_cavity",6,1,.068455666677232,.036527071815857),
      ("swe",5,None,.077123242419232,.039926819524147),
      ("swe_cavity",7,None,.062737190777949,.031125936603643),
      ("swe_hib_cavity",5,None,.039406101880417,.016949320557732),
      ("Naive",4,None,.079423145826413,.038197473799454),
      ("dmp_est_r2",5,None,.026007908538208,.00968402759774),
      ("dmp_est",5,None,.039064014134042,.015252547153727),
      ("dmp_inf",None,None,.116958270842702,.040100206852948),
      ("modified_ALE",3,None,.138571759884169,.073941922905462),
      ("ALE_heuristic",4,None,.15873313166935,.089820675160132),
      ("SPM",None,None,.323352495691522,.192037869699267),
      ("SP1M",None,None,.169853013520279,.089804233673408),
      ("sss",None,None,.263759038669002,.128108015211053),
      ("ALE2",4,None,.153507910655117,.084841973223782),
      ("modified_ALE2",4,None,.10357293031027,.057753439737893)]),
    (dict(graph_id="realbench__NetHept", n=15229,m=62752,dataset="NetHept",load_seed=3546534901),
     dict(instance_id="NetHept__constant__s0.010__g0.10__test__r00",
          setting_id="NetHept__constant__s0.010__g0.10",graph_id="realbench__NetHept",
          edge_seed=2126869028,seed_count=152,seedset_seed=3437410480,alpha=.15625,
          edge_prob_mean=.15625,edge_prob_std=0.,edge_prob_max=.15625,
          true_mean=.1259392059,mc_num_sim=30000,mc_seed=3564490300),
     [("swe_no",7,2,.0324788271,.0083820585),
      ("swe_no_cavity",8,2,.0329003591,.0070160587),
      ("swe",9,None,.0331615339,.0083695155),
      ("swe_cavity",11,None,.0330160326,.0075117263),
      ("swe_hib_cavity",10,None,.0327023124,.0052999555),
      ("Naive",8,None,.0278769557,.0095557609),
      ("dmp_est_r2",10,None,.0314533814,.0038159431),
      ("dmp_est",9,None,.0312994191,.0050221655),
      ("dmp_inf",None,None,.0642443679,.0141729954),
      ("modified_ALE",5,None,.0836250319,.0422881928),
      ("ALE_heuristic",6,None,.0896039277,.045157856),
      ("SPM",None,None,.216186242,.1029238796),
      ("SP1M",None,None,.1896024342,.0902308768),
      ("sss",None,None,.0846953915,.0325646762),
      ("ALE2",7,None,.0714408874,.0345661002),
      ("modified_ALE2",7,None,.0528393352,.0257837008)]),
    (dict(graph_id="ErdosRenyi__d4__test__r00",n=5000,m=19950,graph_family="ErdosRenyi",
          target_mean_degree=4.,graph_seed=473634429,
          generator_params_json='{"p":0.0008001600320064013}'),
     dict(instance_id="ErdosRenyi__d4__constant__s0.010__g0.10__test__r00",
          setting_id="ErdosRenyi__d4__constant__s0.010__g0.10",graph_id="ErdosRenyi__d4__test__r00",
          edge_seed=2482133356,seed_count=50,seedset_seed=2227139203,alpha=.25,
          edge_prob_mean=.25,edge_prob_std=0.,edge_prob_max=.25,
          true_mean=.120352436,mc_num_sim=50000,mc_seed=2657344375),
     [("swe_no",9,0,.0199254054,.0141352111),
      ("swe_no_cavity",18,1,.0109234919,.0072716248),
      ("additive_swe",8,None,.0256639516,.0173552257),
      ("additive_swe_cavity",20,None,.0112815046,.010023113),
      ("swe",8,None,.0224050954,.0162692682),
      ("swe_cavity",20,None,.0134282768,.0120098266),
      ("swe_hib_cavity",20,None,.0111195812,.0099596335),
      ("Naive",8,None,.025127002,.0173800362),
      ("dmp_est_r2",20,None,.0053887137,.0047704641),
      ("dmp_est",20,None,.0052689864,.0046539259),
      ("dmp_inf",None,None,.0046660602,.0038257268),
      ("modified_ALE",6,None,.0581845372,.0434346216),
      ("ALE_heuristic",6,None,.0798751477,.0576798702),
      ("SPM",None,None,.0915275264,.0799622592),
      ("SP1M",None,None,.0816622811,.0714351403),
      ("sss",None,None,.2405225225,.2161823933)])
]


class ArchivedReplayTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RUN_ARCHIVED_SMOKE") == "1", "archived MC replay is opt-in")
    def test_archived_instances(self):
        import json
        for graph, inst, methods in FIXTURES:
            with self.subTest(instance=inst["instance_id"]):
                out = Path("smoke_outputs") / inst["instance_id"]
                out.mkdir(parents=True,exist_ok=True)
                path = out / "fixture.zip"
                old = []
                for method,T,L,rmse,mae in methods:
                    params = {k:v for k,v in [("T",T),("layers",L)] if v is not None}
                    old.append(dict(instance_id=inst["instance_id"],setting_id=inst["setting_id"],
                                    method=method,params_json=json.dumps(params),
                                    RMSE=rmse,MAE=mae,status="ok"))
                old = pd.DataFrame(old)
                graphs = pd.DataFrame([graph])
                instances = pd.DataFrame([{**COMMON,**inst}])
                selected = old[["setting_id","method","params_json"]].copy()
                bad = selected.copy()
                bad.loc[0,"params_json"] = '{"T":999}'
                with self.assertRaises(ValueError):
                    validate_manifests(graphs,instances,bad,old)
                with ZipFile(path,"w") as z:
                    for name, frame in [("graphs",graphs),("instances",instances),
                                        ("selected_hyperparameters",selected),("benchmark_results",old)]:
                        z.writestr(name+".csv",frame.to_csv(index=False))
                result = run(path,out/"results")
                print(result[["method","RMSE_all","archived_RMSE","RMSE","MAE","AUC",
                              "auc_positive_fraction","status"]].to_string(index=False))
                self.assertTrue(result.status.eq("ok").all(),result.to_string())
                self.assertEqual(len(result),16)
                self.assertTrue(result.seed_exact.all())
                self.assertTrue(result.n_nonseed.eq(graph["n"] - inst["seed_count"]).all())
                if inst.get("requested_seed_fraction") == .2:
                    self.assertTrue(result.auc_positive_fraction.gt(.05).all())
                    self.assertTrue(result.auc_positive_fraction.lt(1).all())
                    self.assertTrue(result.loc[result.method == "ALE_heuristic", "layer_above_one_count"].gt(0).all())
                    # Strong diffusion does not imply negative second-order layers.
                    # Validate counts and extrema without assuming a violation occurs.
                    for d in result[result.method.isin(["ALE_heuristic", "modified_ALE", "ALE2", "modified_ALE2"])].itertuples():
                        self.assertEqual(d.layer_entries, graph["n"] * d.propagation_updates)
                        self.assertGreaterEqual(d.layer_below_zero_count, 0)
                        self.assertGreaterEqual(d.layer_above_one_count, 0)
                        self.assertLessEqual(d.layer_below_zero_count + d.layer_above_one_count, d.layer_entries)
                        self.assertEqual(d.layer_below_zero_count > 0, d.layer_raw_min < 0)
                        self.assertEqual(d.layer_above_one_count > 0, d.layer_raw_max > 1)
                        self.assertAlmostEqual(d.layer_below_zero_rate, d.layer_below_zero_count / d.layer_entries)
                        self.assertAlmostEqual(d.layer_above_one_rate, d.layer_above_one_count / d.layer_entries)
                    print(result.loc[result.method.isin(["ALE_heuristic", "modified_ALE", "ALE2", "modified_ALE2"]),
                                     ["method", "propagation_updates", "layer_entries", "layer_below_zero_count",
                                      "layer_above_one_count", "final_above_one_count", "final_nonseed_above_one_count"]].to_string(index=False))
                # Same archived MC seed and graph; stringent comparison to detect drift.
                np.testing.assert_allclose(result.mc_mean,result.archived_mc_mean,rtol=0,atol=1e-7)
                np.testing.assert_allclose(result.RMSE_all,result.archived_RMSE,rtol=1e-5,atol=2e-7)
                np.testing.assert_allclose(result.MAE_all,result.archived_MAE,rtol=1e-5,atol=2e-7)
                for row in result.itertuples():
                    self.assertEqual(json.loads(row.params_json),
                                     json.loads(selected.loc[selected.method==row.method,"params_json"].iloc[0]))
                with np.load(next((out/"results"/"checkpoints").glob("*.npz"))) as vectors:
                    mask = np.zeros(graph["n"],dtype=bool)
                    mask[vectors["seed_indices"]] = True
                    ref = vectors["mc_marginals"][~mask]
                    threshold = np.percentile(ref, 95)
                    positives = np.count_nonzero(ref >= threshold)
                    self.assertTrue(np.allclose(result.auc_threshold, threshold))
                    self.assertTrue(result.auc_n_positive.eq(positives).all())
                    self.assertTrue(np.allclose(result.auc_positive_fraction, positives / len(ref)))
                    for row in result.itertuples():
                        expected = evaluate_predictions(vectors[row.method][~mask],ref)
                        for k,v in expected.items():
                            np.testing.assert_allclose(getattr(row,k),v,equal_nan=True)
                # Resume must not recompute completed results.
                again = run(path,out/"results")
                pd.testing.assert_frame_equal(result,again)


if __name__ == "__main__":
    unittest.main()
