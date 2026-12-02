#!/usr/bin/env python3
"""Postprocess completed IC revision results; no diffusion simulations or inference.
Run from the revision repository root. --clustering reconstructs graph topology only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {'ALE_heuristic':'ALE','modified_ALE':'IPL','ALE2':'ALE2','modified_ALE2':'IPL2',
           'Naive':'NM','swe':'SWE','swe_no':'SWE-NO','dmp_est':'DMP','dmp_est_r2':'DMP2'}
CLIP = ['ALE_heuristic','modified_ALE','ALE2','modified_ALE2']
G = 'target_secondary_activation'
S = 'requested_seed_fraction'


def save(df, out, name):
    df.to_csv(out / (name + '.csv'), index=False)


def load(root, source, expected, out):
    base = root / 'results' / ('real_world_revision' if source == 'real' else 'synthetic_revision')
    raw = pd.read_csv(base / 'benchmark_results.csv', float_precision='round_trip')
    meta = pd.read_csv(base / 'instances.csv', float_precision='round_trip')
    graphs = pd.read_csv(base / 'graphs.csv')
    if len(raw) != 16*expected or len(meta) != expected or raw.duplicated(['instance_id','method']).any() or meta.instance_id.duplicated().any():
        raise ValueError(f'{source}: unexpected evaluation grid')
    if set(raw.instance_id) != set(meta.instance_id) or not raw.groupby('instance_id').size().eq(16).all():
        raise ValueError(f'{source}: instance/method grid mismatch')
    sel = pd.read_csv(base / 'selected_hyperparameters.csv')
    if sel.duplicated(['setting_id','method']).any():
        raise ValueError('Duplicate selected configuration')
    check = raw.merge(sel[['setting_id','method','params_json']], on=['setting_id','method'], how='left', validate='many_to_one', suffixes=('', '_selected'))
    if check.params_json_selected.isna().any() or any(json.loads(a)!=json.loads(b) for a,b in zip(check.params_json,check.params_json_selected)):
        raise ValueError(f'{source}: frozen configuration mismatch')
    status = raw.status.eq('ok')
    bad = raw[raw.status.ne(raw.archived_status) | ~raw.mc_mean_matches.eq(True) | (raw.archived_status.eq('ok') & (~raw.archived_rmse_matches.eq(True) | ~raw.archived_mae_matches.eq(True)))]
    save(bad,out,source+'_replay_discrepancies')
    save(raw[~status],out,source+'_failed_evaluations')
    print(source, 'rows',len(raw),'errors',int((~status).sum()),'replay discrepancies',len(bad),flush=True)
    if len(bad):
        raise ValueError(f'{source}: inspect replay discrepancies before proceeding')
    if not np.isfinite(raw.loc[status,['RMSE','MAE','runtime_sec']]).all().all():
        raise ValueError('Nonfinite error or timing in successful row')
    if not {'n_nonseed','RMSE_all','MAE_all'}.issubset(raw):
        raise ValueError('Not revised non-seed output')
    if not meta.auc_defined.eq((meta.auc_n_positive>0)&(meta.auc_n_positive<meta.n_nonseed)).all():
        raise ValueError('Inconsistent AUC label metadata')
    domain = 'dataset' if source=='real' else 'graph_family'
    meta['domain'] = meta[domain]
    meta['source_type'] = source
    cols = ['instance_id','source_type','domain','graph_id',S,G,'edge_model','realized_seed_fraction','true_secondary_activation']
    if source=='synthetic': cols.append('target_mean_degree')
    ok = raw[status].merge(meta[cols],on='instance_id',validate='many_to_one')
    return ok,meta,graphs


def frontier(df):
    rows=[]
    for iid, p in df.groupby('instance_id',sort=False):
        a=p[['runtime_sec','RMSE']].to_numpy()
        # dominates[i,j] means i dominates j; exact ties remain nondominated.
        dominates=(a[:,None,:]<=a[None,:,:]).all(axis=2)&(a[:,None,:]<a[None,:,:]).any(axis=2)
        rows.append(p[['source_type','instance_id','method','runtime_sec','RMSE']].assign(on_frontier=~dominates.any(axis=0)))
    return pd.concat(rows,ignore_index=True)


def pair(df):
    meta=['source_type','instance_id','domain','graph_id',S,G,'edge_model','realized_seed_fraction','true_secondary_activation','target_mean_degree']
    meta=[c for c in meta if c in df]
    vals=['RMSE','MAE','runtime_sec','RMSE_all','MAE_all','seed_exact']
    a=df[df.method.eq('dmp_est')][meta+vals]
    b=df[df.method.eq('dmp_est_r2')][['instance_id']+vals]
    p=a.merge(b,on='instance_id',suffixes=('_r1','_r2'),validate='one_to_one')
    if len(p)!=df.instance_id.nunique(): raise ValueError('Incomplete DMP pairs')
    p['rmse_reduction']=p.RMSE_r1-p.RMSE_r2
    p['relative_rmse_reduction']=p.rmse_reduction/p.RMSE_r1.where(p.RMSE_r1>0)
    p['relative_rmse_reduction_all']=(p.RMSE_all_r1-p.RMSE_all_r2)/p.RMSE_all_r1.where(p.RMSE_all_r1>0)
    exact=p.seed_exact_r1.eq(True)&p.seed_exact_r2.eq(True)
    if not np.allclose(p.loc[exact,'relative_rmse_reduction'],p.loc[exact,'relative_rmse_reduction_all'],atol=1e-10,rtol=1e-7,equal_nan=True):
        raise ValueError('DMP relative RMSE seed-exclusion invariant failed')
    return p


def auc_summary(meta, keys):
    return meta.groupby(keys,dropna=False).agg(n_instances=('instance_id','size'),n_defined=('auc_defined','sum'),positive_fraction_min=('auc_positive_fraction','min'),positive_fraction_median=('auc_positive_fraction','median'),positive_fraction_mean=('auc_positive_fraction','mean'),positive_fraction_max=('auc_positive_fraction','max'),threshold_median=('auc_threshold','median')).reset_index().assign(n_undefined=lambda d:d.n_instances-d.n_defined)


def clipping_summary(df, keys):
    rows=[]
    for group,p in df.groupby(keys,dropna=False):
        r=dict(zip(keys,group if isinstance(group,tuple) else (group,)))
        r['n_instances']=len(p)
        for kind in ['layer','final','final_nonseed']:
            den=kind+'_entries'
            if den not in p: continue
            valid=p[den].notna(); usable=valid&p[den].gt(0)
            r[kind+'_n_recorded']=int(valid.sum());r[kind+'_n_positive_denominator']=int(usable.sum())
            r[kind+'_entries']=p.loc[valid,den].sum() if valid.any() else np.nan
            for side in ['below_zero','above_one']:
                num=f'{kind}_{side}_count'
                if num not in p: continue
                q=p.loc[usable,num]/p.loc[usable,den]
                r[f'{kind}_{side}_count']=p.loc[valid,num].sum() if valid.any() else np.nan
                r[f'{kind}_{side}_pooled_rate']=p.loc[usable,num].sum()/p.loc[usable,den].sum() if usable.any() else np.nan
                r[f'{kind}_{side}_median_rate']=q.median()
                r[f'{kind}_{side}_instances_with_violation']=int(p.loc[valid,num].gt(0).sum()) if valid.any() else np.nan
                r[f'{kind}_{side}_rmse_spearman']=q.corr(p.loc[usable,'RMSE'],method='spearman') if q.nunique()>1 and p.loc[usable,'RMSE'].nunique()>1 else np.nan
        r['layer_raw_min']=p.layer_raw_min.min(); r['layer_raw_max']=p.layer_raw_max.max()
        rows.append(r)
    return pd.DataFrame(rows)


def clustering(root, out, pairs, graph_tables):
    # Import the original reconstruction routine from the repository, not a new generator.
    sys.path.insert(0,str(root))
    from revision_rerun import reconstruct_graph
    import networkx as nx
    import matplotlib.pyplot as plt
    rows=[]
    for source,table in graph_tables.items():
        wanted=set(pairs.loc[pairs.source_type.eq(source),'graph_id'])
        for _, row in table[table.graph_id.isin(wanted)].iterrows():
            graph=reconstruct_graph(row)
            u=nx.Graph();u.add_nodes_from(range(graph.n));u.add_edges_from(zip(graph.src.tolist(),graph.dst.tolist()));u.remove_edges_from(nx.selfloop_edges(u))
            rows.append(dict(source_type=source,graph_id=row.graph_id,clustering=nx.average_clustering(u)))
            print('Clustering:',row.graph_id,rows[-1]['clustering'],flush=True)
    c=pd.DataFrame(rows);save(c,out,'graph_clustering')
    p=pairs.merge(c,on=['source_type','graph_id'],validate='many_to_one')
    synth=p[p.source_type.eq('synthetic')].groupby(['graph_id','domain','target_mean_degree',G,'clustering'],as_index=False).agg(median_rmse_reduction=('rmse_reduction','median'),n_pairs=('instance_id','size'))
    real=p[p.source_type.eq('real')].groupby(['graph_id','domain','clustering'],as_index=False).agg(median_rmse_reduction=('rmse_reduction','median'),n_pairs=('instance_id','size'))
    save(synth,out,'synthetic_clustering_rmse');save(real,out,'real_clustering_rmse')
    corr=[]
    fig,ax=plt.subplots(figsize=(6.8,4.4))
    for g,q in synth.groupby(G):
        rho=q.clustering.corr(q.median_rmse_reduction,method='spearman');corr.append(dict(source_type='synthetic',target_g=g,n_graphs=len(q),spearman=rho));ax.scatter(q.clustering,q.median_rmse_reduction,label=f'g*={g:.2f} (rho={rho:.2f})',s=20,alpha=.7)
    ax.axhline(0,color='grey',lw=.8);ax.set(xlabel='Mean local clustering (undirected projection)',ylabel='Median paired non-seed RMSE reduction');ax.legend();fig.tight_layout();fig.savefig(out/'synthetic_clustering_rmse.pdf');plt.close(fig)
    rho=real.clustering.corr(real.median_rmse_reduction,method='spearman');corr.append(dict(source_type='real',target_g=np.nan,n_graphs=len(real),spearman=rho))
    fig,ax=plt.subplots(figsize=(6.8,4.4));ax.scatter(real.clustering,real.median_rmse_reduction)
    for r in real.itertuples(): ax.annotate(r.domain,(r.clustering,r.median_rmse_reduction),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.axhline(0,color='grey',lw=.8);ax.set(xlabel='Mean local clustering (undirected projection)',ylabel='Median paired non-seed RMSE reduction',title=f'Real networks (Spearman rho={rho:.2f})');fig.tight_layout();fig.savefig(out/'real_clustering_rmse.pdf');plt.close(fig);save(pd.DataFrame(corr),out,'clustering_correlations')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--out',type=Path,default=Path('analysis_revision_extra'));ap.add_argument('--clustering',action='store_true');a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    all_df=[];all_meta=[];pairs=[];graphs={}
    for source,expected in [('real',1140),('synthetic',2700)]:
        df,m,graphs[source]=load(root,source,expected,out);all_df.append(df);all_meta.append(m);pairs.append(pair(df))
    df=pd.concat(all_df,ignore_index=True);meta=pd.concat(all_meta,ignore_index=True);p=pd.concat(pairs,ignore_index=True);save(p,out,'paired_instance_results')
    f=frontier(df);save(f,out,'pareto_instance_membership');summary=f.groupby(['method','source_type']).on_frontier.agg(['sum','size']).reset_index();summary['frequency']=summary['sum']/summary['size'];save(summary,out,'pareto_frequency_all_methods');summary['count']=summary['sum'].astype(str)+'/'+summary['size'].astype(str);print(summary.pivot(index='method',columns='source_type',values='count').to_string())
    save(auc_summary(meta,['source_type',S,G]),out,'auc_by_regime');save(auc_summary(meta,['source_type','domain',S,G]),out,'auc_by_domain_regime');save(auc_summary(meta,['source_type']),out,'auc_overall')
    clip=df[df.method.isin(CLIP)].copy();save(clipping_summary(clip,['source_type','method']),out,'clipping_overall');save(clipping_summary(clip,['source_type','method',G]),out,'clipping_by_diffusion');save(clipping_summary(clip,['source_type','method',S,G]),out,'clipping_by_regime');save(clipping_summary(clip,['source_type','method','domain',G]),out,'clipping_by_domain_diffusion')
    conv=df[df.method.isin(['dmp_inf','sss'])];save(conv.groupby(['source_type','method']).agg(n=('instance_id','size'),median_iterations=('iterations_used','median'),max_iterations=('iterations_used','max'),n_converged=('converged','sum'),median_final_residual=('final_residual','median')).reset_index(),out,'convergence_summary')
    r=p[p.source_type.eq('real')&p.domain.ne('WikiVote')];tab=(100*r.groupby([S,G]).relative_rmse_reduction.median()).unstack();tab.to_csv(out/'seed_diffusion_interaction_pct.csv');print(tab.to_string())
    if a.clustering: clustering(root,out,p,graphs)
    print('Supplementary analysis:',out)

if __name__=='__main__': main()