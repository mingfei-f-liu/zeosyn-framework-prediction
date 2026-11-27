"""Revised 80/20 grouped benchmark with four development folds and staged tuning.

The deterministic splitting rules never depend on prediction scores. Previous uses of
this dataset mean the revised test is not an independent external validation.
"""
from zeosyn.experiments.lightgbm_refinement import Refinement
from zeosyn.modeling.grouped_main import GroupedExperiment, replay

from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import hashlib
import json
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from zeosyn.config import EXPERIMENTS, MODELS, ROOT
from zeosyn.features import FOLD, GROUP, load_dataset
from zeosyn.grouped_split import audit, figures, save
from zeosyn.modeling.compare import Spec, save_json, scores
from zeosyn.modeling.evaluate import group_bootstrap

MAIN_RUN=EXPERIMENTS/'grouped-fourfold-2026-11-18'
SPLIT_PATH=ROOT/'data/processed/grouped_fourfold_assignments.csv'
TEST_HISTORY=('Revised partition of a repeatedly studied dataset. Rows in this test previously occurred in '
              'training, validation or test analyses; it is not a newly independent external test. '
              'This iteration freezes assignments and selects models on development CV before test scoring.')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partition(data):
    """Deterministic class-aware group assignment; first fold, no score-based split search."""
    data=data.copy()
    labels=data.framework.to_numpy()
    groups=data[GROUP].to_numpy()
    outer=StratifiedGroupKFold(n_splits=5,shuffle=False)
    dev,test=next(outer.split(np.zeros(len(data)),labels,groups))
    fold=np.zeros(len(data),dtype=int)
    inner=StratifiedGroupKFold(n_splits=4,shuffle=False)
    for number,(_,valid) in enumerate(inner.split(np.zeros(len(dev)),labels[dev],groups[dev]),1):
        fold[dev[valid]]=number
    data[FOLD]=fold
    table=data[['row_id','framework',GROUP,'doi_key','observed_input_key',FOLD]].copy()
    table['partition']=np.where(fold==0,'reserved_test','development')
    return data,table


def load_current(out,freeze=False):
    data,inputs,bundles=load_dataset(None,Path(out)/'audit')
    data,table=partition(data)
    if SPLIT_PATH.exists():
        pd.testing.assert_frame_equal(pd.read_csv(SPLIT_PATH),table,check_dtype=False)
    elif freeze:
        table.to_csv(SPLIT_PATH,index=False)
    else:
        raise FileNotFoundError('Freeze the revised assignments with grouped-main first')
    return data,inputs,bundles


class FourfoldExperiment(GroupedExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.folds=[(self.dev[self.data.iloc[self.dev][FOLD].ne(i)],np.flatnonzero(self.data[FOLD].eq(i)))
                    for i in range(1,5)]

    def fit(self,spec,train,valid,cache=True):
        if spec.family!='extra':
            return super().fit(spec,train,valid,cache)
        x_train,x_valid,columns,imputer,scaler=self.prepare(spec,train,valid,cache)
        weights=np.bincount(self.y[train])[self.y[train]].astype(float)**(-spec.class_weight_power)
        weights/=weights.mean()
        model=ExtraTreesClassifier(**spec.params,random_state=spec.seed,n_jobs=self.threads)
        with threadpool_limits(limits=self.threads):
            model.fit(x_train,self.y[train],sample_weight=weights)
            p=model.predict_proba(x_valid)
        return p,dict(columns=columns,imputer=imputer,scaler=scaler,estimator=model,
                      labels=self.labels,spec=asdict(spec)),[]


def rank(exp):
    return pd.read_csv(exp.out/'trial_history.csv').sort_values(
        ['macro_f1_mean','accuracy_mean','name'],ascending=[False,False,True])


def search(exp):
    reference = json.loads((MAIN_RUN / "protocol.json").read_text(encoding="utf-8"))
    initial = [Spec(**item) for item in reference["candidates"][:7]]
    lgbm = {
        spec.name: Refinement(
            spec=spec,
            **{key: value for key, value in reference["lightgbm_settings"][spec.name].items() if key != "spec"},
        )
        for spec in initial if spec.family == "lgbm"
    }
    exp.candidates.update(lgbm)
    for spec in initial:
        exp.run(spec,'1_fixed_references')
    rf=next(x for x in initial if x.name=='rf_refine_03')
    xgb=next(x for x in initial if x.name=='xgb_ratios_morgan')
    cat=lgbm['lgbm_categorical_effective_classes']
    numeric=lgbm['lgbm_group_1']
    for features in ['composition','conditions']:
        exp.run(replace(rf,name=f'rf_ablation_{features}',features=features),'2_feature_checks')
    for i,params in enumerate([
        dict(min_samples_leaf=1,max_features=.35,class_weight='balanced'),
        dict(min_samples_leaf=2,max_features=.35,max_depth=18),
        dict(min_samples_leaf=3,max_features=.50,max_depth=24)],1):
        exp.run(replace(rf,name=f'rf_new_{i:02d}',params=dict(rf.params,n_estimators=450,**params),
                        rationale=f'New-fold RF depth, leaf and sampling search: {params}'),'3_tree_search')
    for i,(params,power) in enumerate([
        (dict(max_depth=4,min_child_weight=2,n_estimators=600,learning_rate=.04),.5),
        (dict(max_depth=6,min_child_weight=3,n_estimators=500,learning_rate=.045),.5),
        (dict(max_depth=8,min_child_weight=3,n_estimators=450,learning_rate=.045),.5),
        (dict(max_depth=8,min_child_weight=5,n_estimators=500,learning_rate=.04),0.)],1):
        exp.run(replace(xgb,name=f'xgb_new_{i:02d}',params=dict(xgb.params,**params),class_weight_power=power,
                        rationale=f'New-fold XGBoost capacity and class weights: {params}, power={power}'),'3_tree_search')
    for i,(features,leaf,power) in enumerate([(.35,1,0.),(.65,2,.5)],1):
        exp.run(Spec(f'extra_new_{i:02d}','extra','ratios_morgan',
                     dict(n_estimators=500,min_samples_leaf=leaf,max_features=features),
                     'Compare more randomized tree thresholds',power),'3_tree_search')
    variants=[
        (cat,dict(num_leaves=15,n_estimators=550),{},'smaller categorical trees'),
        (cat,dict(num_leaves=63,min_child_samples=12),{},'larger categorical trees'),
        (cat,dict(min_child_samples=25,reg_lambda=10.),{},'stronger leaf and L2 regularization'),
        (cat,dict(cat_smooth=30.,cat_l2=25.,min_data_per_group=15),{},'stronger categorical regularization'),
        (cat,{},dict(group_weight_power=.5),'weaker publication group downweighting'),
        (cat,{},dict(group_weight_power=0.),'no publication group downweighting'),
        (cat,{},dict(class_weight_power=0.),'no class reweighting'),
        (cat,{},dict(class_weight_power=1.),'stronger class reweighting'),
        (cat,{},dict(category_fields=('scaffold',)),'scaffold category only'),
        (cat,{},dict(category_dropout=.15),'mask identity in 15 percent of training groups'),
        (numeric,dict(num_leaves=15,n_estimators=550),dict(group_weight_power=.5),'smaller numeric trees and softer group weights'),
        (numeric,dict(num_leaves=63,min_child_samples=12),dict(group_weight_power=.5),'larger numeric trees and softer group weights'),
    ]
    for i,(anchor,params,adjust,why) in enumerate(variants,1):
        power=adjust.pop('class_weight_power',anchor.spec.class_weight_power)
        spec=replace(anchor.spec,name=f'lgbm_new_{i:02d}',params=dict(anchor.spec.params,**params),
                     class_weight_power=power,rationale=why)
        candidate=replace(anchor,spec=spec,**adjust)
        exp.candidates[spec.name]=candidate
        exp.run(spec,'3_tree_search')
    # A bounded second stage chosen using only the four development scores.
    winner=rank(exp).query("family == 'lgbm'").iloc[0]['name']
    anchor=exp.candidates[winner]
    for i,(params,power) in enumerate([
        (dict(n_estimators=650,learning_rate=.035),anchor.spec.class_weight_power),
        (dict(n_estimators=250,learning_rate=.07),anchor.spec.class_weight_power),
        (dict(colsample_bytree=.6,subsample=.8,reg_alpha=.2),anchor.spec.class_weight_power),
        (dict(min_child_samples=16,reg_lambda=8.),.25),
    ],1):
        spec=replace(anchor.spec,name=f'lgbm_refine_new_{i:02d}',params=dict(anchor.spec.params,**params),
                     class_weight_power=power,rationale=f'Refine validation winner {winner}: {params}, class power={power}')
        exp.candidates[spec.name]=replace(anchor,spec=spec)
        exp.run(spec,'4_validation_refinement')
    return initial


def choose(exp):
    summary=rank(exp);summary.to_csv(exp.out/'main_cv_summary.csv',index=False)
    single=str(summary.iloc[0]['name'])
    # Blend only family winners and require a nontrivial, consistent gain.
    names=summary[summary.family.isin(['rf','xgb','lgbm','extra'])].drop_duplicates('family').name.tolist()
    rows=[];choices={}
    for a,b in combinations(names,2):
        for weight in (.25,.5,.75):
            name=f'blend__{a}__{b}__{weight:g}'
            p=weight*exp.oof[a]+(1-weight)*exp.oof[b]
            metrics=[scores(exp.y[v],p[v].argmax(1),exp.ids) for _,v in exp.folds]
            incumbent=[scores(exp.y[v],exp.oof[single][v].argmax(1),exp.ids)['macro_f1'] for _,v in exp.folds]
            row=dict(name=name,components=json.dumps({a:weight,b:1-weight}),
                     macro_f1_mean=float(np.mean([m['macro_f1'] for m in metrics])),
                     accuracy_mean=float(np.mean([m['accuracy'] for m in metrics])),
                     folds_won=sum(m['macro_f1']>old for m,old in zip(metrics,incumbent)))
            row['gain_vs_best_single']=row['macro_f1_mean']-float(summary.iloc[0].macro_f1_mean)
            rows.append(row);choices[name]={a:weight,b:1-weight}
    blends=pd.DataFrame(rows).sort_values(['macro_f1_mean','accuracy_mean','name'],ascending=[False,False,True])
    blends.to_csv(exp.out/'blend_trials.csv',index=False)
    best=blends.iloc[0]
    adopt=best.gain_vs_best_single>=.005 and best.folds_won>=3
    primary=str(best['name']) if adopt else single
    components=choices[primary] if adopt else {primary:1.}
    # All comparison finalists are fixed by validation before any new test scoring.
    finalists=list(dict.fromkeys(['majority','rf_baseline',*names,*components]))
    specs={r['spec']['name']:r['spec'] for r in exp.records}
    lock=dict(primary=primary,best_single=single,components=components,finalists=[specs[n] for n in finalists],
              selected_validation_macro_f1=float(best.macro_f1_mean if adopt else summary.iloc[0].macro_f1_mean),
              blend_adopted=bool(adopt),selection='Highest four-fold mean macro-F1; ties by accuracy then name. '
              'A blend must improve by at least 0.005 and win at least three of four folds.',
              locked_utc=datetime.now(timezone.utc).isoformat(),reserved_scores_used_for_selection=False,
              split_sha256=digest(SPLIT_PATH),test_history=TEST_HISTORY)
    save_json(exp.out/'model_lock.json',lock)
    return lock


def final_evaluation(exp,lock):
    model_dir=MODELS/exp.out.name if exp.out.parent.resolve()==EXPERIMENTS.resolve() else MODELS/exp.out.parent.name/exp.out.name
    model_dir.mkdir(parents=True,exist_ok=False)
    frame=exp.data.iloc[exp.test][['row_id','framework',GROUP]].reset_index(drop=True)
    probs={};metrics=[];classes=[]
    lock_hash=digest(exp.out/'model_lock.json')
    for raw in lock['finalists']:
        spec=Spec(**raw)
        start=time.perf_counter()
        p,state,notes=exp.fit(spec,exp.dev,exp.test,cache=False)
        joblib.dump(state,model_dir/f'{spec.name}.joblib',compress=3)
        np.testing.assert_allclose(replay(joblib.load(model_dir/f'{spec.name}.joblib'),exp.data,exp.inputs,exp.test,exp.threads),p,atol=1e-12,rtol=0)
        probs[spec.name]=p
        print(f'Final fit and state replay: {spec.name} ({time.perf_counter()-start:.1f}s)',flush=True)
    if lock['blend_adopted']:
        probs[lock['primary']]=sum(w*probs[n] for n,w in lock['components'].items())
    for name,p in probs.items():
        frame[name]=exp.labels[p.argmax(1)]
        metrics.append(dict(model=name,rows=len(frame),selected_before_test=name==lock['primary'],
                            **scores(frame.framework,frame[name],exp.labels)))
        cm=confusion_matrix(frame.framework,frame[name],labels=exp.labels)
        pd.DataFrame(cm,index=exp.labels,columns=exp.labels).to_csv(exp.out/f'confusion_{name}.csv')
        a,b,c,n=precision_recall_fscore_support(frame.framework,frame[name],labels=exp.labels,zero_division=0)
        classes.extend(dict(model=name,framework=l,precision=float(i),recall=float(j),f1=float(k),support=int(s))
                       for l,i,j,k,s in zip(exp.labels,a,b,c,n))
    assert digest(exp.out/'model_lock.json')==lock_hash
    frame.to_csv(exp.out/'holdout_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(exp.out/'holdout_metrics.csv',index=False)
    pd.DataFrame(classes).to_csv(exp.out/'holdout_per_class.csv',index=False)
    np.savez_compressed(exp.out/'holdout_probabilities.npz',row_id=frame.row_id.to_numpy(dtype=str),labels=exp.labels,**probs)
    save_json(exp.out/'holdout_group_bootstrap.json',group_bootstrap(exp,{n:p.argmax(1) for n,p in probs.items()},lock['primary']))
    save_json(exp.out/'verification.json',dict(passed=True,primary=lock['primary'],grouped_folds=4,
        validation_fits=4*len(exp.records),candidate_configurations=len(exp.records),final_fits=len(lock['finalists']),
        all_saved_models_replayed=True,split_isolation_verified=True,model_lock_sha256=lock_hash,
        split_sha256=digest(SPLIT_PATH),test_rows=len(exp.test),development_rows=len(exp.dev)))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


def run(out,threads=8,locked_run=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    data,inputs,bundles=load_current(out,freeze=True)
    ratios,support,summary=audit(data,out,TEST_HISTORY)
    figures(ratios,support,summary,out/'figures')
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),evaluation='Revised grouped four-fold 60/20/20 development',
        outer_split=dict(method='StratifiedGroupKFold',n_splits=5,shuffle=False,test_fold=0),
        inner_split=dict(method='StratifiedGroupKFold',n_splits=4,shuffle=False),split_sha256=digest(SPLIT_PATH),
        split_design_note='A shuffled pilot was stopped before test scoring because the test proportion was 17.62%. '
        'Deterministic class-balanced allocation gives 20.006% test and near equal validation folds. '
        'Only assignment sizes and class counts informed this correction; no seed search or test predictions were used.',
        selection='Development mean macro-F1 only; bounded refinement; no test-driven iteration',
        blend_rule='At least 0.005 mean macro-F1 gain and wins in at least three of four validation folds',
        test_history=TEST_HISTORY,threads=threads,source_run=str(locked_run) if locked_run else None,
        search_source_sha256=digest(__file__),
        search_budget='7 references, 2 feature checks, 21 tree variants, 4 adaptive LightGBM refinements, 18 fixed-weight two-family blends')
    save_json(out/'protocol.json',protocol)
    exp=FourfoldExperiment(data,inputs,bundles,out,threads,candidates={})
    if locked_run is None:
        search(exp)
        protocol['candidates']=[r['spec'] for r in exp.records]
        protocol['lightgbm_settings']={n:asdict(c) for n,c in exp.candidates.items()}
        save_json(out/'protocol.json',protocol)
        lock=choose(exp)
    else:
        source=json.loads((Path(locked_run)/'protocol.json').read_text())
        exp.candidates={n:Refinement(spec=Spec(**raw['spec']),**{k:v for k,v in raw.items() if k!='spec'})
                        for n,raw in source['lightgbm_settings'].items()}
        lock=json.loads((Path(locked_run)/'model_lock.json').read_text())
        for raw in lock['finalists']:
            exp.run(Spec(**raw),'fixed_report_reproduction')
        rank(exp).to_csv(out/'main_cv_summary.csv',index=False)
        save_json(out/'model_lock.json',lock)
        protocol.update(candidates=[r['spec'] for r in exp.records],lightgbm_settings=source['lightgbm_settings'])
        save_json(out/'protocol.json',protocol)
    np.savez_compressed(out/'development_oof_probabilities.npz',row_id=data.iloc[exp.dev].row_id.to_numpy(dtype=str),
                        labels=exp.labels,**{n:p[exp.dev] for n,p in exp.oof.items()})
    print(f"LOCKED by four-fold validation before revised test scoring: {lock['primary']}",flush=True)
    final_evaluation(exp,lock)
    render_results(out)
    write_history(out)


def render_results(out,dest=None):
    out=Path(out);dest=Path(dest) if dest else out/'figures';dest.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(out/'holdout_metrics.csv').set_index('model')
    lock=json.loads((out/'model_lock.json').read_text());primary=lock['primary']
    fig,ax=plt.subplots(figsize=(9,3.9))
    names=list(metrics.index)
    def label(n):
        if n==primary:return 'Selected model'
        if n=='majority':return 'Majority baseline'
        if n=='rf_baseline':return 'Initial Random Forest'
        return {'rf':'Tuned Random Forest','xgb':'Tuned XGBoost','lgbm':'Tuned LightGBM','extra':'Extra Trees'}.get(n.split('_')[0],n)
    bars=ax.barh(np.arange(len(names)),metrics.macro_f1,color=['#00858C' if n==primary else '#A7B9C5' for n in names])
    ax.bar_label(bars,fmt='%.4f',padding=4)
    ax.set(yticks=np.arange(len(names)),yticklabels=[label(n) for n in names],xlim=(0,1),
           xlabel=f"Macro-F1 on {int(metrics.iloc[0]['rows']):,} reserved recipes")
    ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    ax.set_title('Same grouped test partition for every model',fontsize=13)
    fig.tight_layout();save(fig,dest,'main_model_comparison')
    cm=pd.read_csv(out/f'confusion_{primary}.csv',index_col=0);shares=cm.div(cm.sum(1),axis=0)
    fig,ax=plt.subplots(figsize=(6.5,4.1));im=ax.imshow(shares,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    for i,j in np.ndindex(cm.shape):
        if cm.iloc[i,j]:
            v=shares.iloc[i,j];ax.text(j,i,'<1' if v<.01 else f'{100*v:.0f}',ha='center',va='center',fontsize=8,color='white' if v>.5 else '#193F55')
    ax.set_xticks(range(len(cm)),cm.columns);ax.set_yticks(range(len(cm)),cm.index)
    ax.set(xlabel='Predicted framework',ylabel='Reported framework',title='Selected model on the revised grouped test')
    fig.colorbar(im,ax=ax,label='Fraction within reported framework',pad=.02)
    fig.tight_layout();save(fig,dest,'main_confusion')
    trials=pd.read_csv(out/'main_cv_summary.csv')
    if 'stage' in trials and len(trials)>10:
        stages=['1_fixed_references','2_feature_checks','3_tree_search','4_validation_refinement']
        best=-np.inf;rows=[]
        for stage in stages:
            part=trials[trials.stage.eq(stage)]
            if len(part):
                value=float(part.macro_f1_mean.max());best=max(best,value)
                rows.append((stage.split('_',1)[1].replace('_',' ').title(),value,best,len(part)))
        pd.DataFrame(rows,columns=['stage','stage_best_macro_f1','running_best_macro_f1','configurations']).to_csv(out/'iteration_progress.csv',index=False)
        fig,ax=plt.subplots(figsize=(8.3,3.5))
        ax.plot(range(len(rows)),[r[2] for r in rows],marker='o',color='#00858C',lw=2)
        for i,r in enumerate(rows):ax.annotate(f'{r[2]:.4f}',(i,r[2]),xytext=(0,9),textcoords='offset points',ha='center')
        ax.set_xticks(range(len(rows)),[r[0] for r in rows]);ax.set(ylabel='Best four-fold mean macro-F1',ylim=(min(r[2] for r in rows)-.015,max(r[2] for r in rows)+.02))
        ax.spines[['top','right']].set_visible(False);ax.set_title('Tuning progress uses development scores only')
        fig.tight_layout();save(fig,dest,'main_tuning_progress')


def write_history(out):
    summary=json.loads((out/'split_summary.json').read_text());lock=json.loads((out/'model_lock.json').read_text())
    cv=pd.read_csv(out/'main_cv_summary.csv').set_index('name');test=pd.read_csv(out/'holdout_metrics.csv')
    lines=['# Revised grouped four-fold evaluation','','Mingfei Liu and Sushrit Garapati, CHE1147 Team 15','',
           f"Development: {summary['development_recipes']:,}; test: {summary['reserved_test_recipes']:,}. Four grouped validation rotations.",
           '',TEST_HISTORY,'',f"Validation-selected model: `{lock['primary']}`. Test scores do not alter the choice.",'',
           '| Model | Validation macro-F1 | Test accuracy | Test macro-F1 |','| --- | ---: | ---: | ---: |']
    for r in test.to_dict('records'):
        value=cv.loc[r['model'],'macro_f1_mean'] if r['model'] in cv.index else lock['selected_validation_macro_f1']
        lines.append(f"| {r['model']} | {value:.4f} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} |")
    (out/'HISTORY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def verify(out,replay_models=False):
    out=Path(out);data,inputs,bundles=load_current(out)
    protocol=json.loads((out/'protocol.json').read_text());lock=json.loads((out/'model_lock.json').read_text())
    result=json.loads((out/'verification.json').read_text())
    assert digest(SPLIT_PATH)==protocol['split_sha256']==lock['split_sha256']==result['split_sha256']
    assert digest(out/'model_lock.json')==result['model_lock_sha256']
    for key in [GROUP,'doi_key','observed_input_key']:
        assert data.groupby(key)[FOLD].nunique().eq(1).all()
    exp=FourfoldExperiment(data,inputs,bundles,out,8,candidates={})
    rows=pd.read_csv(out/'trial_history.csv')
    with np.load(out/'development_oof_probabilities.npz') as a:
        np.testing.assert_array_equal(a['row_id'],data.iloc[exp.dev].row_id.to_numpy(dtype=str))
        for row in rows.to_dict('records'):
            p=a[row['name']];np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
            fold_scores=[]
            for number in range(1,5):
                keep=data.iloc[exp.dev][FOLD].eq(number).to_numpy()
                fold_scores.append(scores(exp.y[exp.dev][keep],p[keep].argmax(1),exp.ids))
            for metric in ['macro_f1','accuracy','balanced_accuracy']:
                np.testing.assert_allclose(row[f'{metric}_mean'],np.mean([r[metric] for r in fold_scores]),atol=1e-12,rtol=0)
        if protocol.get('source_run') is None:
            ranked=rows.sort_values(['macro_f1_mean','accuracy_mean','name'],ascending=[False,False,True])
            assert ranked.iloc[0]['name']==lock['best_single']
    model_dir=MODELS/out.name if out.parent.resolve()==EXPERIMENTS.resolve() else MODELS/out.parent.name/out.name
    metrics=pd.read_csv(out/'holdout_metrics.csv');frame=pd.read_csv(out/'holdout_predictions.csv')
    with np.load(out/'holdout_probabilities.npz') as a:
        np.testing.assert_array_equal(a['row_id'],data.iloc[exp.test].row_id.to_numpy(dtype=str))
        if lock['blend_adopted']:
            np.testing.assert_allclose(a[lock['primary']],sum(w*a[n] for n,w in lock['components'].items()),atol=1e-12)
        for row in metrics.to_dict('records'):
            name=row['model'];p=a[name]
            np.testing.assert_array_equal(exp.labels[p.argmax(1)],frame[name])
            for k,v in scores(frame.framework,frame[name],exp.labels).items():np.testing.assert_allclose(row[k],v,atol=1e-12,rtol=0)
            if replay_models and (name!=lock['primary'] or not lock['blend_adopted']):
                np.testing.assert_allclose(replay(joblib.load(model_dir/f'{name}.joblib'),data,inputs,exp.test,8),p,atol=1e-12,rtol=0)
    assert metrics.loc[metrics.selected_before_test,'model'].tolist()==[lock['primary']]
    print(json.dumps(dict(passed=True,primary=lock['primary'],fold_scores=4*len(rows),test_models=len(metrics),saved_models_replayed=replay_models),indent=2))
