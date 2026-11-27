"""LightGBM with publication-group weights and optional template categories."""
from dataclasses import dataclass
import warnings

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from threadpoolctl import threadpool_limits

from zeosyn.features import GROUP
from zeosyn.modeling.compare import Spec


@dataclass(frozen=True)
class Refinement:
    spec: Spec
    group_weight_power: float = 0.0
    objective: str = "multiclass"
    grouped_class_counts: bool = False
    category_fields: tuple = ()
    bag_seeds: tuple = ()
    category_dropout: float = 0.0
    mask_scaffold: bool = False


def category_codes(exp, fields, train, valid):
    if not hasattr(exp,'template_categories'):
        scaffolds={}
        records=[]
        for status,key in zip(exp.data.osda_status,exp.data.osda_identity_key):
            if status!='descriptors calculated':
                records.append((status,status))
                continue
            molecules=key.split('|')
            for smiles in molecules:
                if smiles not in scaffolds:
                    mol=Chem.MolFromSmiles(smiles)
                    scaffolds[smiles]=Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)) or 'acyclic'
            records.append((key,'|'.join(sorted(scaffolds[s] for s in molecules))))
        exp.template_categories=pd.DataFrame(records,columns=['identity','scaffold'])
    codes_train,codes_valid=[],[]
    for field in fields:
        source=exp.template_categories[field]
        keys=pd.Index(source.iloc[train].unique())
        codes_train.append(keys.get_indexer(source.iloc[train]))
        codes_valid.append(keys.get_indexer(source.iloc[valid]))
    return np.column_stack(codes_train),np.column_stack(codes_valid)


def fit(exp,candidate,train,valid,return_models=False):
    """Fit a component; optionally return fitted estimators for inspection and replay."""
    spec=candidate.spec
    y=exp.y[train]
    source=exp.inputs[exp.features[spec.features]]
    source=source.loc[:,source.iloc[train].nunique(dropna=True).gt(1)]
    # Own contiguous buffers passed to the native LightGBM implementation.
    x_train=np.array(source.iloc[train],dtype=np.float64,order='C',copy=True)
    x_valid=np.array(source.iloc[valid],dtype=np.float64,order='C',copy=True)
    categorical=[]
    if candidate.category_fields:
        tr_codes,va_codes=category_codes(exp,candidate.category_fields,train,valid)
        if candidate.category_dropout:
            groups=exp.data.iloc[train][GROUP].to_numpy()
            _,group_offsets=np.unique(groups,return_inverse=True)
            rng=np.random.default_rng(spec.seed + 2249)
            hide=rng.random(group_offsets.max()+1)[group_offsets]<candidate.category_dropout
            for column,field in enumerate(candidate.category_fields):
                if field=='identity' or candidate.mask_scaffold:
                    tr_codes[hide,column]=-1
        categorical=list(range(x_train.shape[1],x_train.shape[1]+len(candidate.category_fields)))
        x_train=np.column_stack([x_train,tr_codes])
        x_valid=np.column_stack([x_valid,va_codes])
    groups=exp.data.iloc[train][GROUP]
    group_sizes=groups.map(groups.value_counts()).to_numpy(dtype=float)
    weights=group_sizes**(-candidate.group_weight_power)
    class_sizes=np.bincount(y,weights=weights if candidate.grouped_class_counts else None)
    weights*=class_sizes[y]**(-spec.class_weight_power)
    weights/=weights.mean()
    predictions=[]
    fitted_models=[]
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=exp.threads):
        warnings.simplefilter('always')
        for seed in candidate.bag_seeds or (spec.seed,):
            model=LGBMClassifier(**spec.params,objective=candidate.objective,num_class=len(exp.labels),random_state=seed,
                                n_jobs=exp.threads,verbosity=-1,deterministic=True,force_col_wise=True)
            model.fit(x_train,y,sample_weight=weights,categorical_feature=categorical)
            prob=model.booster_.predict(x_valid,num_threads=exp.threads)
            assert np.array_equal(model.classes_,exp.ids) and np.isfinite(prob).all()
            predictions.append(prob/prob.sum(axis=1,keepdims=True))
            if return_models:
                fitted_models.append(model)
    result=(np.mean(predictions,axis=0),[str(item.message) for item in caught])
    return (*result,fitted_models) if return_models else result
