"""Fit models and reconstruct saved LightGBM inputs for verification."""
from zeosyn.experiments.lightgbm_refinement import fit as fit_lgbm

from dataclasses import asdict
import numpy as np
import pandas as pd

from zeosyn.modeling.compare import Experiment


class GroupedExperiment(Experiment):
    def __init__(self,*args,candidates,**kwargs):
        super().__init__(*args,**kwargs)
        self.candidates=candidates

    def fit(self,spec,train,valid,cache=True):
        if spec.family!='lgbm':
            return super().fit(spec,train,valid,cache)
        candidate=self.candidates[spec.name]
        prob,notes,models=fit_lgbm(self,candidate,train,valid,return_models=True)
        assert len(models)==1
        source=self.inputs[self.features[spec.features]]
        columns=source.columns[source.iloc[train].nunique(dropna=True).gt(1)].tolist()
        mappings={field:self.template_categories[field].iloc[train].drop_duplicates().tolist()
                  for field in candidate.category_fields}
        state=dict(columns=columns,category_fields=list(candidate.category_fields),category_values=mappings,
                   estimator=models[0],labels=self.labels,spec=asdict(spec),candidate=asdict(candidate),
                   imputer=None,scaler=None)
        return prob,state,notes


def replay(state,data,inputs,indices,threads):
    values=inputs.loc[:,state['columns']].iloc[indices].to_numpy(dtype=float)
    if state['spec']['family']=='lgbm':
        if state['category_fields']:
            from zeosyn.experiments.lightgbm_refinement import category_codes
            # Compute chemical categories only; mapping is the stored final-training vocabulary.
            holder=type('Categories',(),{'data':data})()
            category_codes(holder,tuple(state['category_fields']),indices,indices)
            codes=[pd.Index(state['category_values'][field]).get_indexer(holder.template_categories[field].iloc[indices])
                   for field in state['category_fields']]
            values=np.column_stack([values,*codes])
        p=state['estimator'].booster_.predict(values,num_threads=threads)
        return p/p.sum(1,keepdims=True)
    values=state['imputer'].transform(inputs.loc[:,state['columns']].iloc[indices])
    if state['scaler'] is not None:
        values=state['scaler'].transform(values)
    return state['estimator'].predict_proba(values)
