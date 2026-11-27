"""Fit and score models within grouped validation folds."""
from dataclasses import asdict, dataclass
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from zeosyn.features import FOLD

SEED = 1147


@dataclass(frozen=True)
class Spec:
    name: str
    family: str
    features: str
    params: dict
    rationale: str
    class_weight_power: float = 0.
    seed: int = SEED


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def scores(y, pred, labels):
    recall = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)[1]
    return dict(macro_f1=float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
                balanced_accuracy=float(recall.mean()), accuracy=float(accuracy_score(y, pred)))


class Experiment:
    def __init__(self, data, inputs, features, out, threads):
        self.data, self.inputs, self.features, self.out, self.threads = data, inputs, features, out, threads
        self.labels = np.array(sorted(data.framework.unique()))
        self.y = pd.Categorical(data.framework, categories=self.labels).codes.astype(int)
        self.ids = np.arange(len(self.labels))
        self.dev = np.flatnonzero(data[FOLD].gt(0))
        self.test = np.flatnonzero(data[FOLD].eq(0))
        self.folds = [(self.dev[data.iloc[self.dev][FOLD].ne(i)], np.flatnonzero(data[FOLD].eq(i))) for i in sorted(set(data[FOLD]) - {0})]
        self.records = []
        self.oof = {}
        self.cache = {}

    def prepare(self, spec, train, valid, cache=True):
        scale = spec.family == 'logistic'
        key = (spec.features, scale, train.tobytes(), valid.tobytes())
        if cache and key in self.cache:
            return self.cache[key]
        cols = [c for c in self.features[spec.features] if self.inputs.iloc[train][c].nunique(dropna=True) > 1]
        columns = self.inputs[cols]
        imputer = SimpleImputer(strategy='median', add_indicator=True)
        x_train = imputer.fit_transform(columns.iloc[train])
        x_valid = imputer.transform(columns.iloc[valid])
        scaler = None
        if scale:
            scaler = StandardScaler().fit(x_train)
            x_train, x_valid = scaler.transform(x_train), scaler.transform(x_valid)
        state = (x_train, x_valid, cols, imputer, scaler)
        if cache:
            self.cache[key] = state
        return state

    def fit(self, spec, train, valid, cache=True):
        x_train, x_valid, cols, imputer, scaler = self.prepare(spec, train, valid, cache)
        y = self.y[train]
        if np.unique(y).size != len(self.labels):
            raise ValueError('Training data omitted a class')
        if spec.family == 'rf':
            model = RandomForestClassifier(**spec.params, n_jobs=self.threads, random_state=spec.seed)
        elif spec.family == 'xgb':
            model = XGBClassifier(**spec.params, objective='multi:softprob', num_class=len(self.labels),
                                  tree_method='hist', n_jobs=self.threads, random_state=spec.seed, device='cpu')
        elif spec.family == 'logistic':
            model = LogisticRegression(**spec.params, random_state=spec.seed)
        else:
            model = DummyClassifier(strategy='most_frequent')
        weights = None
        if spec.class_weight_power:
            weights = np.bincount(y)[y].astype(float) ** -spec.class_weight_power
            weights /= weights.mean()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with threadpool_limits(limits=1 if spec.family == 'logistic' else self.threads):
                model.fit(x_train, y, sample_weight=weights)
                probabilities = model.predict_proba(x_valid)
        if not np.array_equal(model.classes_, self.ids) or not np.isfinite(probabilities).all():
            raise ValueError('Probability output is invalid')
        state = dict(columns=cols, imputer=imputer, scaler=scaler, estimator=model,
                     labels=self.labels, spec=asdict(spec))
        return probabilities, state, [str(w.message) for w in caught]

    def persist(self):
        save_json(self.out / 'trial_history.json', self.records)
        table = []
        fold_rows = []
        for record in self.records:
            trial = record['spec']
            row = {k: trial[k] for k in ('name', 'family', 'features', 'rationale', 'class_weight_power', 'seed')}
            row.update(stage=record['stage'], status=record['status'], parameters=json.dumps(trial['params'], sort_keys=True))
            row.update(record.get('summary', {}))
            table.append(row)
            fold_rows.extend(dict(name=trial['name'], **f) for f in record.get('folds', []))
        pd.DataFrame(table).to_csv(self.out / 'trial_history.csv', index=False)
        pd.DataFrame(fold_rows).to_csv(self.out / 'fold_metrics.csv', index=False)

    def run(self, spec, stage):
        result = dict(stage=stage, spec=asdict(spec), status='running', folds=[])
        self.records.append(result)
        self.persist()
        probs = np.full((len(self.data), len(self.labels)), np.nan)
        started = time.perf_counter()
        try:
            for number, (train, valid) in enumerate(self.folds, start=1):
                fold_start = time.perf_counter()
                probs[valid], state, messages = self.fit(spec, train, valid)
                result['folds'].append(dict(fold=number, train_rows=len(train), validation_rows=len(valid),
                                            numeric_features=len(state['columns']), warnings=messages,
                                            seconds=time.perf_counter() - fold_start,
                                            **scores(self.y[valid], probs[valid].argmax(1), self.ids)))
            summary = {f'{metric}_mean': float(np.mean([x[metric] for x in result['folds']]))
                       for metric in ('macro_f1', 'balanced_accuracy', 'accuracy')}
            summary['macro_f1_sd'] = float(np.std([x['macro_f1'] for x in result['folds']], ddof=1))
            summary['elapsed_seconds'] = time.perf_counter() - started
            result.update(status='complete', summary=summary)
            self.oof[spec.name] = probs
            print(f'{stage:20s} {spec.name:28s} macro-F1 {summary["macro_f1_mean"]:.5f}', flush=True)
        except Exception as error:
            result.update(status='failed', error=repr(error))
            raise
        finally:
            self.persist()

    def best(self, family):
        choices = [r for r in self.records if r['status'] == 'complete' and r['spec']['family'] == family]
        winner = max(choices, key=lambda r: r['summary']['macro_f1_mean'])
        return Spec(**winner['spec'])
