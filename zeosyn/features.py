"""Rebuild the pinned data and construct only recipe-time predictors."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from zeosyn.preprocess import rebuild

from zeosyn.config import ROOT
SOURCE_HASH = '95f9b8f5d1464fc3d577d93f9551e40cc984b5b475a49ddc8177f598c3c1987c'
ASSIGNMENT_HASH = 'd09ab5dc4126a8278191e5318a2746d53b582681cee00109877d3bbd94f250dd'
SOURCE_URL = ('https://raw.githubusercontent.com/eltonpan/zeosyn_dataset/'
              'd7dae53b872dba5c174e21b5b5bd6a34a5ff8610/dataset/ZEOSYN.xlsx')
FOLD = 'grouped_fold_0_reserved'
GROUP = 'full_26_group'


def get_source(source):
    if source is None:
        source = ROOT / 'data/raw/ZEOSYN.xlsx'
        if not source.exists():
            req = urllib.request.Request(SOURCE_URL, headers={'User-Agent': 'CHE1147-ZeoSyn'})
            with urllib.request.urlopen(req, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
                raise ValueError('Downloaded dataset differs from the pinned source')
            source.write_bytes(data)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError('Source workbook checksum differs')
    return source


def morgan_features(data):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    cache = {}
    matrix = np.full((len(data), 512), np.nan, dtype=np.float32)
    for i, (status, key) in enumerate(zip(data.osda_status, data.osda_identity_key)):
        if status == 'recorded OSDA-free':
            matrix[i] = 0
        elif status == 'descriptors calculated':
            for smiles in key.split('|'):
                if smiles not in cache:
                    cache[smiles] = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles))
            matrix[i] = np.maximum.reduce([cache[s] for s in key.split('|')])
    return pd.DataFrame(matrix, index=data.index, columns=[f'morgan_{i:03d}' for i in range(512)])


def load_dataset(source, audit_dir, use_prepared=True):
    source = get_source(source)
    if use_prepared:
        from zeosyn.dataset import read_prepared
        prepared = read_prepared(source, audit_dir)
        if prepared is None:
            subprocess.run([sys.executable, '-m', 'zeosyn', 'prepare', '--source', str(source)], cwd=ROOT, check=True)
            prepared = read_prepared(source, audit_dir)
        if prepared is None:
            raise ValueError('Prepared data do not match the current inputs and code')
        return prepared
    data, gel, chemistry = rebuild(get_source(source), audit_dir)
    assignment = pd.read_csv(ROOT / 'data/processed/assignments.csv')
    canonical = json.dumps(assignment.values.tolist(), separators=(',', ':')).encode()
    if hashlib.sha256(canonical).hexdigest() != ASSIGNMENT_HASH:
        raise ValueError('Frozen split manifest checksum differs')
    assignment['row_id'] = assignment.source_row_index.map(lambda i: f'zeosyn_{i:05d}')
    data = data.merge(assignment, on=['row_id', 'framework'], validate='one_to_one')
    if len(data) != 6408 or (data[FOLD] == 0).sum() != 1609:
        raise ValueError('Frozen split row counts differ')
    for key in [GROUP, 'doi_key', 'observed_input_key']:
        if not data.groupby(key)[FOLD].nunique().eq(1).all():
            raise ValueError(f'{key} crosses split boundaries')
    for fold in range(4):
        if data.loc[data[FOLD].eq(fold), 'framework'].nunique() != 10:
            raise ValueError(f'Fold {fold} is missing a framework')

    composition = list(dict.fromkeys(gel + ['OH']))
    conditions = composition + ['cryst_temp', 'cryst_time']
    base = conditions + chemistry + ['osda_information_missing']
    denom = data[['Si', 'Al', 'P']].fillna(0).sum(axis=1).replace(0, np.nan)
    ratios = {}
    for col in ['Si', 'Al', 'P', 'Ge', 'Na', 'K', 'Li', 'F', 'OH', 'H2O', 'sda1', 'sda2', 'sda3']:
        ratios[f'{col}_per_framework_former'] = data[col] / denom
    ratios['osda_total_per_framework_former'] = data[['sda1', 'sda2', 'sda3']].sum(axis=1, min_count=1) / denom
    ratios['alkali_total_per_framework_former'] = data[['Na', 'K', 'Li']].sum(axis=1, min_count=1) / denom
    extra_conditions = ['aging_temp', 'aging_time', 'pH']
    for status in sorted(data.osda_status.unique()):
        ratios[f'OSDA_status_{status}'] = data.osda_status.eq(status).astype(float)
    engineered = pd.DataFrame(ratios, index=data.index)
    fingerprints = morgan_features(data)
    inputs = pd.concat([data[base + extra_conditions], engineered, fingerprints], axis=1)
    inputs = inputs.astype(float).replace([np.inf, -np.inf], np.nan)
    feature_sets = {
        'composition': composition,
        'conditions': conditions,
        'base': base,
        'recipe_ratios': base + list(engineered),
        'extra_conditions': base + extra_conditions,
        'morgan': base + list(fingerprints),
        'ratios_morgan': base + list(engineered) + list(fingerprints),
        'all_engineered': base + extra_conditions + list(engineered) + list(fingerprints),
    }
    audit = data.groupby([FOLD, 'framework']).agg(rows=('row_id', 'size'), papers=('doi_key', 'nunique'),
                                                groups=(GROUP, 'nunique')).reset_index()
    audit.to_csv(audit_dir / 'split_support.csv', index=False)
    return data, inputs, feature_sets
