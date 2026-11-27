"""Prepare recipe, feature and audit tables from the pinned workbook."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from zeosyn.config import DATA
from zeosyn.features import get_source, load_dataset


def cache_context(source):
    return dict(source=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                assignments=hashlib.sha256((DATA / 'processed/assignments.csv').read_bytes()).hexdigest(),
                code={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                      for name in ('preprocess.py', 'features.py', 'dataset.py')},
                libraries={name: version(name) for name in ('numpy', 'pandas', 'rdkit')})


def read_prepared(source, audit_dir):
    """Read this pipeline's own cache after checking its inputs and file hashes."""
    cache = DATA / 'interim'
    manifest = cache / 'manifest.json'
    if not manifest.is_file():
        return None
    metadata = json.loads(manifest.read_text(encoding='utf-8'))
    if metadata['context'] != cache_context(source):
        return None
    for name, digest in metadata['sha256'].items():
        path = cache / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return None
    # The pickle is produced locally by prepare(), with its hash checked above.
    recipes = pd.read_pickle(cache / 'recipes.pkl')
    with np.load(cache / 'features.npz') as arrays:
        inputs = pd.DataFrame(arrays['values'], index=recipes.index, columns=arrays['columns'])
    bundles = json.loads((cache / 'feature_sets.json').read_text(encoding='utf-8'))
    audit_dir.mkdir(parents=True, exist_ok=True)
    for table in (DATA / 'processed/audit').glob('*.csv'):
        if table.resolve().parent != audit_dir.resolve():
            shutil.copy2(table, audit_dir / table.name)
    return recipes, inputs, bundles


def prepare(source=None):
    processed = DATA / 'processed'
    audit = processed / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    source = get_source(source)
    recipes, inputs, bundles = load_dataset(source, audit, use_prepared=False)
    recipes.to_csv(processed / 'recipes.csv', index=False)
    inputs.rename_axis('recipe_index').to_csv(processed / 'features.csv')
    (processed / 'feature_sets.json').write_text(json.dumps(bundles, indent=2) + '\n', encoding='utf-8')
    cache = DATA / 'interim'
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        staging = Path(temporary)
        recipes.to_pickle(staging / 'recipes.pkl')
        np.savez_compressed(staging / 'features.npz', values=inputs.to_numpy(),
                            columns=inputs.columns.to_numpy(dtype=str))
        (staging / 'feature_sets.json').write_text(json.dumps(bundles, indent=2) + '\n', encoding='utf-8')
        digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in staging.iterdir()}
        for path in list(staging.iterdir()):
            path.replace(cache / path.name)
        (staging / 'manifest.json').write_text(json.dumps(dict(context=cache_context(source), sha256=digests), indent=2)
                                             + '\n', encoding='utf-8')
        (staging / 'manifest.json').replace(cache / 'manifest.json')
    print(f'Prepared {len(recipes):,} recipes and {inputs.shape[1]} numerical input columns in {processed}')
