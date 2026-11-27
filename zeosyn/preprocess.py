"""Clean the ZeoSyn workbook and calculate recipe descriptors."""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


def clean_text(value):
    return '' if pd.isna(value) else str(value).strip()


def rebuild(source_file, audit_dir):
    def check(name, condition):
        if not condition:
            raise ValueError(f'Preprocessing check failed: {name}')

    def table(name, frame):
        frame.to_csv(audit_dir / f'{name}.csv', index=False)
        return frame

    raw_source = pd.read_excel(source_file, engine='openpyxl')
    raw = raw_source.copy()
    raw.insert(0, 'row_id', [f'zeosyn_{i:05d}' for i in range(len(raw))])
    gel = [c for c in list(raw.columns)[2:list(raw.columns).index('doi')] if not c.startswith('Unnamed')]
    source_fields = gel + ['OH', 'cryst_temp', 'cryst_time', 'aging_temp', 'aging_time', 'pH',
        'seed', 'rotation', 'Seed_type', 'react_vol', 'precursors', 'brands',
        'osda1', 'osda2', 'osda3', 'osda1 smiles', 'osda2 smiles', 'osda3 smiles']
    raw['source_recipe_key'] = pd.util.hash_pandas_object(raw[source_fields].astype(str), index=False).map(lambda v: f'{v:016x}')
    numeric = gel + ['OH', 'cryst_temp', 'cryst_time', 'aging_temp', 'aging_time', 'pH']
    for col in numeric:
        raw[col] = pd.to_numeric(raw[col], errors='coerce')
    invalid_conditions = []
    for col in ['cryst_temp', 'cryst_time', 'aging_time']:
        bad = raw[col].le(0)
        invalid_conditions.extend({'row_id': row_id, 'field': col, 'original_value': value}
                                  for row_id, value in raw.loc[bad, ['row_id', col]].itertuples(index=False, name=None))
        raw.loc[bad, col] = np.nan
    table('condition_values_marked_missing_all_source_rows', pd.DataFrame(invalid_conditions))
    raw['doi_key'] = raw.doi.map(clean_text).str.lower().str.replace(r'^https?://(dx\.)?doi\.org/', '', regex=True)
    codes = raw.Code1.map(clean_text)
    extra = pd.concat([raw[c].map(clean_text).ne('') for c in ['Code2', 'Code3', 'product2', 'product3']], axis=1).any(axis=1)
    conditions = [
        ('Worksheet rows (including blank rows)', pd.Series(True, index=raw.index)),
        ('DOI available', raw.doi_key.ne('')),
        ('Normalized mixture available', raw.normed.map(clean_text).str.lower().eq('yes') & raw[gel].notna().any(axis=1)),
        ('One clear recorded framework label', codes.str.match(r'^[*\-]?[A-Z]{3}$') & ~extra),
    ]
    mask = pd.Series(True, index=raw.index)
    flow = []
    for label, condition in conditions:
        before = int(mask.sum())
        mask &= condition
        flow.append({'stage': label, 'retained': int(mask.sum()), 'excluded_at_stage': before - int(mask.sum())})
    d = raw.loc[mask].copy()
    d['framework'] = codes.loc[mask]
    negative_count = int(d[gel + ['OH']].lt(0).sum().sum())
    d[gel + ['OH']] = d[gel + ['OH']].mask(d[gel + ['OH']].lt(0))
    duplicate_count = int(d.duplicated(['doi_key', 'source_recipe_key', 'framework']).sum())
    d = d.drop_duplicates(['doi_key', 'source_recipe_key', 'framework']).copy()
    flow.append({'stage': 'Collapse duplicate DOI/recipe/label', 'retained': len(d), 'excluded_at_stage': duplicate_count})
    all_classes = d.groupby('framework').agg(recipes=('row_id', 'size'), papers=('doi_key', 'nunique')).sort_values('recipes', ascending=False)
    frameworks = all_classes.query('recipes >= 100 and papers >= 10').head(10).index.tolist()
    before = len(d)
    d = d.loc[d.framework.isin(frameworks)].reset_index(drop=True)
    flow.append({'stage': 'Ten supported framework labels', 'retained': len(d), 'excluded_at_stage': before - len(d)})
    flow = table('selection_flow', pd.DataFrame(flow))
    check('selected_rows_6408', len(d) == 6408)
    check('selected_DOIs_1746', d.doi_key.nunique() == 1746)
    check('framework_counts', d.framework.value_counts().reindex(frameworks).tolist() == [1861,1094,821,557,397,361,358,353,344,262])
    check('unique_observation_ids', d.row_id.is_unique)
    check('single_label_before_dedup_12290', flow.iloc[3].retained == 12290)

    descriptor_functions = {
        'molecular_weight': Descriptors.MolWt, 'logP': Descriptors.MolLogP,
        'tpsa': Descriptors.TPSA, 'rotatable_bonds': Lipinski.NumRotatableBonds,
        'h_donors': Lipinski.NumHDonors, 'h_acceptors': Lipinski.NumHAcceptors,
        'aromatic_rings': rdMolDescriptors.CalcNumAromaticRings,
        'formal_charge': Chem.GetFormalCharge, 'heavy_atoms': Lipinski.HeavyAtomCount,
        'fraction_csp3': rdMolDescriptors.CalcFractionCSP3,
    }
    smiles_cache, invalid_smiles = {}, []
    RDLogger.DisableLog('rdApp.error')
    try:
        for col in ['osda1 smiles', 'osda2 smiles', 'osda3 smiles']:
            for s in d[col].dropna().astype(str).unique():
                if s in smiles_cache:
                    continue
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    smiles_cache[s] = None
                    invalid_smiles.append(s)
                else:
                    smiles_cache[s] = (Chem.MolToSmiles(mol), [float(f(mol)) for f in descriptor_functions.values()])
    finally:
        RDLogger.EnableLog('rdApp.error')
    values, statuses, identities, occurrences = [], [], [], []
    for _, row in d.iterrows():
        items, unknown, present = [], False, False
        for i in [1, 2, 3]:
            s, name, amount = clean_text(row[f'osda{i} smiles']), clean_text(row[f'osda{i}']), row[f'sda{i}']
            indicated = bool(name or s or (pd.notna(amount) and amount > 0))
            present |= indicated
            if s and smiles_cache.get(s) is not None:
                canonical, desc = smiles_cache[s]
                items.append((canonical, desc, float(amount) if pd.notna(amount) and amount > 0 else np.nan))
                occurrences.append({'row_id': row.row_id, 'doi_key': row.doi_key, 'framework': row.framework,
                                    'smiles': canonical, 'reported_name': name, 'slot': i})
            elif indicated:
                unknown = True
        if not present:
            free = all(pd.notna(row[f'sda{i}']) and row[f'sda{i}'] == 0 for i in [1, 2, 3])
            status = 'recorded OSDA-free' if free else 'OSDA information missing'
            val = [0.] * 10 if free else [np.nan] * 10
        elif unknown:
            status, val = 'OSDA identity incomplete', [np.nan] * 10
        elif len(items) > 1 and any(np.isnan(item[2]) for item in items):
            status, val = 'Multiple OSDAs: weights missing', [np.nan] * 10
        else:
            weights = np.ones(1) if len(items) == 1 else np.array([item[2] for item in items])
            val = np.average(np.array([item[1] for item in items]), axis=0, weights=weights)
            status = 'descriptors calculated'
        values.append(val)
        statuses.append(status)
        identities.append('|'.join(sorted(item[0] for item in items)) +
                          (';unknown=' + '|'.join(clean_text(row[f'osda{i}']) for i in [1,2,3]) if unknown else ''))
    chemcols = ['osda_' + key for key in descriptor_functions]
    d[chemcols] = np.array(values)
    d['osda_status'], d['osda_identity_key'] = statuses, identities
    d['osda_information_missing'] = ~d.osda_status.isin(['recorded OSDA-free', 'descriptors calculated'])
    occ = pd.DataFrame(occurrences).drop_duplicates(['row_id', 'smiles'])
    table('invalid_SMILES_for_review', pd.DataFrame({'smiles': invalid_smiles}))
    status_counts = table('osda_status_counts', d.osda_status.value_counts().rename_axis('status').reset_index(name='recipes'))
    check('OSDA_status_counts', status_counts.set_index('status').recipes.to_dict() == {
        'descriptors calculated': 5677, 'recorded OSDA-free': 625,
        'OSDA identity incomplete': 80, 'Multiple OSDAs: weights missing': 26})
    check('temperature_available_6162', d.cryst_temp.notna().sum() == 6162)
    check('time_available_5851', d.cryst_time.notna().sum() == 5851)

    fingerprint_fields = list(dict.fromkeys(gel + ['OH', 'cryst_temp', 'cryst_time', 'osda_identity_key']))
    d['observed_input_key'] = pd.util.hash_pandas_object(d[fingerprint_fields].round(8), index=False).map(lambda x: f'{x:016x}')
    return d, gel, chemcols
