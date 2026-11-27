"""Uncertainty intervals that resample complete recipe and publication groups."""
import numpy as np

from zeosyn.features import GROUP


def group_bootstrap(exp, predictions, primary, reference='rf_baseline', replicates=2000):
    groups = exp.data.iloc[exp.test][GROUP].to_numpy()
    uniques, index = np.unique(groups, return_inverse=True)
    size = len(exp.labels)
    counts = {}
    for name in dict.fromkeys([primary, reference]):
        counts[name] = np.zeros((len(uniques), size, size), dtype=int)
        np.add.at(counts[name], (index, exp.y[exp.test], predictions[name]), 1)

    def macro(matrix):
        denom = matrix.sum(axis=0) + matrix.sum(axis=1)
        return np.divide(2 * matrix.diagonal(), denom, out=np.zeros(size), where=denom != 0).mean()

    rng = np.random.default_rng(1147)
    values = np.empty((replicates, 2))
    for i in range(replicates):
        sampled = rng.integers(0, len(uniques), len(uniques))
        primary_score = macro(counts[primary][sampled].sum(axis=0))
        reference_score = macro(counts[reference][sampled].sum(axis=0))
        values[i] = [primary_score, primary_score - reference_score]
    return dict(replicates=replicates, resampled_groups=len(uniques), primary=primary, reference=reference,
                primary_macro_f1_ci=np.quantile(values[:, 0], [.025, .975]).tolist(),
                paired_macro_f1_delta_ci=np.quantile(values[:, 1], [.025, .975]).tolist())
