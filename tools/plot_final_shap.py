"""Explain the locked LightGBM's predictions on the reserved ZeoSyn recipes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from zeosyn.modeling.grouped_fourfold import MAIN_RUN, digest, load_current
from zeosyn.config import MODELS, ROOT
from zeosyn.experiments.lightgbm_refinement import category_codes
from zeosyn.features import FOLD
from zeosyn.grouped_split import save

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def display_name(feature):
    names = {
        "cryst_temp": "Crystallization temperature",
        "cryst_time": "Crystallization time",
        "identity": "Organic-template identity",
        "scaffold": "Organic-template scaffold",
        "osda_information_missing": "Missing organic-template information",
        "osda_total_per_framework_former": "Total template / (Si + Al + P)",
        "alkali_total_per_framework_former": "Total alkali / (Si + Al + P)",
        "sda1": "First organic template amount",
        "sda2": "Second organic template amount",
        "sda3": "Third organic template amount",
        "H2O": "Water amount",
    }
    if feature in names:
        return names[feature]
    if feature.startswith("morgan_"):
        return f"Organic-template fingerprint bit {int(feature.removeprefix('morgan_'))}"
    if feature.endswith("_per_framework_former"):
        element = feature.removesuffix("_per_framework_former").replace("H2O", "H₂O")
        return f"{element} / (Si + Al + P)"
    return feature.replace("_", " ")


def spread_points(shap_values, rng):
    bins = np.linspace(shap_values.min(), shap_values.max(), 80)
    positions = np.digitize(shap_values, bins)
    offsets = np.zeros(len(shap_values))
    for position in np.unique(positions):
        indices = rng.permutation(np.flatnonzero(positions == position))
        order = np.arange(len(indices))
        offsets[indices] = ((order + 1) // 2) * np.where(order % 2, 1, -1)
    return 0.32 * offsets / max(8, float(np.abs(offsets).max()))


def plot_framework_shap(out, framework, inputs, shap, columns, categories):
    """Display signed SHAP contributions and within-feature numerical value colors."""
    importance = np.abs(shap).mean(axis=0)
    top = np.argsort(-importance, kind="stable")[:8]
    palette = LinearSegmentedColormap.from_list("blue_amber", ("#1556A3", "#ABB4CD", "#CE5C14"))
    norm = Normalize(0, 1, clip=True)
    fig, ax = plt.subplots(figsize=(7.45, 4.25), layout="constrained")
    ax.axvline(0, color="#536674", linewidth=0.9)
    rng = np.random.default_rng(1147)
    results = []
    for rank, index in enumerate(top):
        name = columns[index]
        values = inputs[:, index]
        scores = shap[:, index]
        y = rank + spread_points(scores, rng)
        numeric = name not in categories
        known = np.isfinite(values) if numeric else np.zeros(len(values), dtype=bool)
        ax.scatter(scores[~known], y[~known], s=7, color="#787687", linewidths=0,
                   alpha=0.48, rasterized=True)
        row = dict(feature=name, display_name=display_name(name), mean_absolute_shap=importance[index])
        if known.any():
            observed = values[known]
            low, high = np.percentile(observed, [5, 95])
            if low == high:
                low, high = observed.min(), observed.max()
            span = high - low
            colors = (observed - low) / span if span else np.full(len(observed), 0.5)
            idx = rng.permutation(len(observed))
            ax.scatter(scores[known][idx], y[known][idx], c=colors[idx], cmap=palette, norm=norm,
                       s=7, linewidths=0, alpha=0.62, rasterized=True)
            q25, q75 = np.percentile(observed, [25, 75])
            if q25 < q75:
                row.update(lower_quartile_cutoff=q25, upper_quartile_cutoff=q75,
                           median_shap_lower_quartile=np.median(scores[known & (values <= q25)]),
                           median_shap_upper_quartile=np.median(scores[known & (values >= q75)]))
        results.append(row)

    ax.set_yticks(range(len(top)), [display_name(columns[index]) for index in top])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#E3E9EF", linestyle=":")
    ax.set_xlabel(f"SHAP contribution to the {framework} score")
    ax.set_title(f"Feature contributions for {framework}", loc="left", fontweight="bold")
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=palette), ax=ax, fraction=0.035, pad=0.035,
                           ticks=[0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.set_label("Recorded feature value")
    colorbar.outline.set_visible(False)
    marker = Line2D([], [], marker="o", linestyle="none", color="#787687", markersize=4,
                    label="Categorical or missing value")
    ax.legend(handles=[marker], loc="upper left", bbox_to_anchor=(0, -0.18), frameon=False,
              fontsize=9, borderaxespad=0)
    slug = framework.replace("*", "star_").lower()
    save(fig, out, f"final_lightgbm_shap_{slug}_beeswarm")
    summary = pd.DataFrame(results)
    summary.to_csv(out / f"{slug}_shap_summary.csv", index=False)
    print(f"{framework} feature contributions")
    print(summary.round(4).to_string(index=False))


def explain(out, threads, framework):
    lock = json.loads((MAIN_RUN / "model_lock.json").read_text(encoding="utf-8"))
    model = lock["primary"]
    if lock["components"] != {model: 1.0}:
        raise ValueError("The report figure requires a single selected model.")
    model_path = MODELS / MAIN_RUN.name / f"{model}.joblib"
    state = joblib.load(model_path)
    booster = state["estimator"].booster_

    with TemporaryDirectory() as work:
        data, inputs, _ = load_current(Path(work))
    test = np.flatnonzero(data[FOLD].eq(0).to_numpy())
    categories = SimpleNamespace(data=data)
    fields = state["category_fields"]
    category_codes(categories, tuple(fields), test, test)
    codes = [
        pd.Index(state["category_values"][field]).get_indexer(
            categories.template_categories[field].iloc[test]
        )
        for field in fields
    ]
    predicted_inputs = np.column_stack([
        inputs[state["columns"]].iloc[test].to_numpy(dtype=float), *codes,
    ])
    columns = [*state["columns"], *fields]
    labels = state["labels"]
    if framework not in labels:
        raise ValueError(f"Choose one of {', '.join(labels)}.")
    class_index = np.flatnonzero(labels == framework).item()

    with np.load(MAIN_RUN / "holdout_probabilities.npz") as archived:
        np.testing.assert_array_equal(data.iloc[test].row_id.to_numpy(dtype=str), archived["row_id"])
        np.testing.assert_array_equal(labels, archived["labels"])
        predicted = booster.predict(predicted_inputs, num_threads=threads)
        predicted /= predicted.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(predicted, archived[model], atol=1e-12, rtol=0)

    raw_scores = booster.predict(predicted_inputs, raw_score=True, num_threads=threads)
    contributions = booster.predict(predicted_inputs, pred_contrib=True, num_threads=threads)
    contributions = contributions.reshape(len(test), len(labels), len(columns) + 1)
    recomposed = contributions.sum(axis=2)
    np.testing.assert_allclose(recomposed, raw_scores, atol=1e-9, rtol=0)
    mean_absolute = np.abs(contributions[:, :, :-1]).mean(axis=(0, 1))
    table = pd.DataFrame({
        "feature": columns,
        "display_name": [display_name(feature) for feature in columns],
        "mean_absolute_shap": mean_absolute,
    }).sort_values("mean_absolute_shap", ascending=False)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "shap_feature_importance.csv", index=False)

    top = table.head(8).iloc[::-1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.8, 3.15), layout="constrained")
    bars = ax.barh(top.display_name, top.mean_absolute_shap, color="#146172", height=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set(xlabel="Mean absolute SHAP value (raw class-score units)",
           xlim=(0, top.mean_absolute_shap.max() * 1.22))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(color="#E0E7EA")
    save(fig, out, "final_lightgbm_shap")
    plot_framework_shap(out, framework, predicted_inputs, contributions[:, class_index, :-1],
                        columns, fields)

    audit = {
        "model": model,
        "model_sha256": digest(model_path),
        "test_recipes": len(test),
        "framework_outputs": len(labels),
        "features": len(columns),
        "archived_probabilities_reproduced": True,
        "maximum_raw_score_reconstruction_error": float(np.max(np.abs(recomposed - raw_scores))),
    }
    (out / "shap_verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(table.head(8).to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/interpretation/final-lightgbm-shap")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--framework", default="LTA")
    args = parser.parse_args()
    explain(args.out, args.threads, args.framework)
