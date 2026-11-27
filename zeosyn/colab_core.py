"""Generate the core paper evidence after the grouped models have been fitted."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

# Preserve the tested native-library initialization order on Windows.
from zeosyn.modeling.grouped_fourfold import MAIN_RUN, load_current
from zeosyn.grouped_split import save

import matplotlib.pyplot as plt
import pandas as pd


def summarize(run):
    figures = run / "figures"
    recipes, _, _ = load_current(run)
    counts = recipes.groupby("framework").agg(
        recipes=("row_id", "size"), papers=("doi_key", "nunique")
    ).sort_values("recipes", ascending=False)
    counts.to_csv(run / "framework_counts.csv")
    process_fields = ["cryst_temp", "cryst_time", "aging_temp", "aging_time", "pH"]
    missing = recipes[process_fields].isna().agg(["sum", "mean"]).T
    missing.columns = ["missing_recipes", "missing_fraction"]
    missing.to_csv(run / "missingness.csv")
    recipes.osda_status.value_counts().rename_axis("status").to_csv(run / "osda_status.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.2), layout="constrained")
    bars = ax.bar(counts.index, counts.recipes, color="#146172")
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
    ax.set(ylabel="Number of recipes", xlabel="Reported framework", ylim=(0, counts.recipes.max() * 1.14))
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "framework_counts")

    grouped = recipes.groupby("framework")[process_fields].agg(lambda s: 100*s.notna().mean()).reindex(counts.index)
    fig, ax = plt.subplots(figsize=(7.3, 4.0), layout="constrained")
    chart = ax.imshow(grouped, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(process_fields)), ["Cryst. temp.", "Cryst. time", "Aging temp.", "Aging time", "pH"])
    ax.set_yticks(range(len(counts)), counts.index)
    ax.set_ylabel("Reported framework")
    for i, row in enumerate(grouped.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="white" if value > 60 else "#14283A")
    fig.colorbar(chart, ax=ax, label="Recipes with a recorded value (%)")
    save(fig, figures, "process_coverage_by_framework")

    lock = json.loads((run / "model_lock.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(run / "main_cv_summary.csv")
    tested = pd.read_csv(run / "holdout_metrics.csv")
    comparison = tested.merge(cv[["name", "macro_f1_mean", "macro_f1_sd"]], how="left", left_on="model", right_on="name")
    primary = comparison.model.eq(lock["primary"])
    if comparison.loc[primary, "macro_f1_mean"].isna().any():
        comparison.loc[primary, "macro_f1_mean"] = lock["selected_validation_macro_f1"]
    comparison.drop(columns="name").to_csv(run / "report_model_comparison.csv", index=False)
    locked_trials = pd.read_csv(MAIN_RUN / "main_cv_summary.csv")
    full_search = json.loads((run / "protocol.json").read_text())["source_run"] is None
    search = cv if full_search else locked_trials
    search[search.name.isin(["rf_ablation_composition", "rf_ablation_conditions", "rf_refine_03"])].to_csv(
        run / "feature_ablation.csv", index=False)
    if not full_search:
        import shutil
        for name in ["main_cv_summary.csv", "iteration_progress.csv", "blend_trials.csv"]:
            shutil.copyfile(MAIN_RUN / name, run / f"archived_{name}")
        for suffix in ("png", "svg", "pdf"):
            name = f"main_tuning_progress.{suffix}"
            shutil.copyfile(MAIN_RUN / "figures" / name, figures / f"archived_{name}")

    score = tested.loc[tested.model.eq(lock["primary"])].iloc[0]
    frozen_scores = pd.read_csv(MAIN_RUN / "holdout_metrics.csv")
    comparable = ["accuracy", "macro_f1", "balanced_accuracy"]
    parity = tested[["model", *comparable]].merge(
        frozen_scores[["model", *comparable]], on="model", suffixes=("_fresh", "_archive")
    )
    for name in comparable:
        parity[name + "_difference"] = parity[name + "_fresh"] - parity[name + "_archive"]
    parity.to_csv(run / "platform_score_comparison.csv", index=False)
    base = frozen_scores[frozen_scores.model.eq(lock["primary"])]
    run_note = dict(mode="full_search" if full_search else "refit_locked_models",
                    tuning_curve="fresh search" if full_search else "archived full search",
                    primary=lock["primary"], test_rows=int(score.rows),
                    accuracy=float(score.accuracy), macro_f1=float(score.macro_f1),
                    archived_windows_reference=base.to_dict("records"),
                    python=platform.python_version(), platform=platform.platform(),
                    libraries={k: version(k) for k in ["numpy", "pandas", "scikit-learn", "matplotlib", "lightgbm", "rdkit"]})
    (run / "colab_run_summary.json").write_text(json.dumps(run_note, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_note, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    run = cli.parse_args().run.resolve()
    summarize(run)
