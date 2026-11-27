# Predicting Zeolite Frameworks from Synthesis Recipes

Mingfei Liu and Sushrit Garapati, Fall 2026, CHE1147 Team 15, University of Toronto.

This project predicts one of ten common zeolite frameworks from ingredients,
crystallization conditions, and organic-template features in 6,408 ZeoSyn recipes.
Recipes from the same publication or with matching recorded inputs stay together.
We reserved 1,282 recipes for testing and rotated validation through four grouped
folds within the 5,126-recipe training set. Mean validation macro-F1 selected
categorical LightGBM, which achieved **79.41% test accuracy** and **0.7609 test macro-F1**.

## Run in Google Colab

Open [the standalone notebook](notebooks/11-ml-sg-colab-standalone.ipynb) in a Colab CPU runtime
and choose **Run all**. It installs the pinned model environment, downloads the
verified workbook, and refits six models on the frozen grouped splits. The last
cell gives the location of the results ZIP. Set RUN_FULL_SEARCH to True to repeat
all 34 configurations and 18 blends.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and run the following from the repository root.
With Git Bash or PowerShell, uv run selects the project environment without activation.

~~~text
uv sync --python 3.10.21
uv run python -m zeosyn verify-grouped-main --replay
uv run python -m tools.plot_final_shap
uv run python -m zeosyn grouped-main --out reports/experiments/reproduce-local --locked-run reports/experiments/grouped-fourfold-2026-11-18
uv run python -m zeosyn verify-grouped-main --run reports/experiments/reproduce-local --replay
uv run python -m zeosyn.colab_core --run reports/experiments/reproduce-local
~~~

Remove the locked-run argument and its value to repeat the complete model search.
Choose a fresh output directory for each training run. Some XGBoost comparison
scores vary slightly by platform. The report uses the saved comparison tables.

## Repository files

- [Input data and split assignments](data/) and [source credits](references/DATA_SOURCES.md)
- [Preprocessing and model code](zeosyn/)
- [Model lock, validation scores, test results, and plots](reports/experiments/grouped-fourfold-2026-11-18/)
- [TreeSHAP analysis](reports/interpretation/final-lightgbm-shap/) and [figure script](tools/plot_final_shap.py)
- [Figures used to describe training and results](reports/figures/)

The task covers single reported outcomes from ten known frameworks. Prior use of
this dataset limits claims of fully independent confirmation. New sources and
experimental validation are needed to extend these conclusions.
