# Prediction of Rogue Waves

Rogue waves are exceptionally large, unexpected ocean waves — waves that exceed twice the significant wave height of the sea state around them. They rise with almost no warning, and they are a genuine hazard to shipping and offshore operations. This repository analyses radar measurements from the K14 gas platform in the southern North Sea and asks how far the sea state of the preceding half hour says anything about the largest wave that follows.

## Datasets

Two records are analysed, with the same target — the abnormality index AbnI = H_max / H_s, where a value of 2.0 or more marks a rogue wave — but very different sampling.

**`abin_wave_wind_2012.csv`** — December 2012, roughly 1.05 million individual waves, 17 metocean predictors covering waves, spectra, wind and pressure. The target is AbnI over the ten minutes following each wave, and the rows come from a sliding window, so neighbouring rows describe almost the same piece of ocean.

**`abin_wave_2011_2016.csv`** — October 2011 to December 2016, 49,768 slots, 19 wave and spectral predictors. Each slot pairs a fixed 30-minute predictor window with a target window holding exactly the next 100 waves, and the slots are spaced 45 minutes apart without overlap. Meteorological variables are not yet available for this period, so the predictors are wave-derived only.

The second record exists because the first one overlaps: in the 2012 matrix the target autocorrelation is 0.99 between neighbouring rows, which inflates any apparent signal and makes an honest train/test split difficult. The 2011–2016 sampling removes the overlap.

Constants that differ between the two datasets carry a suffix in `constants.py` (`_2012` or `_2011_2016`), and each notebook and training run selects one through a single `SUFFIX` string.

## Scope

The current goal is deliberately modest: **explore both records, and establish whether baseline models can predict AbnI at all.**

- **Exploration.** How the sea state evolves along the record, how strongly consecutive rows depend on one another, whether rogue waves cluster, and what that dependence implies for honest validation. This drives the choice of chronological, purged train/test splits.
- **Baseline modelling.** Elastic Net, random forest and XGBoost regression, each trained under both grouped k-fold and forward-chaining time-series cross-validation, and evaluated on a held-out chronological block.

The question at this stage is whether there is a learnable signal, not which model wins. Feature attribution and more elaborate models only become worth the effort once a baseline clears a climatology benchmark.


## Installation

The project is managed with [uv](https://docs.astral.sh/uv/). Install it once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or, with Homebrew, `brew install uv`.

Then clone the repository and create the environment:

```bash
git clone https://github.com/HelmholtzAI-Consultants-Munich/rogue_wave_forecasting.git
cd rogue_wave_forecasting
uv sync
```

`uv sync` reads `pyproject.toml` and `uv.lock`, fetches Python 3.13 if it is not already available, and creates a `.venv` with exactly the locked package versions. No separate virtual-environment step is needed.

Launch JupyterLab:

```bash
uv run jupyter lab
```

`uv run` uses the project environment automatically, so the `.venv` never has to be activated by hand.

## Training

Training is driven from the command line, with `--suffix` selecting the dataset:

```bash
uv run python scripts/train_regression_model.py --model_type lm --cv_type grouped --suffix _2011_2016 --n_jobs 8
```

`--model_type` is one of `lm`, `rf` or `xgb`; `--cv_type` is `grouped` or `time_series`. Results land in `results/<dataset>/<model_type>_<cv_type>/`, which is where the evaluation sections of the notebooks read them from. The `scripts/train_*_regressor.sh` files run the same commands under SLURM.

## Notes

- `uv.lock` is resolved for Apple Silicon macOS and Linux x86_64. Other platforms need a fresh `uv lock`.
- `uv sync` removes anything not in the lock file. Use `uv sync --inexact` to keep packages you have installed alongside the project.
- `requires-python` is pinned to `>=3.13,<3.14`: numba, pulled in by umap-learn, shap and fgclustering, has no Python 3.14 wheels.

## License

MIT — see [LICENSE](LICENSE).
