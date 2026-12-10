#!/bin/bash
#SBATCH --job-name=train_xgb_clf
#SBATCH --output=train_xgb_clf.out
#SBATCH --error=train_xgb_clf.err
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=500GB

# uv lives in ~/.local/bin after the one-time cluster setup (see README)
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy

# train_classification_model.py resolves ../data and ../results, so run from scripts/
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

echo "Using uv:"
uv --version
echo "Using Python:"
uv run --project .. --no-sync python -V

SUFFIX=_2011_2016
N_JOBS=50

# The six variations: one or two thresholds, crossed with no / random / nearmiss
# undersampling. Drop a value from CV_TYPES to run only one cross-validation scheme.
CV_TYPES="grouped time_series"
BINARIZATIONS="single double"
UNDERSAMPLINGS="none random nearmiss"

for cv_type in $CV_TYPES; do
    for binarization in $BINARIZATIONS; do
        for undersampling in $UNDERSAMPLINGS; do
            echo "=== xgb | $cv_type | $binarization threshold | $undersampling undersampling ==="
            # --no-sync: use the .venv built on the login node, never hit the network here
            uv run --project .. python -u train_classification_model.py \
                --model_type xgb \
                --cv_type $cv_type \
                --binarization $binarization \
                --undersampling $undersampling \
                --n_jobs $N_JOBS \
                --suffix $SUFFIX
        done
    done
done
