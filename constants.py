########################################################
# Constants
########################################################

# Data paths
from pathlib import Path

import numpy as np

DIR_ROOT = Path(__file__).resolve().parent  # constants.py sits in the repo root
DIR_DATA = DIR_ROOT / "data"
DIR_RESULTS = DIR_ROOT / "results"

# --- dataset December 2012
DATASET_2012 = "abin_wave_wind_2012"  # results/<dataset>/ subfolder
FILE_DATA_RAW_2012 = DIR_DATA / "abin_wave_wind_2012.csv"
# ---

# --- dataset 2011-2016
DATASET_2011_2016 = "abin_wave_2011_2016"  # results/<dataset>/ subfolder
FILE_DATA_RAW_2011_2016 = DIR_DATA / "abin_wave_2011_2016.csv"
# ---

FILE_DATA_PROCESSED_2012 = DIR_DATA / "data_train_test_abin_wave_wind_2012.pickle"
FILE_DATA_PROCESSED_2011_2016 = DIR_DATA / "data_train_test_abin_wave_2011_2016.pickle"
FILE_CV_RESULTS = "cv_results.csv"
FILE_MODEL_AND_DATA = "model_and_data.pkl"
FILE_SHAP_TRAIN = "shap_train.pkl"
FILE_SHAP_TEST = "shap_test.pkl"

# Data processing

# --- dataset December 2012
COLUMN_TARGET_2012 = "AI_10min"  # Abnormality Index (AbnI) = H_max / H_s over the following 10 minutes
# ---

# --- dataset 2011-2016
COLUMN_TARGET_2011_2016 = "target_abnormality_index"  # Abnormality Index (AbnI) = H_max / H_s
COLUMN_TIME_2011_2016 = "predictor_start"  # start of the 30-minute predictor window
# ---

ROGUE_WAVE_THRESHOLD = 2.0  # rogue-wave definition, Haver & Andersen (2000); class 1 for classification
WAVE_CUTOFF = 2.7  # cutoff for AbnI, used to filter out physically non-meaningful waves

CLASS_THRESHOLD_LOW = 1.5  # lower cut-off for classification
COLUMN_LABEL = "label"  # binary target written by the classification script

NEARMISS_VERSION = 1  # NearMiss variant used by --undersampling nearmiss.

# --- dataset December 2012
# The 17 metocean features used for modelling
COLUMN_FEATURES_2012 = [
    "H_s",
    "lambda_40",
    "lambda_30",
    "L_deep",
    "s",
    "mu",
    "kh",
    "T_p",
    "nu",
    "Q_p",
    "BFI",
    "r",
    "v_wind",
    "v_gust",
    "T_air",
    "p",
    "Delta_p_1h",
]
# ---


# --- dataset 2011-2016
# Wave-only predictors. Meteorological variables (wind, pressure) are not yet
# available for the full 2011-2016 period and are therefore excluded.
COLUMN_FEATURES_2011_2016 = [
    "input_hm0_m",
    "input_tm01_s",
    "input_tm02_s",
    "input_peak_period_s",
    "input_peak_wavenumber_rad_m",
    "input_peak_wavelength_m",
    "input_crest_trough_correlation",
    "input_spectral_width_longuet_higgins",
    "input_goda_peakedness",
    "input_relative_low_frequency_energy_0p05_0p10",
    "input_relative_high_frequency_energy_0p25_1p0",
    "input_skewness",
    "input_excess_kurtosis",
    "input_steepness_root_2m0_kp",
    "input_log10_ursell_number",
    "input_log10_relative_depth",
    "input_haefner_bfi_peakedness",
    "input_spectral_moment_m2",
    "input_spectral_moment_m4",
]
# ---

COLUMN_FOLD = "fold"

# Plotting

TIME_SERIES_PLOT_SUBSAMPLE = 10_000  # subsample for the time series plot

# --- dataset December 2012
ROLLING_WINDOW_SMALL_2012 = 100  # window size for the small rolling mean
ROLLING_WINDOW_MEDIUM_2012 = 500  # window size for the medium rolling mean
ROLLING_WINDOW_LARGE_2012 = 5000  # window size for the large rolling mean
# ---

# --- dataset 2011-2016
ROLLING_WINDOW_SMALL_2011_2016 = 32  # ~1 day
ROLLING_WINDOW_MEDIUM_2011_2016 = 224  # ~1 week
ROLLING_WINDOW_LARGE_2011_2016 = 960  # ~1 month
# ---

N_BLOCKS = 8  # coarse blocks of the record used to colour the embeddings
EMBED_SUBSAMPLE = 50_000  # systematic sub-sample used for UMAP and for the scatter panels

# Model training

TEST_FRACTION = 0.20
NUM_CV = 5

# --- dataset December 2012
PURGE_GAP_2012 = 1_000
# ---

# --- dataset 2011-2016
PURGE_GAP_2011_2016 = 0
# ---

HYPERPARAMETER_GRID_LM = {
    "alpha": np.logspace(-5, 0, 9),  # Overall Elastic Net regularisation strength
    "l1_ratio": [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0],  # L1–L2 penalty mixture
    "max_iter": [20_000],  # Maximum coordinate-descent iterations
    "tol": [1e-4],  # Convergence tolerance
    "selection": ["cyclic"],  # Update coefficients sequentially
}

HYPERPARAMETER_GRID_RF = {
    "n_estimators": [100, 250],  # Number of trees
    "max_depth": [None, 10, 20, 30],  # Maximum depth of each tree
    "max_samples": [0.25, 0.50, 0.75],  # Fraction of rows sampled per tree
    "max_features": ["sqrt", 0.5, 1.0],  # Features considered at each split
    "min_samples_leaf": [20, 50, 100],  # Minimum observations in a leaf
    "min_samples_split": [2, 10, 50],  # Minimum observations required to split
    "criterion": ["squared_error"],  # Split quality based on variance reduction
}

HYPERPARAMETER_GRID_XGB = {
    "n_estimators": [100, 500],  # Number of boosting trees
    "learning_rate": [0.02, 0.10],  # Contribution of each new tree
    "max_depth": [5, 10, 20],  # Maximum interaction depth of each tree
    "min_child_weight": [1, 20],  # Minimum Hessian weight in a child
    "subsample": [0.25, 0.50, 0.75],  # Fraction of rows used per tree
    "colsample_bytree": [0.8],  # Fraction of features used per tree
    "gamma": [0.0, 0.5],  # Minimum gain required for a split
    "reg_alpha": [0.01, 0.50, 1.0],  # L1 regularisation on leaf weights
    "reg_lambda": [5.0],  # L2 regularisation on leaf weights
    "tree_method": ["hist"],  # Histogram-based tree construction
}


############################################
# Classification
############################################

HYPERPARAMETER_GRID_CLF_LM = {
    "C": np.logspace(-4, 2, 7),  # Inverse regularisation strength
    "penalty": ["l1", "l2"],  # Sparse or dense coefficients
    "solver": ["saga"],  # The solver that supports both penalties
    "class_weight": [None, "balanced"],  # Re-weight the rare class in the loss
    "max_iter": [5_000],  # Enough iterations for saga to converge
}

HYPERPARAMETER_GRID_CLF_RF = {
    "n_estimators": [250],  # Number of trees
    "max_depth": [10, 20, None],  # Maximum depth of each tree
    "max_features": ["sqrt", 0.5],  # Features considered at each split
    "min_samples_leaf": [5, 20, 50],  # Minimum observations in a leaf
    "class_weight": [None, "balanced_subsample"],  # Re-weight the rare class per tree
    "criterion": ["gini"],  # Split quality
}

HYPERPARAMETER_GRID_CLF_XGB = {
    "n_estimators": [200, 500],  # Number of boosting trees
    "learning_rate": [0.05, 0.10],  # Contribution of each new tree
    "max_depth": [3, 6],  # Maximum interaction depth of each tree
    "min_child_weight": [1, 20],  # Minimum Hessian weight in a child
    "subsample": [0.75],  # Fraction of rows used per tree
    "colsample_bytree": [0.8],  # Fraction of features used per tree
    "reg_lambda": [1.0, 5.0],  # L2 regularisation on leaf weights
    "scale_pos_weight": [1.0, 10.0],  # Re-weight the rare class in the gradient
    "tree_method": ["hist"],  # Histogram-based tree construction
}
