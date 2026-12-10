############################################
# imports
############################################

import os
import sys
import time
import pickle
import argparse

import pandas as pd
import numpy as np

from pathlib import Path
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DIR_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(DIR_ROOT))
sys.path.append(str(DIR_ROOT / "scripts"))


import utils

import constants as const

# Constants that exist once per dataset carry a suffix in constants.py and are read as
# getattr(const, f"<NAME>{suffix}") from the --suffix given for the run.

SEED = 42

############################################
# Train Model
############################################


def argument_parser():
    parser = argparse.ArgumentParser(description="Train classification model.")
    parser.add_argument("--model_type", type=str, help="Type of model to train")
    parser.add_argument("--cv_type", type=str, help="Type of cross-validation")
    parser.add_argument("--n_jobs", type=int, default=1, help="Number of parallel jobs")
    parser.add_argument(
        "--suffix",
        type=str,
        required=True,
        help="Dataset suffix of the constants to use, e.g. _2011_2016 or _2012",
    )
    parser.add_argument(
        "--binarization",
        type=str,
        choices=["single", "double"],
        required=True,
        help="single: class 0 is everything below the rogue threshold. "
        "double: class 0 is below CLASS_THRESHOLD_LOW and the rows in between are dropped",
    )
    parser.add_argument(
        "--undersampling",
        type=str,
        choices=["none", "random", "nearmiss"],
        required=True,
        help="Undersampling of the majority class, applied to training folds only",
    )

    args = parser.parse_args()

    return args


def get_hyperparameter_grid(model_type):
    if model_type == "lm":
        hyperparameter_grid = const.HYPERPARAMETER_GRID_CLF_LM

    elif model_type == "rf":
        hyperparameter_grid = const.HYPERPARAMETER_GRID_CLF_RF

    elif model_type == "xgb":
        hyperparameter_grid = const.HYPERPARAMETER_GRID_CLF_XGB
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return hyperparameter_grid


def get_model_instance(model_type, seed):
    if model_type == "lm":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(random_state=seed)

    elif model_type == "rf":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(random_state=seed)

    elif model_type == "xgb":
        from xgboost import XGBClassifier

        model = XGBClassifier(random_state=seed, n_jobs=1)  # n_jobs=1 to avoid nested parallelism

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def get_sampler(undersampling, seed):
    # Undersamplers run inside the imblearn pipeline, so they only ever see the training
    # part of a fold. Validation folds and the test set keep their natural class balance.
    if undersampling == "none":
        return "passthrough"

    elif undersampling == "random":
        from imblearn.under_sampling import RandomUnderSampler

        return RandomUnderSampler(sampling_strategy=1.0, random_state=seed)

    elif undersampling == "nearmiss":
        from imblearn.under_sampling import NearMiss

        return NearMiss(version=const.NEARMISS_VERSION, sampling_strategy=1.0)

    else:
        raise ValueError(f"Unknown undersampling: {undersampling}")


def binarize(y, binarization, threshold_low, threshold_high):
    """Turn the continuous AbnI into a 0/1 label and say which rows to keep.

    single: class 1 is AbnI >= threshold_high, class 0 is everything else.
    double: class 0 is AbnI < threshold_low, class 1 is AbnI >= threshold_high, and the
    rows between the two thresholds are dropped to make the classes more extreme.
    """
    label = (y >= threshold_high).astype(int)

    if binarization == "single":
        keep = pd.Series(True, index=y.index)
    elif binarization == "double":
        keep = (y < threshold_low) | (y >= threshold_high)
    else:
        raise ValueError(f"Unknown binarization: {binarization}")

    return label, keep


def load_data(file_data, column_target, column_features, column_fold):

    with open(file_data, "rb") as handle:
        data_train, data_test = pickle.load(handle)

    X_train, y_train = data_train[column_features], data_train[column_target]
    X_test, y_test = data_test[column_features], data_test[column_target]
    cv_groups = data_train[column_fold]

    return data_train, data_test, X_train, y_train, X_test, y_test, cv_groups


def run_CV(model, hyperparameter_grid, cv_type, num_cv, X, y, groups, n_jobs, purge_gap, verbose=0):

    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
    }

    if cv_type == "grouped":

        mask = groups.between(1, num_cv)
        X = X.loc[mask]
        y = y.loc[mask]
        groups = groups.loc[mask]

        skf = list(GroupKFold(n_splits=num_cv).split(X, y, groups=groups))
    elif cv_type == "time_series":
        skf = list(
            TimeSeriesSplit(
                n_splits=num_cv, test_size=len(X) // 10, gap=purge_gap, max_train_size=None
            ).split(X, y)
        )

    gridsearch_cv = GridSearchCV(
        model,
        hyperparameter_grid,
        cv=skf,
        n_jobs=n_jobs,
        scoring=scoring,
        refit="roc_auc",
        verbose=verbose,
    )
    gridsearch_cv.fit(X, y)

    # Take the best estimator
    model = gridsearch_cv.best_estimator_

    # Get all CV results
    cv_results = pd.concat(
        [
            pd.DataFrame(gridsearch_cv.cv_results_["params"]),
            pd.DataFrame(
                {
                    "roc_auc": gridsearch_cv.cv_results_["mean_test_roc_auc"],
                    "average_precision": gridsearch_cv.cv_results_["mean_test_average_precision"],
                    "f1": gridsearch_cv.cv_results_["mean_test_f1"],
                    "balanced_accuracy": gridsearch_cv.cv_results_["mean_test_balanced_accuracy"],
                }
            ),
        ],
        axis=1,
    )

    return model, cv_results


def evaluate_model(model, X, y, set_name, dir_output=None, filename_csv=None, save=False):
    print(f"Evaluate on {set_name} Set")

    y_pred = model.predict(X)
    y_score = model.predict_proba(X)[:, 1]

    accuracy = round(accuracy_score(y, y_pred), 3)
    balanced_accuracy = round(balanced_accuracy_score(y, y_pred), 3)
    precision = round(precision_score(y, y_pred, zero_division=0), 3)
    recall = round(recall_score(y, y_pred, zero_division=0), 3)
    f1 = round(f1_score(y, y_pred, zero_division=0), 3)
    roc_auc = round(roc_auc_score(y, y_score), 3)
    average_precision = round(average_precision_score(y, y_score), 3)

    print(
        f"{set_name} set performance: roc_auc={roc_auc:.3f}, average_precision={average_precision:.3f}, "
        f"f1={f1:.3f}, balanced_accuracy={balanced_accuracy:.3f}, precision={precision:.3f}, "
        f"recall={recall:.3f}, accuracy={accuracy:.3f}"
    )
    print(f"{set_name} confusion matrix [[tn, fp], [fn, tp]]:\n{confusion_matrix(y, y_pred)}")
    print(f"{set_name} class balance: {int((y == 1).sum()):,} positive of {len(y):,} rows")

    if save:
        output = [y, y_pred, y_score, accuracy, balanced_accuracy, precision, recall, f1, roc_auc, average_precision]
        with open(f"{dir_output}/{filename_csv}", "wb") as handle:
            pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)


def get_model_size(model):
    serialized = pickle.dumps(
        model,
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    size_gib = len(serialized) / 1024**3
    print(f"Serialized model size: {size_gib:.4f} GiB")

    return size_gib


def train(
    model_type,
    column_target,
    column_features,
    column_fold,
    column_label,
    cv_type,
    num_cv,
    purge_gap,
    binarization,
    threshold_low,
    threshold_high,
    undersampling,
    file_data,
    file_model_and_data,
    file_cv_results,
    dir_output,
    n_jobs,
):

    print(f"Setup {model_type}...")
    hyperparameter_grid = get_hyperparameter_grid(model_type)

    print(f"Storing results in {dir_output} and using {n_jobs} cores from {os.cpu_count()} available cores.")
    print(hyperparameter_grid)

    print(f"Loading data from {file_data}...")
    data_train, data_test, X_train, y_train, X_test, y_test, cv_groups = load_data(
        file_data, column_target, column_features, column_fold
    )

    print(f"Binarizing the target ({binarization} threshold)...")
    y_train, keep_train = binarize(y_train, binarization, threshold_low, threshold_high)
    y_test, keep_test = binarize(y_test, binarization, threshold_low, threshold_high)

    data_train = data_train.loc[keep_train].assign(**{column_label: y_train[keep_train]})
    data_test = data_test.loc[keep_test].assign(**{column_label: y_test[keep_test]})
    X_train, y_train, cv_groups = X_train.loc[keep_train], y_train[keep_train], cv_groups.loc[keep_train]
    X_test, y_test = X_test.loc[keep_test], y_test[keep_test]

    print(
        f"{len(X_train):,} train rows in folds {sorted(set(cv_groups))} "
        f"({int(y_train.sum()):,} positive, {100 * y_train.mean():.2f} %), "
        f"{len(X_test):,} test rows ({int(y_test.sum()):,} positive, {100 * y_test.mean():.2f} %), "
        f"{X_train.shape[1]} features."
    )

    print("Getting model instance...")
    base_model = get_model_instance(model_type, SEED)
    sampler = get_sampler(undersampling, SEED)
    # NearMiss picks neighbours by distance, so it needs standardised features just as the
    # linear model does.
    needs_scaling = model_type in {"lm"} or undersampling == "nearmiss"
    pipeline = Pipeline(
        [
            ("scale", StandardScaler() if needs_scaling else "passthrough"),
            ("sample", sampler),
            ("model", base_model),
        ]
    )
    hyperparameter_grid = {f"model__{name}": values for name, values in hyperparameter_grid.items()}

    print("Tuning hyperparameters with cross-validation...")
    start = time.time()
    model, cv_results = run_CV(
        pipeline,
        hyperparameter_grid,
        cv_type,
        num_cv,
        X_train,
        y_train,
        cv_groups,
        n_jobs,
        purge_gap,
        verbose=2,
    )
    end = time.time()
    print(f"Model training took {end - start:.2f} seconds")

    print("Evaluating model parameter configurations...")
    cv_results = cv_results.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    cv_results.to_csv(f"{dir_output}/{file_cv_results}", index=False)
    print(cv_results)

    evaluate_model(model, X_train, y_train, set_name="Training")
    evaluate_model(model, X_test, y_test, set_name="Test")

    with open(f"{dir_output}/{file_model_and_data}", "wb") as handle:
        pickle.dump([data_train, data_test, model], handle, protocol=pickle.HIGHEST_PROTOCOL)

    size_gib = get_model_size(model)

    print("Done.")


def load_data_and_model(
    file_data_model,
    column_label,
    column_features,
    dir_output=None,
    output=True,
):

    # Load and unpack the data
    with open(file_data_model, "rb") as handle:
        data_train, data_test, model = pickle.load(handle)

    X_train, y_train = data_train[column_features], data_train[column_label]
    X_test, y_test = data_test[column_features], data_test[column_label]

    if isinstance(model, RandomForestClassifier):
        tree_depths = [estimator.tree_.max_depth for estimator in model.estimators_]
        average_depth = sum(tree_depths) / len(tree_depths)
        print(f"Loaded the following model: {model} with an average tree depth of : {average_depth}")

    if output:
        evaluate_model(model=model, X=X_train, y=y_train, set_name="Training")
        evaluate_model(model=model, X=X_test, y=y_test, set_name="Test")

    return model, data_train, data_test, X_train, y_train, X_test, y_test


def main():
    args = argument_parser()

    dataset = getattr(const, f"DATASET{args.suffix}")
    run_name = f"clf_{args.model_type}_{args.cv_type}_{args.binarization}_{args.undersampling}"
    dir_output = f"{const.DIR_RESULTS}/{dataset}/{run_name}"
    os.makedirs(dir_output, exist_ok=True)

    train(
        model_type=args.model_type,
        column_target=getattr(const, f"COLUMN_TARGET{args.suffix}"),
        column_features=getattr(const, f"COLUMN_FEATURES{args.suffix}"),
        purge_gap=getattr(const, f"PURGE_GAP{args.suffix}"),
        file_data=getattr(const, f"FILE_DATA_PROCESSED{args.suffix}"),
        column_fold=const.COLUMN_FOLD,
        column_label=const.COLUMN_LABEL,
        cv_type=args.cv_type,
        num_cv=const.NUM_CV,
        binarization=args.binarization,
        threshold_low=const.CLASS_THRESHOLD_LOW,
        threshold_high=const.ROGUE_WAVE_THRESHOLD,
        undersampling=args.undersampling,
        file_model_and_data=const.FILE_MODEL_AND_DATA,
        file_cv_results=const.FILE_CV_RESULTS,
        dir_output=dir_output,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
