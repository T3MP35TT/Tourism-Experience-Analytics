"""Expanded, leakage-aware model tournament for Tourism Experience Analytics.

All candidate preprocessing is fitted within each CV fold. Supervised validation
is grouped by UserId. The final user holdout is never used for model selection.
"""
from __future__ import annotations

from pathlib import Path
import json
import time
import warnings
import gc
import subprocess
import sys
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR

CAT_FEATURES_REG = [
    "Continent", "Region", "Country", "VisitMode",
    "AttractionCategory", "AttractionId", "AttractionCityId",
]
CAT_FEATURES_CLS = [
    "Continent", "Region", "Country",
    "AttractionCategory", "AttractionId", "AttractionCityId",
]
NUM_FEATURES = ["VisitYear", "VisitMonth"]


class EncodedXGBClassifier(ClassifierMixin, BaseEstimator):
    """Encode string target labels for XGBoost and restore original labels at predict time."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.utils.class_weight import compute_sample_weight
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(np.asarray(y).astype(str))
        weights = compute_sample_weight("balanced", y_encoded)
        self.estimator.fit(X, y_encoded, model__sample_weight=weights)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        pred = np.asarray(self.estimator.predict(X)).reshape(-1).astype(int)
        return self.label_encoder_.inverse_transform(pred)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)



def _preprocessor(cat_features: list[str], *, dense: bool = False) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=15,
                sparse_output=True,
                dtype=np.float32,
            ), cat_features),
            ("num", StandardScaler(), NUM_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
    )


def _build_estimator(name: str, task: str, random_state: int, overrides: dict | None = None):
    """Return an sklearn estimator and whether it consumes native CatBoost cats."""
    overrides = overrides or {}
    reg = task == "regression"
    cat_features = CAT_FEATURES_REG if reg else CAT_FEATURES_CLS
    prep = _preprocessor(cat_features)

    if name == "DummyMean":
        return DummyRegressor(strategy="mean"), False
    if name == "DummyMostFrequent":
        return DummyClassifier(strategy="most_frequent"), False
    if name == "Ridge":
        model = Ridge(solver="lsqr", alpha=2.0)
        params = {"alpha": [0.3, 5.0]}
    elif name == "ElasticNet":
        model = ElasticNet(alpha=0.001, l1_ratio=0.25, max_iter=350, tol=1e-2, selection="random", random_state=random_state)
        params = {"alpha": [0.0005, 0.005]}
    elif name == "LogisticRegression":
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, tol=5e-4, solver="lbfgs", random_state=random_state)
        params = {"C": [0.3, 2.0]}
    elif name == "LinearSVR":
        model = LinearSVR(C=0.5, epsilon=0.1, max_iter=1800, tol=1e-2, dual="auto", random_state=random_state)
        params = {"C": [0.2, 1.0]}
    elif name == "LinearSVC":
        model = LinearSVC(C=0.5, class_weight="balanced", dual="auto", max_iter=6000, random_state=random_state)
        params = {"C": [0.2, 1.0]}
    elif name in {"RBFSVR", "RBFSVC"}:
        # Nonlinear kernel SVMs are benchmarked in a compact latent space.
        # The CV runner caps their user-complete training sample to control
        # the quadratic memory/time cost of kernel methods.
        model = (SVR(C=1.0, epsilon=0.1, kernel="rbf", gamma="scale") if reg else
                 SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"))
        params = {"C": [0.5, 2.0]}
        pipe = Pipeline([
            ("preprocessor", prep),
            ("svd", TruncatedSVD(n_components=10, random_state=random_state)),
            ("latent_scale", StandardScaler()),
            ("model", model),
        ])
        pipe.set_params(**{f"model__{k}": v for k, v in overrides.items()})
        return pipe, False
    elif name == "RandomForest":
        common = dict(n_estimators=40, max_depth=10, min_samples_leaf=10,
                      max_features="sqrt", n_jobs=1, random_state=random_state)
        model = (RandomForestRegressor(**common) if reg else
                 RandomForestClassifier(**common, class_weight="balanced_subsample"))
        params = {"max_depth": [12, 20]}
    elif name == "ExtraTrees":
        common = dict(n_estimators=20, max_depth=8, min_samples_leaf=20,
                      max_features="sqrt", n_jobs=1, random_state=random_state)
        model = (ExtraTreesRegressor(**common) if reg else
                 ExtraTreesClassifier(**common, class_weight="balanced"))
        params = {"min_samples_leaf": [2, 8]}
    elif name == "HistGradientBoosting":
        # Use native categorical splits instead of expanding high-cardinality
        # country/attraction features into a dense one-hot matrix. The encoder
        # is fitted inside each fold; unseen validation categories become NaN.
        common = dict(max_iter=40, learning_rate=0.06, max_leaf_nodes=15,
                      l2_regularization=1.0, early_stopping=True,
                      categorical_features=[True] * len(cat_features) + [False] * len(NUM_FEATURES),
                      random_state=random_state)
        model = (HistGradientBoostingRegressor(**common) if reg else
                 HistGradientBoostingClassifier(**common, class_weight="balanced"))
        params = {"max_leaf_nodes": [15, 31]}
        hgb_prep = ColumnTransformer(
            transformers=[
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat_features),
                ("num", StandardScaler(), NUM_FEATURES),
            ], remainder="drop", sparse_threshold=0.0,
        )
        pipe = Pipeline([("preprocessor", hgb_prep), ("model", model)])
        pipe.set_params(**{f"model__{k}": v for k, v in overrides.items()})
        return pipe, False
    elif name == "KNN":
        # KNN is screened in a low-dimensional latent space to avoid quadratic
        # distance calculations on the raw, high-dimensional one-hot matrix.
        model = KNeighborsRegressor(n_neighbors=11, weights="distance", algorithm="kd_tree") if reg else \
                KNeighborsClassifier(n_neighbors=11, weights="distance", algorithm="kd_tree")
        params = {"n_neighbors": [7, 19]}
        pipe = Pipeline([
            ("preprocessor", prep),
            ("svd", TruncatedSVD(n_components=10, random_state=random_state)),
            ("model", model),
        ])
        pipe.set_params(**{f"model__{k}": v for k, v in overrides.items()})
        return pipe, False
    elif name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        common = dict(iterations=100, depth=5, learning_rate=0.05,
                      l2_leaf_reg=5.0, random_seed=random_state,
                      verbose=False, allow_writing_files=False, thread_count=1)
        model = (CatBoostRegressor(**common, loss_function="RMSE") if reg else
                 CatBoostClassifier(**common, loss_function="MultiClass", auto_class_weights="Balanced"))
        params = {"depth": [4, 7]}
        model.set_params(**overrides)
        return model, True
    elif name == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor
        common = dict(n_estimators=80, max_depth=4, learning_rate=0.05,
                      subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                      min_child_weight=5, tree_method="hist", n_jobs=1,
                      random_state=random_state)
        if reg:
            model = XGBRegressor(**common, objective="reg:squarederror")
        else:
            model = XGBClassifier(**common, objective="multi:softprob",
                                  eval_metric="mlogloss")
        params = {"max_depth": [3, 6]}
        pipe = Pipeline([("preprocessor", prep), ("model", model)])
        pipe.set_params(**{f"model__{k}": v for k, v in overrides.items()})
        if not reg:
            return EncodedXGBClassifier(pipe), False
        return pipe, False
    elif name == "LightGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor
        common = dict(n_estimators=90, learning_rate=0.05, num_leaves=15,
                      max_depth=-1, min_child_samples=30, reg_lambda=2.0,
                      verbosity=-1, n_jobs=1, random_state=random_state)
        model = (LGBMRegressor(**common) if reg else
                 LGBMClassifier(**common, class_weight="balanced"))
        params = {"num_leaves": [15, 31]}
    else:
        raise ValueError(f"Unknown model candidate: {name}")

    pipe = Pipeline([("preprocessor", prep), ("model", model)])
    pipe.set_params(**{f"model__{k}": v for k, v in overrides.items()})
    return pipe, False


def _fit_model(estimator, native_cat: bool, name: str, X: pd.DataFrame,
               y: pd.Series, task: str, cat_features: list[str]):
    if native_cat:
        estimator.fit(X, y, cat_features=cat_features)
    else:
        estimator.fit(X, y)
    return estimator


def _predict_metrics(model, X_train, y_train, X_valid, y_valid, task: str) -> dict:
    train_pred = np.asarray(model.predict(X_train)).reshape(-1)
    valid_pred = np.asarray(model.predict(X_valid)).reshape(-1)
    if task == "regression":
        train_rmse = float(np.sqrt(mean_squared_error(y_train, train_pred)))
        valid_rmse = float(np.sqrt(mean_squared_error(y_valid, valid_pred)))
        return {
            "RMSE": valid_rmse,
            "MAE": float(mean_absolute_error(y_valid, valid_pred)),
            "R2": float(r2_score(y_valid, valid_pred)),
            "Train_RMSE": train_rmse,
            "Train_MAE": float(mean_absolute_error(y_train, train_pred)),
        }
    return {
        "MacroF1": float(f1_score(y_valid, valid_pred, average="macro", zero_division=0)),
        "WeightedF1": float(f1_score(y_valid, valid_pred, average="weighted", zero_division=0)),
        "Accuracy": float(accuracy_score(y_valid, valid_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_valid, valid_pred)),
        "MacroPrecision": float(precision_score(y_valid, valid_pred, average="macro", zero_division=0)),
        "MacroRecall": float(recall_score(y_valid, valid_pred, average="macro", zero_division=0)),
        "Train_MacroF1": float(f1_score(y_train, train_pred, average="macro", zero_division=0)),
    }


def _run_cv_candidate(name, task, X, y, groups, folds, random_state, overrides=None):
    values: list[dict] = []
    elapsed = 0.0
    cat_features = CAT_FEATURES_REG if task == "regression" else CAT_FEATURES_CLS
    for fold_no, (tr, va) in enumerate(folds, start=1):
        estimator, native_cat = _build_estimator(name, task, random_state, overrides)
        fit_indices = np.asarray(tr)
        # Exact KNN on every row has quadratic query cost. Keep all validation
        # users but screen KNN using a deterministic, user-complete training subset.
        if name in {"KNN", "RBFSVR", "RBFSVC"}:
            train_user_ids = groups.iloc[fit_indices].drop_duplicates().to_numpy()
            cap = 3500 if name == "KNN" else 1200
            if len(train_user_ids) > cap:
                rng = np.random.default_rng(random_state + fold_no)
                sampled_users = set(rng.choice(train_user_ids, size=cap, replace=False).tolist())
                keep = groups.iloc[fit_indices].isin(sampled_users).to_numpy()
                fit_indices = fit_indices[keep]
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fit_model(estimator, native_cat, name, X.iloc[fit_indices], y.iloc[fit_indices], task, cat_features)
        fit_elapsed = time.perf_counter() - started
        elapsed += fit_elapsed
        m = _predict_metrics(estimator, X.iloc[fit_indices], y.iloc[fit_indices], X.iloc[va], y.iloc[va], task)
        if name in {"ExtraTrees", "HistGradientBoosting", "CatBoost", "XGBoost", "LightGBM", "RBFSVR", "RBFSVC"}:
            print(f"      {name} fold {fold_no}/{len(folds)} fit={fit_elapsed:.1f}s", flush=True)
        m["Fold"] = fold_no
        values.append(m)
    return values, elapsed


def _run_cv_candidate_isolated(name, task, X, y, groups, folds, random_state,
                               overrides=None, timeout_seconds: int = 180):
    """Execute one complete candidate CV in a fresh process.

    Isolating native tree libraries prevents OpenMP/joblib state from one booster
    (CatBoost/XGBoost/LightGBM) affecting the next candidate in long tournaments.
    """
    project_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="tourism_cv_") as temp_dir:
        temp_path = Path(temp_dir)
        payload_path = temp_path / "fold_payload.joblib"
        output_path = temp_path / "candidate_result.json"
        joblib.dump({"X": X, "y": y, "groups": groups, "folds": folds}, payload_path, compress=0)
        command = [
            sys.executable, "-m", "src.model_tournament_worker",
            "--payload", str(payload_path), "--output", str(output_path),
            "--model", str(name), "--task", str(task),
            "--random-state", str(int(random_state)),
            "--overrides", json.dumps(overrides or {}),
        ]
        try:
            process = subprocess.run(
                command, cwd=project_root, capture_output=True, text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{name} exceeded {timeout_seconds}s CV worker limit") from exc
        if process.returncode != 0:
            detail = (process.stderr or process.stdout or "No worker output")[-5000:]
            raise RuntimeError(f"Isolated {name} worker failed: {detail}")
        if not output_path.exists():
            raise RuntimeError(f"Isolated {name} worker produced no result file")
        result = json.loads(output_path.read_text(encoding="utf-8"))
        return result["fold_metrics"], float(result["fit_time_seconds"])


def _summary_row(name: str, folds: list[dict], elapsed: float, task: str, params: dict | None = None):
    row: dict[str, Any] = {"Model": name, "CV_Folds": len(folds),
                           "FitTime_Seconds": round(float(elapsed), 3),
                           "BestParams": json.dumps(params or {}, sort_keys=True)}
    keys = ["RMSE", "MAE", "R2", "Train_RMSE", "Train_MAE"] if task == "regression" else [
        "MacroF1", "WeightedF1", "Accuracy", "BalancedAccuracy", "MacroPrecision", "MacroRecall", "Train_MacroF1"]
    for key in keys:
        vals = np.asarray([f[key] for f in folds], dtype=float)
        row[key] = float(vals.mean())
        row[f"{key}_Std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    row["FoldMetrics"] = json.dumps(folds)
    return row


def _tuning_overrides(name: str, task: str) -> list[dict]:
    grids = {
        "Ridge": ([{"alpha": 0.3}, {"alpha": 5.0}]),
        "ElasticNet": ([{"alpha": 0.0005}, {"alpha": 0.005}]),
        "LinearSVR": ([{"C": 0.2}, {"C": 1.0}]),
        "LinearSVC": ([{"C": 0.2}, {"C": 1.0}]),
        "RBFSVR": ([{"C": 0.5}, {"C": 2.0}]),
        "RBFSVC": ([{"C": 0.5}, {"C": 2.0}]),
        "LogisticRegression": ([{"C": 0.3}, {"C": 2.0}]),
        "RandomForest": ([{"max_depth": 12}, {"max_depth": 20}]),
        "ExtraTrees": ([{"min_samples_leaf": 10}, {"min_samples_leaf": 20}]),
        "HistGradientBoosting": ([{"max_leaf_nodes": 15}, {"max_leaf_nodes": 31}]),
        "KNN": ([{"n_neighbors": 7}, {"n_neighbors": 19}]),
        "CatBoost": ([{"depth": 4}, {"depth": 7}]),
        "XGBoost": ([{"max_depth": 3}, {"max_depth": 6}]),
        "LightGBM": ([{"num_leaves": 15}, {"num_leaves": 31}]),
    }
    return grids.get(name, [{}])


def train_predictive_models(
    enriched: pd.DataFrame,
    artifacts_dir: Path,
    reports_dir: Path,
    *,
    n_splits: int = 5,
    test_size: float = 0.20,
    random_state: int = 42,
    cv_user_fraction: float = 0.60,
):
    """Run broad candidate tournaments, tune finalists and save selected models.

The five-fold model tournament uses a deterministic, user-stratified 60% sample
of development users to keep the broad candidate benchmark reproducible. Every
candidate uses the same five user-disjoint folds. KNN caps its fold training pool at
3,500 complete users; RBF-kernel SVMs cap at 1,200 complete users because their
kernel calculations become expensive at larger sample sizes.
Final selected models are refit on the complete development set for independent
test evaluation, then on all labelled data for deployment.
"""
    required = set(CAT_FEATURES_REG + CAT_FEATURES_CLS + NUM_FEATURES + ["UserId", "Rating", "VisitMode"])
    missing = required - set(enriched.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    model_df = enriched.dropna(subset=["UserId", "Rating", "VisitMode"]).copy().reset_index(drop=True)
    model_df["UserId"] = model_df["UserId"].astype(str)
    for col in set(CAT_FEATURES_REG + CAT_FEATURES_CLS):
        model_df[col] = model_df[col].astype("string").fillna("Unknown").astype(str)
    for col in NUM_FEATURES:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce").fillna(model_df[col].median())

    if n_splits < 2 or not 0.1 <= cv_user_fraction <= 1.0:
        raise ValueError("Use n_splits >= 2 and cv_user_fraction between 0.1 and 1.0.")
    stage_started = time.perf_counter()
    print(f"   Prepared modelling frame: {len(model_df):,} rows / {model_df.UserId.nunique():,} users", flush=True)
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(outer.split(model_df, groups=model_df["UserId"]))
    dev = model_df.iloc[dev_idx].copy().reset_index(drop=True)
    test = model_df.iloc[test_idx].copy().reset_index(drop=True)
    if set(dev.UserId) & set(test.UserId):
        raise AssertionError("Outer user leakage detected.")
    if cv_user_fraction < 1:
        dominant = dev.groupby("UserId")["VisitMode"].agg(lambda x: x.mode().iat[0])
        chosen, _ = train_test_split(dominant.index.to_numpy(), train_size=cv_user_fraction,
                                     random_state=random_state, stratify=dominant.to_numpy())
        cv_data = dev[dev.UserId.isin(set(chosen))].copy().reset_index(drop=True)
    else:
        cv_data = dev.copy()

    groups = cv_data.UserId.astype(str)
    print(f"   User-disjoint outer split and CV frame ready ({time.perf_counter()-stage_started:.1f}s); building folds...", flush=True)
    fold_started = time.perf_counter()
    reg_folds = list(GroupKFold(n_splits=n_splits).split(cv_data, cv_data.Rating, groups))
    # Stratify one row per user by that user's modal visit mode, then map user
    # assignments back to transaction rows. This preserves the group boundary
    # while avoiding expensive row-level StratifiedGroupKFold bookkeeping for
    # 26k+ tiny user groups.
    user_mode = cv_data.groupby("UserId")["VisitMode"].agg(
        lambda values: values.mode().iat[0] if not values.mode().empty else "Unknown"
    )
    user_ids = user_mode.index.to_numpy()
    user_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cls_folds = []
    for user_train_idx, user_valid_idx in user_splitter.split(user_ids, user_mode.to_numpy()):
        train_users = set(user_ids[user_train_idx])
        valid_users = set(user_ids[user_valid_idx])
        row_train = np.flatnonzero(cv_data.UserId.isin(train_users).to_numpy())
        row_valid = np.flatnonzero(cv_data.UserId.isin(valid_users).to_numpy())
        cls_folds.append((row_train, row_valid))
    print(f"   Fold assignments built ({time.perf_counter()-fold_started:.1f}s); checking user boundaries...", flush=True)
    for split_set in (reg_folds, cls_folds):
        for tr, va in split_set:
            if set(groups.iloc[tr]) & set(groups.iloc[va]):
                raise AssertionError("User leakage detected in CV folds.")
    print(f"   Fold leakage checks passed ({time.perf_counter()-fold_started:.1f}s).", flush=True)

    metadata: dict[str, Any] = {
        "outer_split": {
            "method": "GroupShuffleSplit grouped by UserId",
            "development_rows": int(len(dev)), "test_rows": int(len(test)),
            "development_users": int(dev.UserId.nunique()), "test_users": int(test.UserId.nunique()),
            "user_overlap": 0, "test_fraction": test_size,
        },
        "cv": {
            "folds": n_splits, "development_user_fraction": cv_user_fraction,
            "cv_rows": int(len(cv_data)), "cv_users": int(cv_data.UserId.nunique()),
            "validation_rows": int(len(cv_data)), "validation_users": int(cv_data.UserId.nunique()),
            "validation_uses_all_development_users": bool(cv_user_fraction >= 1.0),
            "final_estimators_refit_on_all_development_rows": True,
            "regression": "GroupKFold(UserId)",
            "classification": "StratifiedKFold over one modal VisitMode label per UserId, expanded back to row indices; users remain disjoint.",
            "classification_stratification": "Each visitor is assigned one modal visit-mode stratum for efficient user-level stratification; all of that visitor's transaction rows stay in one fold.",
            "preprocessing": "OneHotEncoder/StandardScaler refit inside each fold; CatBoost uses native categorical columns.",
            "model_selection": "Broad 5-fold tournament, compact finalist tuning on development folds only, one final untouched test evaluation.",
        },
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    all_fold_details: dict[str, list[dict]] = {}
    chosen_estimators: dict[str, Any] = {}
    comparison_frames: dict[str, pd.DataFrame] = {}
    final_tests: dict[str, dict] = {}

    specs = {
        "regression": ["DummyMean", "Ridge", "ElasticNet", "LinearSVR", "RBFSVR", "KNN",
                       "RandomForest", "ExtraTrees", "HistGradientBoosting", "CatBoost", "XGBoost", "LightGBM"],
        "classification": ["DummyMostFrequent", "LogisticRegression", "LinearSVC", "RBFSVC", "KNN",
                            "RandomForest", "ExtraTrees", "HistGradientBoosting", "CatBoost", "XGBoost", "LightGBM"],
    }

    for task in ("regression", "classification"):
        print(f"\n[{task}] Starting {len(specs[task])}-model tournament across {n_splits} grouped folds", flush=True)
        cat_features = CAT_FEATURES_REG if task == "regression" else CAT_FEATURES_CLS
        features = cat_features + NUM_FEATURES
        Xcv = cv_data[features].copy()
        ycv = cv_data["Rating"].astype(float) if task == "regression" else cv_data["VisitMode"].astype(str)
        fold_splits = reg_folds if task == "regression" else cls_folds
        rows = []
        fold_detail = {}
        for name in specs[task]:
            started = time.perf_counter()
            print(f"   Starting candidate: {name}", flush=True)
            try:
                fold_metrics, fit_time = _run_cv_candidate_isolated(name, task, Xcv, ycv, groups,
                                                                       fold_splits, random_state)
                row = _summary_row(name, fold_metrics, fit_time, task)
                rows.append(row)
                fold_detail[name] = fold_metrics
                gc.collect()
                primary = row["RMSE"] if task == "regression" else row["MacroF1"]
                print(f"   {name:22s} {('CV RMSE' if task == 'regression' else 'CV Macro-F1')}={primary:.4f}  ({time.perf_counter()-started:.1f}s)", flush=True)
            except Exception as exc:
                print(f"   {name:22s} FAILED: {type(exc).__name__}: {exc}", flush=True)
                rows.append({"Model": name, "Status": "FAILED", "Error": f"{type(exc).__name__}: {exc}",
                             "CV_Folds": n_splits})
        valid_rows = [r for r in rows if "FoldMetrics" in r]
        if not valid_rows:
            raise RuntimeError(f"No {task} candidate completed cross-validation.")
        # Baselines remain visible but are not tuned.
        ranking = sorted(valid_rows, key=lambda r: (r["RMSE"] if task == "regression" else -r["MacroF1"]))
        finalists = [r["Model"] for r in ranking if not r["Model"].startswith("Dummy")][:2]
        tune_rows = []
        tune_best: dict[str, tuple[float, dict]] = {}
        print(f"[{task}] Tuning finalists: {finalists}", flush=True)
        for name in finalists:
            best_score = np.inf if task == "regression" else -np.inf
            best_params: dict = {}
            for overrides in _tuning_overrides(name, task):
                vals, elapsed = _run_cv_candidate_isolated(name, task, Xcv, ycv, groups,
                                                              fold_splits, random_state, overrides)
                metric = float(np.mean([v["RMSE"] if task == "regression" else v["MacroF1"] for v in vals]))
                tune_rows.append({"Task": task, "Model": name, "Params": json.dumps(overrides),
                                  "CV_PrimaryMetric": metric, "FitTime_Seconds": round(elapsed, 3),
                                  "FoldMetrics": json.dumps(vals)})
                improved = metric < best_score if task == "regression" else metric > best_score
                if improved:
                    best_score, best_params = metric, overrides
                gc.collect()
            tune_best[name] = (best_score, best_params)
            print(f"   tuned {name}: {best_score:.4f} with {best_params}", flush=True)

        # Select from the tuned finalists using the same development CV folds.
        selected_name = None
        selected_score = np.inf if task == "regression" else -np.inf
        selected_params = {}
        for name, (score, params) in tune_best.items():
            improved = score < selected_score if task == "regression" else score > selected_score
            if improved:
                selected_name, selected_score, selected_params = name, score, params
        if selected_name is None:
            selected_name = ranking[0]["Model"]

        comparison = pd.DataFrame(rows)
        comparison["TunedFinalist"] = comparison["Model"].isin(finalists)
        comparison["TunedPrimaryMetric"] = comparison["Model"].map({k: v[0] for k, v in tune_best.items()})
        comparison["TunedBestParams"] = comparison["Model"].map({k: json.dumps(v[1]) for k, v in tune_best.items()})
        if task == "regression":
            comparison = comparison.sort_values("RMSE", na_position="last").reset_index(drop=True)
            Xdev = dev[features].copy(); ydev = dev.Rating.astype(float)
            Xtest = test[features].copy(); ytest = test.Rating.astype(float)
        else:
            comparison = comparison.sort_values("MacroF1", ascending=False, na_position="last").reset_index(drop=True)
            Xdev = dev[features].copy(); ydev = dev.VisitMode.astype(str)
            Xtest = test[features].copy(); ytest = test.VisitMode.astype(str)

        # Fit selected family on development users, assess the independent test once.
        estimator, native_cat = _build_estimator(selected_name, task, random_state, selected_params)
        _fit_model(estimator, native_cat, selected_name, Xdev, ydev, task, cat_features)
        yhat = np.asarray(estimator.predict(Xtest)).reshape(-1)
        if task == "regression":
            final_metrics = {
                "MAE": float(mean_absolute_error(ytest, yhat)),
                "RMSE": float(np.sqrt(mean_squared_error(ytest, yhat))),
                "R2": float(r2_score(ytest, yhat)),
                "rows": int(len(ytest)), "users": int(test.UserId.nunique()),
                "actual_mean": float(ytest.mean()), "prediction_mean": float(np.mean(yhat)),
            }
            predictions = test[["UserId", "AttractionId", "Rating", "VisitMode"]].copy()
            predictions["PredictedRating"] = yhat
            predictions.to_csv(reports_dir / "rating_test_predictions.csv", index=False)
            artifact_name = "rating_regressor.joblib"
        else:
            report = classification_report(ytest, yhat, output_dict=True, zero_division=0)
            final_metrics = {
                "Accuracy": float(accuracy_score(ytest, yhat)),
                "MacroF1": float(f1_score(ytest, yhat, average="macro", zero_division=0)),
                "WeightedF1": float(f1_score(ytest, yhat, average="weighted", zero_division=0)),
                "BalancedAccuracy": float(balanced_accuracy_score(ytest, yhat)),
                "MacroPrecision": float(precision_score(ytest, yhat, average="macro", zero_division=0)),
                "MacroRecall": float(recall_score(ytest, yhat, average="macro", zero_division=0)),
                "rows": int(len(ytest)), "users": int(test.UserId.nunique()),
                "class_distribution": {str(k): int(v) for k, v in ytest.value_counts().items()},
                "class_report": report,
            }
            predictions = test[["UserId", "AttractionId", "VisitMode"]].copy()
            predictions["PredictedVisitMode"] = yhat
            if hasattr(estimator, "predict_proba"):
                try:
                    probs = estimator.predict_proba(Xtest)
                    for idx, label in enumerate(estimator.classes_):
                        predictions[f"Probability_{label}"] = probs[:, idx]
                except Exception:
                    pass
            predictions.to_csv(reports_dir / "visit_mode_test_predictions.csv", index=False)
            pd.DataFrame(report).T.to_csv(reports_dir / "classification_detailed_report.csv")
            artifact_name = "visit_mode_classifier.joblib"

        # Keep the development-only fitted estimator for held-out test interpretation
        # and reproducible feature-importance analysis. These are not the app models.
        development_fit_name = (
            "rating_regressor_development_fit.joblib" if task == "regression"
            else "visit_mode_classifier_development_fit.joblib"
        )
        joblib.dump(estimator, artifacts_dir / development_fit_name, compress=3)

        # Full-data deployment refit is deliberately after the independent test.
        Xall = model_df[features].copy()
        yall = model_df.Rating.astype(float) if task == "regression" else model_df.VisitMode.astype(str)
        deployed, deployed_native_cat = _build_estimator(selected_name, task, random_state, selected_params)
        _fit_model(deployed, deployed_native_cat, selected_name, Xall, yall, task, cat_features)
        joblib.dump(deployed, artifacts_dir / artifact_name, compress=3)
        chosen_estimators[task] = deployed
        final_tests[task] = {"best_model": selected_name, "best_params": selected_params,
                             "selection_cv_metric": float(selected_score), **final_metrics}
        all_fold_details[task] = fold_detail
        comparison_frames[task] = comparison
        comparison.to_csv(reports_dir / f"{task}_model_comparison.csv", index=False)
        pd.DataFrame(tune_rows).to_csv(reports_dir / f"{task}_finalist_tuning.csv", index=False)
        print(f"[{task}] Selected {selected_name}; independent test metrics: {final_metrics}", flush=True)

    metadata["candidate_models"] = specs
    metadata["candidate_failures"] = {
        task: comparison_frames[task].loc[comparison_frames[task].get("Status", pd.Series(index=comparison_frames[task].index, dtype=object)).eq("FAILED"), ["Model", "Error"]].to_dict("records")
        if "Status" in comparison_frames[task].columns else []
        for task in comparison_frames
    }
    metadata["recommendation"] = "See recommendation tournament report; recommendation models have separate interaction-level evaluation."
    result_metrics = {
        "split": metadata["outer_split"], "cross_validation": metadata["cv"],
        "regression": {"best_model": final_tests["regression"]["best_model"],
                       "selection_metric": "lowest finalist-tuned mean grouped CV RMSE",
                       "comparison": comparison_frames["regression"].drop(columns=["FoldMetrics"], errors="ignore").to_dict("records"),
                       "final_test": final_tests["regression"]},
        "classification": {"best_model": final_tests["classification"]["best_model"],
                           "selection_metric": "highest finalist-tuned mean grouped CV Macro F1",
                           "comparison": comparison_frames["classification"].drop(columns=["FoldMetrics"], errors="ignore").to_dict("records"),
                           "final_test": final_tests["classification"]},
        "fold_metrics": all_fold_details,
        "finalist_tuning": {task: pd.read_csv(reports_dir / f"{task}_finalist_tuning.csv").to_dict("records") for task in final_tests},
    }
    (reports_dir / "model_metrics.json").write_text(json.dumps(result_metrics, indent=2, default=str), encoding="utf-8")
    (artifacts_dir / "model_tournament_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {
        "rating_model": chosen_estimators["regression"],
        "visit_mode_model": chosen_estimators["classification"],
        "metrics": result_metrics,
        "regression_comparison": comparison_frames["regression"],
        "classification_comparison": comparison_frames["classification"],
    }
