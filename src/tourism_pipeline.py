from __future__ import annotations
from pathlib import Path
import json
import re
import sqlite3
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, mean_absolute_error,
    mean_squared_error, r2_score
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold, GridSearchCV, cross_validate
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity

TRANSACTION_COLUMNS = [
    "TransactionId", "UserId", "VisitYear", "VisitMonth",
    "VisitMode", "AttractionId", "Rating"
]
USER_COLUMNS = ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"]
ITEM_COLUMNS = [
    "AttractionId", "AttractionCityId", "AttractionTypeId",
    "Attraction", "AttractionAddress"
]
CAT_FEATURES_REG = [
    "Continent", "Region", "Country", "VisitMode",
    "AttractionCategory", "AttractionId", "AttractionCityId"
]
CAT_FEATURES_CLS = [
    "Continent", "Region", "Country",
    "AttractionCategory", "AttractionId", "AttractionCityId"
]
NUM_FEATURES = ["VisitYear", "VisitMonth"]


def find_source_files(project_root: Path) -> dict[str, Path]:
    raw = project_root / "data" / "raw"
    source = raw / "tourism_source"
    additional = raw / "additional_attractions"
    files = {
        "Transaction": source / "Transaction.xlsx",
        "User": source / "User.xlsx",
        "City": source / "City.xlsx",
        "Continent": source / "Continent.xlsx",
        "Region": source / "Region.xlsx",
        "Country": source / "Country.xlsx",
        "Type": source / "Type.xlsx",
        "Mode": source / "Mode.xlsx",
        "Item": source / "Item.xlsx",
    }
    updated_candidates = list(additional.rglob("Updated_Item.xlsx"))
    if updated_candidates:
        files["Updated_Item"] = updated_candidates[0]
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source workbook(s). Extract both supplied ZIP files into "
            "data/raw/tourism_source and data/raw/additional_attractions. Missing: "
            + ", ".join(missing)
        )
    return files


def read_source_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    paths = find_source_files(project_root)
    return {name: pd.read_excel(path) for name, path in paths.items()}


def _as_id(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("Int64").astype("string")


def _clean_label(series: pd.Series) -> pd.Series:
    result = series.astype("string").str.strip()
    return result.replace({"-": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})


def build_attraction_catalogue(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    types = tables["Type"].copy()
    type_map = dict(zip(_as_id(types["AttractionTypeId"]), _clean_label(types["AttractionType"])))

    # Prefer the expanded attraction file. Add any base items that are not present.
    expanded = tables["Updated_Item"].copy()
    base = tables["Item"].copy()
    expanded["AttractionId"] = _as_id(expanded["AttractionId"])
    base["AttractionId"] = _as_id(base["AttractionId"])
    overlap = sorted(set(expanded["AttractionId"].dropna()) & set(base["AttractionId"].dropna()))
    base_only = base[~base["AttractionId"].isin(expanded["AttractionId"])]
    catalogue = pd.concat([expanded, base_only], ignore_index=True)
    catalogue = catalogue.drop_duplicates(subset=["AttractionId"], keep="first").copy()

    raw_type = catalogue["AttractionTypeId"].astype("string").str.strip()
    numeric_type = pd.to_numeric(raw_type, errors="coerce").astype("Int64").astype("string")
    mapped_numeric = numeric_type.map(type_map)
    category_text = raw_type.copy()
    category_text = category_text.str.replace(r"\.0$", "", regex=True)
    category_text = category_text.where(mapped_numeric.isna(), mapped_numeric)
    category_text = category_text.str.strip()
    aliases = {
        "Beach": "Beaches",
        "Market": "Markets",
        "Museum": "Museums",
        "Temple": "Religious Sites",
        "Park": "Parks",
    }
    category_text = category_text.replace(aliases)
    category_text = category_text.fillna("Unknown")

    catalogue["AttractionId"] = _as_id(catalogue["AttractionId"])
    catalogue["AttractionCityId"] = _as_id(catalogue["AttractionCityId"]).fillna("Unknown")
    catalogue["AttractionTypeIdRaw"] = raw_type
    catalogue["AttractionCategory"] = category_text
    catalogue["Attraction"] = _clean_label(catalogue["Attraction"]).fillna("Unnamed attraction")
    catalogue["AttractionAddress"] = _clean_label(catalogue["AttractionAddress"]).fillna("Address not supplied")
    catalogue = catalogue[
        ["AttractionId", "AttractionCityId", "AttractionTypeIdRaw",
         "AttractionCategory", "Attraction", "AttractionAddress"]
    ].sort_values("AttractionId").reset_index(drop=True)

    info = {
        "base_catalogue_rows": int(len(base)),
        "expanded_catalogue_rows": int(len(expanded)),
        "overlapping_attraction_ids": int(len(overlap)),
        "base_only_rows_added": int(len(base_only)),
        "final_catalogue_rows": int(len(catalogue)),
        "transaction_attractions_present": None,
        "type_format_note": "Numeric type ids use Type.xlsx; text labels are normalized and retained."
    }
    return catalogue, info


def prepare_tourism_data(
    project_root: Path,
    tables: dict[str, pd.DataFrame] | None = None,
):
    """Clean and join source tables, optionally reusing tables loaded by a notebook.

    Passing ``tables`` lets the analysis notebook inspect raw workbooks first and
    then run the exact same cleaning logic without reading the Excel files twice.
    """
    tables = read_source_tables(project_root) if tables is None else tables
    tx = tables["Transaction"].copy()
    users = tables["User"].copy()
    cities = tables["City"].copy()
    continents = tables["Continent"].copy()
    regions = tables["Region"].copy()
    countries = tables["Country"].copy()
    modes = tables["Mode"].copy()

    audit: dict[str, Any] = {
        "source_rows": {name: int(len(df)) for name, df in tables.items()},
        "exact_duplicate_rows": {name: int(df.duplicated().sum()) for name, df in tables.items()},
    }

    # Normalize transaction IDs, numeric fields, target values and month range.
    for col in ["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitMode", "AttractionId"]:
        tx[col] = pd.to_numeric(tx[col], errors="coerce").astype("Int64")
    tx["Rating"] = pd.to_numeric(tx["Rating"], errors="coerce")

    before = len(tx)
    tx = tx.dropna(subset=TRANSACTION_COLUMNS)
    tx = tx[tx["VisitMonth"].between(1, 12)]
    tx = tx[tx["Rating"].between(1, 5)]
    tx = tx[tx["VisitYear"].between(1900, 2100)]
    tx = tx.drop_duplicates(subset=["TransactionId"])
    tx = tx.drop_duplicates(subset=TRANSACTION_COLUMNS)
    tx = tx.copy()
    audit["transaction_rows_removed"] = int(before - len(tx))
    audit["transactions_after_cleaning"] = int(len(tx))
    audit["repeated_user_attraction_period_mode_rows"] = int(
        tx.duplicated(["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode"], keep=False).sum()
    )

    # Normalize lookup tables. ID 0 and '-' are source placeholders, not real geography/modes.
    for df, id_col, label_cols in [
        (users, "UserId", []),
        (cities, "CityId", ["CityName"]),
        (continents, "ContinentId", ["Continent"]),
        (regions, "RegionId", ["Region"]),
        (countries, "CountryId", ["Country"]),
        (modes, "VisitModeId", ["VisitMode"]),
    ]:
        df[id_col] = _as_id(df[id_col])
        for label_col in label_cols:
            df[label_col] = _clean_label(df[label_col]).fillna("Unknown")

    for col in ["ContinentId", "RegionId", "CountryId", "CityId"]:
        users[col] = _as_id(users[col])
    for col in ["CityId", "CountryId"]:
        cities[col] = _as_id(cities[col])
    continents["ContinentId"] = _as_id(continents["ContinentId"])
    regions["RegionId"] = _as_id(regions["RegionId"])
    regions["ContinentId"] = _as_id(regions["ContinentId"])
    countries["CountryId"] = _as_id(countries["CountryId"])
    countries["RegionId"] = _as_id(countries["RegionId"])
    modes["VisitModeId"] = _as_id(modes["VisitModeId"])

    # Join city by CityId only. The source key-consistency audit found user-country/city key disagreements where city-table CountryId
    # disagrees with User.xlsx CountryId; both source keys are retained and audited.
    user_geo = users.merge(
        continents[["ContinentId", "Continent"]], on="ContinentId", how="left", validate="many_to_one"
    )
    user_geo = user_geo.merge(
        regions[["RegionId", "Region"]], on="RegionId", how="left", validate="many_to_one"
    )
    user_geo = user_geo.merge(
        countries[["CountryId", "Country"]], on="CountryId", how="left", validate="many_to_one"
    )
    city_lookup = cities[["CityId", "CityName", "CountryId"]].rename(
        columns={"CountryId": "CityDimensionCountryId"}
    )
    user_geo = user_geo.merge(city_lookup, on="CityId", how="left", validate="many_to_one")
    for col in ["Continent", "Region", "Country", "CityName"]:
        user_geo[col] = _clean_label(user_geo[col]).fillna("Unknown")
    audit["user_city_country_key_mismatches"] = int(
        (user_geo["CountryId"].notna()
         & user_geo["CityDimensionCountryId"].notna()
         & (user_geo["CountryId"] != user_geo["CityDimensionCountryId"])).sum()
    )
    country_region_map = countries.set_index("CountryId")["RegionId"]
    expected_region = user_geo["CountryId"].map(country_region_map)
    audit["user_country_region_key_mismatches"] = int(
        (expected_region.notna() & user_geo["RegionId"].notna()
         & (expected_region != user_geo["RegionId"])).sum()
    )
    region_continent_map = regions.set_index("RegionId")["ContinentId"]
    expected_continent = user_geo["RegionId"].map(region_continent_map)
    audit["user_region_continent_key_mismatches"] = int(
        (expected_continent.notna() & user_geo["ContinentId"].notna()
         & (expected_continent != user_geo["ContinentId"])).sum()
    )
    audit["users_with_missing_city_id"] = int(users["CityId"].isna().sum())

    catalogue, catalogue_info = build_attraction_catalogue(tables)
    audit["catalogue"] = catalogue_info
    tx["UserId"] = _as_id(tx["UserId"])
    tx["AttractionId"] = _as_id(tx["AttractionId"])
    tx["VisitMode"] = _as_id(tx["VisitMode"])
    tx["TransactionId"] = _as_id(tx["TransactionId"])
    tx["VisitYear"] = pd.to_numeric(tx["VisitYear"], errors="coerce").astype(int)
    tx["VisitMonth"] = pd.to_numeric(tx["VisitMonth"], errors="coerce").astype(int)

    # Resolve numeric VisitMode foreign key to the readable class label.
    tx = tx.rename(columns={"VisitMode": "VisitModeId"})
    tx = tx.merge(
        modes[["VisitModeId", "VisitMode"]],
        on="VisitModeId",
        how="left",
        validate="many_to_one"
    )
    tx["VisitMode"] = _clean_label(tx["VisitMode"]).fillna("Unknown")

    enriched = tx.merge(user_geo[
        ["UserId", "Continent", "Region", "Country", "CityName",
         "ContinentId", "RegionId", "CountryId", "CityId"]
    ], on="UserId", how="left", validate="many_to_one")

    enriched = enriched.merge(
        catalogue[["AttractionId", "AttractionCityId", "AttractionCategory", "Attraction", "AttractionAddress"]],
        on="AttractionId", how="left", validate="many_to_one"
    )
    for col in ["Continent", "Region", "Country", "CityName", "AttractionCategory",
                "Attraction", "AttractionAddress", "AttractionCityId"]:
        enriched[col] = enriched[col].fillna("Unknown")
    enriched["AttractionId"] = enriched["AttractionId"].astype("string")
    enriched["AttractionCityId"] = enriched["AttractionCityId"].astype("string")
    enriched["VisitMode"] = enriched["VisitMode"].astype("string")

    tx_attractions = set(enriched["AttractionId"].dropna().astype(str))
    catalogue_ids = set(catalogue["AttractionId"].dropna().astype(str))
    audit["catalogue"]["transaction_attractions_present"] = int(len(tx_attractions & catalogue_ids))
    audit["transaction_attraction_ids"] = int(len(tx_attractions))
    audit["transaction_rows_missing_user_geo"] = int(enriched["Country"].eq("Unknown").sum())
    audit["transaction_rows_missing_attraction"] = int(enriched["Attraction"].eq("Unknown").sum())
    audit["ratings_outside_1_5_after_cleaning"] = int((~enriched["Rating"].between(1, 5)).sum())

    # Keep useful, normalized columns only.
    enriched = enriched[[
        "TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitMode",
        "AttractionId", "Rating", "Continent", "Region", "Country", "CityName",
        "ContinentId", "RegionId", "CountryId", "CityId",
        "AttractionCityId", "AttractionCategory", "Attraction", "AttractionAddress"
    ]].copy()

    return {
        "tables": tables,
        "transactions": tx,
        "users": user_geo,
        "catalogue": catalogue,
        "enriched": enriched,
        "audit": audit,
    }


def _make_preprocessor(cat_features: list[str], num_features: list[str]) -> ColumnTransformer:
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=25,
        sparse_output=True,
        dtype=np.float32
    )
    numerical = StandardScaler()
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical, cat_features),
            ("numerical", numerical, num_features),
        ],
        remainder="drop",
        sparse_threshold=0.3
    )


def train_predictive_models(
    enriched: pd.DataFrame,
    artifacts_dir: Path,
    reports_dir: Path,
    *,
    n_splits: int = 5,
    test_size: float = 0.20,
    random_state: int = 42,
    cv_user_fraction: float = 1.0,
):
    """Train and validate interpretable predictive baselines and ML pipelines.

    A user-disjoint outer holdout is reserved before model development. Model
    comparison and hyperparameter searches use GroupKFold / StratifiedGroupKFold
    on the development users only. All preprocessing lives inside each sklearn
    Pipeline and therefore is fitted independently within every CV fold.
    """
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score, classification_report, f1_score, mean_absolute_error,
        mean_squared_error, precision_score, recall_score, r2_score, make_scorer
    )
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline

    model_df = enriched.dropna(subset=["UserId", "Rating", "VisitMode"]).copy().reset_index(drop=True)
    model_df["UserId"] = model_df["UserId"].astype(str)
    if model_df["UserId"].nunique() < n_splits + 1:
        raise ValueError("Not enough unique users for the requested group-aware validation.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0.1 <= cv_user_fraction <= 1.0:
        raise ValueError("cv_user_fraction must be between 0.1 and 1.0.")

    # Outer holdout: no visitor appears in both development and final test data.
    outer_splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(outer_splitter.split(model_df, groups=model_df["UserId"]))
    train_df = model_df.iloc[train_idx].copy()
    test_df = model_df.iloc[test_idx].copy()
    development_groups = set(train_df["UserId"].astype(str))
    test_groups = set(test_df["UserId"].astype(str))
    if development_groups.intersection(test_groups):
        raise AssertionError("User leakage detected between development and final test sets.")

    # Default is 100% of the development users. A smaller deterministic,
    # mode-stratified fraction remains available for resource-constrained reruns.
    if cv_user_fraction >= 1.0:
        cv_df = train_df.copy()
    else:
        dominant_mode = train_df.groupby("UserId")["VisitMode"].agg(
            lambda values: values.mode().iat[0] if not values.mode().empty else "Unknown"
        )
        cv_user_ids, _ = train_test_split(
            dominant_mode.index.to_numpy(),
            train_size=cv_user_fraction,
            random_state=random_state,
            stratify=dominant_mode.to_numpy(),
        )
        cv_user_ids = set(map(str, cv_user_ids))
        cv_df = train_df[train_df["UserId"].isin(cv_user_ids)].copy()

    cv_groups = cv_df["UserId"].astype(str)
    if cv_groups.nunique() < n_splits:
        raise ValueError("CV user sample is too small for the requested number of folds.")

    # Check that every grouped CV fold keeps user IDs separate.
    reg_cv = GroupKFold(n_splits=n_splits)
    cls_cv = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    reg_folds = list(reg_cv.split(cv_df, cv_df["Rating"], groups=cv_groups))
    cls_folds = list(cls_cv.split(cv_df, cv_df["VisitMode"], groups=cv_groups))
    for fold_train, fold_valid in reg_folds + cls_folds:
        train_users = set(cv_groups.iloc[fold_train])
        valid_users = set(cv_groups.iloc[fold_valid])
        if train_users.intersection(valid_users):
            raise AssertionError("User leakage detected inside a CV fold.")

    metrics: dict[str, Any] = {
        "split": {
            "method": "GroupShuffleSplit by UserId; final test users are disjoint",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_users": int(train_df["UserId"].nunique()),
            "test_users": int(test_df["UserId"].nunique()),
            "user_overlap": 0,
            "test_size": float(test_size),
            "random_state": int(random_state),
        },
        "cross_validation": {
            "folds": int(n_splits),
            "validation_user_fraction_of_development": float(cv_user_fraction),
            "validation_rows": int(len(cv_df)),
            "validation_users": int(cv_df["UserId"].nunique()),
            "validation_uses_all_development_users": bool(cv_user_fraction >= 1.0),
            "final_estimators_refit_on_all_development_rows": True,
            "regression": "GroupKFold grouped by UserId",
            "classification": "StratifiedGroupKFold grouped by UserId",
            "preprocessing": "OneHotEncoder and StandardScaler fitted inside each Pipeline fold",
            "model_selection": "Hyperparameters selected on development CV only; final test evaluated once",
        },
    }

    def _search_row(model_name: str, search, metric_names: list[str]) -> dict:
        idx = int(search.best_index_)
        row = {
            "Model": model_name,
            "BestParams": json.dumps(search.best_params_, sort_keys=True, default=str),
            "CV_FitTime_Seconds": float(search.cv_results_["mean_fit_time"][idx]),
            "CV_ScoreTime_Seconds": float(search.cv_results_["mean_score_time"][idx]),
            "CV_Folds": int(n_splits),
        }
        for metric_name in metric_names:
            mean_value = float(search.cv_results_[f"mean_test_{metric_name}"][idx])
            # sklearn's neg_* scorers are sign-flipped for maximization; report
            # MAE/RMSE back in ordinary positive units for readable tables.
            if metric_name in {"MAE", "RMSE"}:
                mean_value = -mean_value
            row[metric_name] = mean_value
            row[f"{metric_name}_Std"] = float(search.cv_results_[f"std_test_{metric_name}"][idx])
        return row

    def _run_search(
        estimator: Pipeline,
        param_grid: dict,
        X: pd.DataFrame,
        y: pd.Series,
        cv,
        scoring: dict,
        groups: pd.Series,
        refit_metric: str,
    ):
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=scoring,
            refit=refit_metric,
            cv=cv,
            n_jobs=1,
            pre_dispatch=1,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X, y, groups=groups)
        return search

    # ------------------------------------------------------------------
    # Regression: estimate the 1–5 rating. VisitMode is available for a
    # planned visit per the project brief. UserId is grouping-only, not a feature.
    # ------------------------------------------------------------------
    Xr_train = train_df[CAT_FEATURES_REG + NUM_FEATURES]
    Xr_test = test_df[CAT_FEATURES_REG + NUM_FEATURES]
    Xr_cv = cv_df[CAT_FEATURES_REG + NUM_FEATURES]
    yr_train = train_df["Rating"].astype(float)
    yr_test = test_df["Rating"].astype(float)
    yr_cv = cv_df["Rating"].astype(float)
    reg_scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    reg_candidates: dict[str, Pipeline] = {}
    reg_rows: list[dict] = []

    print("   [regression CV] Evaluating mean baseline", flush=True)
    dummy_reg = DummyRegressor(strategy="mean")
    reg_candidates["DummyMean"] = Pipeline([("model", dummy_reg)])
    from sklearn.model_selection import cross_validate
    dummy_scores = cross_validate(
        dummy_reg, Xr_cv, yr_cv, groups=cv_groups, cv=reg_cv,
        scoring=reg_scoring, n_jobs=1, return_train_score=False
    )
    reg_rows.append({
        "Model": "DummyMean",
        "MAE": float(-np.mean(dummy_scores["test_MAE"])),
        "MAE_Std": float(np.std(-dummy_scores["test_MAE"], ddof=1)),
        "RMSE": float(-np.mean(dummy_scores["test_RMSE"])),
        "RMSE_Std": float(np.std(-dummy_scores["test_RMSE"], ddof=1)),
        "R2": float(np.mean(dummy_scores["test_R2"])),
        "R2_Std": float(np.std(dummy_scores["test_R2"], ddof=1)),
        "BestParams": "{}",
        "CV_Folds": int(n_splits),
    })

    print(f"   [regression CV] Tuning Ridge with {n_splits}-fold GroupKFold", flush=True)
    ridge_pipeline = Pipeline([
        ("preprocessor", _make_preprocessor(CAT_FEATURES_REG, NUM_FEATURES)),
        ("model", Ridge(solver="lsqr")),
    ])
    ridge_search = _run_search(
        ridge_pipeline,
        {"model__alpha": [0.5, 2.0, 8.0, 20.0]},
        Xr_cv, yr_cv, reg_cv, reg_scoring, cv_groups, "RMSE"
    )
    reg_candidates["Ridge"] = ridge_search.best_estimator_
    reg_rows.append(_search_row("Ridge", ridge_search, ["MAE", "RMSE", "R2"]))

    print(f"   [regression CV] Validating RandomForest with {n_splits}-fold GroupKFold", flush=True)
    rf_reg_pipeline = Pipeline([
        ("preprocessor", _make_preprocessor(CAT_FEATURES_REG, NUM_FEATURES)),
        ("model", RandomForestRegressor(
            n_estimators=16, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", n_jobs=1, random_state=random_state
        )),
    ])
    rf_reg_scores = cross_validate(
        rf_reg_pipeline, Xr_cv, yr_cv, groups=cv_groups, cv=reg_cv,
        scoring=reg_scoring, n_jobs=1, return_train_score=False
    )
    reg_candidates["RandomForest"] = rf_reg_pipeline
    reg_rows.append({
        "Model": "RandomForest",
        "MAE": float(-np.mean(rf_reg_scores["test_MAE"])),
        "MAE_Std": float(np.std(-rf_reg_scores["test_MAE"], ddof=1)),
        "RMSE": float(-np.mean(rf_reg_scores["test_RMSE"])),
        "RMSE_Std": float(np.std(-rf_reg_scores["test_RMSE"], ddof=1)),
        "R2": float(np.mean(rf_reg_scores["test_R2"])),
        "R2_Std": float(np.std(rf_reg_scores["test_R2"], ddof=1)),
        "BestParams": json.dumps(rf_reg_pipeline.get_params(deep=True)["model"].get_params(), sort_keys=True, default=str),
        "CV_Folds": int(n_splits),
    })

    reg_results = pd.DataFrame(reg_rows).sort_values(
        ["RMSE", "MAE"], ascending=[True, True]
    ).reset_index(drop=True)
    best_reg_name = str(reg_results.iloc[0]["Model"])
    # Clone and refit the CV-selected configuration on every development row.
    best_reg = clone(reg_candidates[best_reg_name]).fit(Xr_train, yr_train)
    best_reg_pred = np.asarray(best_reg.predict(Xr_test), dtype=float)
    reg_test_metrics = {
        "MAE": float(mean_absolute_error(yr_test, best_reg_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(yr_test, best_reg_pred))),
        "R2": float(r2_score(yr_test, best_reg_pred)),
        "actual_mean": float(yr_test.mean()),
        "prediction_mean": float(np.mean(best_reg_pred)),
        "rows": int(len(yr_test)),
        "users": int(test_df["UserId"].nunique()),
    }
    metrics["regression"] = {
        "best_model": best_reg_name,
        "selection_metric": "lowest mean 5-fold CV RMSE",
        "comparison": reg_results.to_dict(orient="records"),
        "final_test": reg_test_metrics,
    }

    # ------------------------------------------------------------------
    # Classification: predict VisitMode. Rating is excluded because it is
    # only known after the visit. Macro F1 is the primary selection metric.
    # ------------------------------------------------------------------
    Xc_train = train_df[CAT_FEATURES_CLS + NUM_FEATURES]
    Xc_test = test_df[CAT_FEATURES_CLS + NUM_FEATURES]
    Xc_cv = cv_df[CAT_FEATURES_CLS + NUM_FEATURES]
    yc_train = train_df["VisitMode"].astype(str)
    yc_test = test_df["VisitMode"].astype(str)
    yc_cv = cv_df["VisitMode"].astype(str)
    # Accuracy, macro F1 and weighted F1 are computed on each fold. Precision
    # and recall are reported in the final untouched test classification report.
    cls_scoring = {
        "Accuracy": "accuracy",
        "MacroF1": "f1_macro",
        "WeightedF1": "f1_weighted",
    }
    cls_candidates: dict[str, Pipeline] = {}
    cls_rows: list[dict] = []

    print("   [classification CV] Evaluating majority-class baseline", flush=True)
    dummy_clf = DummyClassifier(strategy="most_frequent")
    cls_candidates["DummyMostFrequent"] = Pipeline([("model", dummy_clf)])
    dummy_scores = cross_validate(
        dummy_clf, Xc_cv, yc_cv, groups=cv_groups, cv=cls_cv,
        scoring=cls_scoring, n_jobs=1, return_train_score=False
    )
    cls_rows.append({
        "Model": "DummyMostFrequent",
        "Accuracy": float(np.mean(dummy_scores["test_Accuracy"])),
        "Accuracy_Std": float(np.std(dummy_scores["test_Accuracy"], ddof=1)),
        "MacroF1": float(np.mean(dummy_scores["test_MacroF1"])),
        "MacroF1_Std": float(np.std(dummy_scores["test_MacroF1"], ddof=1)),
        "WeightedF1": float(np.mean(dummy_scores["test_WeightedF1"])),
        "WeightedF1_Std": float(np.std(dummy_scores["test_WeightedF1"], ddof=1)),
        "BestParams": "{}",
        "CV_Folds": int(n_splits),
    })

    print(f"   [classification CV] Validating LogisticRegression (one-vs-rest) with {n_splits}-fold StratifiedGroupKFold", flush=True)
    logistic_pipeline = Pipeline([
        ("preprocessor", _make_preprocessor(CAT_FEATURES_CLS, NUM_FEATURES)),
        ("model", OneVsRestClassifier(LogisticRegression(
            solver="liblinear", class_weight="balanced",
            max_iter=500, tol=1e-4, C=1.0, random_state=random_state
        ))),
    ])
    logistic_scores = cross_validate(
        logistic_pipeline, Xc_cv, yc_cv, groups=cv_groups, cv=cls_cv,
        scoring=cls_scoring, n_jobs=1, return_train_score=False
    )
    cls_candidates["LogisticRegression"] = logistic_pipeline
    cls_rows.append({
        "Model": "LogisticRegression",
        "Accuracy": float(np.mean(logistic_scores["test_Accuracy"])),
        "Accuracy_Std": float(np.std(logistic_scores["test_Accuracy"], ddof=1)),
        "MacroF1": float(np.mean(logistic_scores["test_MacroF1"])),
        "MacroF1_Std": float(np.std(logistic_scores["test_MacroF1"], ddof=1)),
        "WeightedF1": float(np.mean(logistic_scores["test_WeightedF1"])),
        "WeightedF1_Std": float(np.std(logistic_scores["test_WeightedF1"], ddof=1)),
        "BestParams": json.dumps(logistic_pipeline.get_params(deep=True)["model"].get_params(), sort_keys=True, default=str),
        "CV_Folds": int(n_splits),
    })

    print(f"   [classification CV] Validating RandomForest with {n_splits}-fold StratifiedGroupKFold", flush=True)
    rf_cls_pipeline = Pipeline([
        ("preprocessor", _make_preprocessor(CAT_FEATURES_CLS, NUM_FEATURES)),
        ("model", RandomForestClassifier(
            n_estimators=16, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=1, random_state=random_state
        )),
    ])
    rf_cls_scores = cross_validate(
        rf_cls_pipeline, Xc_cv, yc_cv, groups=cv_groups, cv=cls_cv,
        scoring=cls_scoring, n_jobs=1, return_train_score=False
    )
    cls_candidates["RandomForest"] = rf_cls_pipeline
    cls_rows.append({
        "Model": "RandomForest",
        "Accuracy": float(np.mean(rf_cls_scores["test_Accuracy"])),
        "Accuracy_Std": float(np.std(rf_cls_scores["test_Accuracy"], ddof=1)),
        "MacroF1": float(np.mean(rf_cls_scores["test_MacroF1"])),
        "MacroF1_Std": float(np.std(rf_cls_scores["test_MacroF1"], ddof=1)),
        "WeightedF1": float(np.mean(rf_cls_scores["test_WeightedF1"])),
        "WeightedF1_Std": float(np.std(rf_cls_scores["test_WeightedF1"], ddof=1)),
        "BestParams": json.dumps(rf_cls_pipeline.get_params(deep=True)["model"].get_params(), sort_keys=True, default=str),
        "CV_Folds": int(n_splits),
    })

    cls_results = pd.DataFrame(cls_rows).sort_values(
        ["MacroF1", "WeightedF1"], ascending=[False, False]
    ).reset_index(drop=True)
    best_clf_name = str(cls_results.iloc[0]["Model"])
    # Refit the CV-selected configuration on every development row for honest holdout test.
    best_clf = clone(cls_candidates[best_clf_name]).fit(Xc_train, yc_train)
    best_clf_pred = best_clf.predict(Xc_test)
    best_clf_prob = best_clf.predict_proba(Xc_test) if hasattr(best_clf, "predict_proba") else None
    class_report = classification_report(
        yc_test, best_clf_pred, output_dict=True, zero_division=0
    )
    cls_test_metrics = {
        "Accuracy": float(accuracy_score(yc_test, best_clf_pred)),
        "MacroF1": float(f1_score(yc_test, best_clf_pred, average="macro", zero_division=0)),
        "WeightedF1": float(f1_score(yc_test, best_clf_pred, average="weighted", zero_division=0)),
        "MacroPrecision": float(precision_score(yc_test, best_clf_pred, average="macro", zero_division=0)),
        "MacroRecall": float(recall_score(yc_test, best_clf_pred, average="macro", zero_division=0)),
        "rows": int(len(yc_test)),
        "users": int(test_df["UserId"].nunique()),
        "class_distribution": {str(k): int(v) for k, v in yc_test.value_counts().items()},
        "class_report": class_report,
    }
    metrics["classification"] = {
        "best_model": best_clf_name,
        "selection_metric": "highest mean 5-fold StratifiedGroupKFold Macro F1",
        "comparison": cls_results.to_dict(orient="records"),
        "final_test": cls_test_metrics,
        "class_report": class_report,
        "test_class_distribution": {str(k): int(v) for k, v in yc_test.value_counts().items()},
    }

    # Record one final user-disjoint test result before full-data deployment refit.
    deployed_reg = clone(best_reg).fit(
        model_df[CAT_FEATURES_REG + NUM_FEATURES], model_df["Rating"].astype(float)
    )
    deployed_clf = clone(best_clf).fit(
        model_df[CAT_FEATURES_CLS + NUM_FEATURES], model_df["VisitMode"].astype(str)
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed_reg, artifacts_dir / "rating_regressor.joblib", compress=3)
    joblib.dump(deployed_clf, artifacts_dir / "visit_mode_classifier.joblib", compress=3)
    reg_results.to_csv(reports_dir / "regression_model_comparison.csv", index=False)
    cls_results.to_csv(reports_dir / "classification_model_comparison.csv", index=False)
    (reports_dir / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    pd.DataFrame(class_report).T.to_csv(
        reports_dir / "classification_detailed_report.csv"
    )

    reg_test_output = test_df[["UserId", "AttractionId", "Rating", "VisitMode"]].copy()
    reg_test_output["PredictedRating"] = best_reg_pred
    reg_test_output.to_csv(reports_dir / "rating_test_predictions.csv", index=False)

    cls_test_output = test_df[["UserId", "AttractionId", "VisitMode"]].copy()
    cls_test_output["PredictedVisitMode"] = best_clf_pred
    if best_clf_prob is not None:
        for col_idx, class_name in enumerate(best_clf.classes_):
            cls_test_output[f"Probability_{class_name}"] = best_clf_prob[:, col_idx]
    cls_test_output.to_csv(reports_dir / "visit_mode_test_predictions.csv", index=False)

    return {
        "rating_model": deployed_reg,
        "visit_mode_model": deployed_clf,
        "rating_model_test_split_fit": best_reg,
        "visit_mode_model_test_split_fit": best_clf,
        "metrics": metrics,
        "regression_comparison": reg_results,
        "classification_comparison": cls_results,
        "regression_test": reg_test_output,
        "classification_test": cls_test_output,
        "test_users": sorted(test_df["UserId"].unique().tolist()),
    }
def build_recommendation_assets(enriched: pd.DataFrame, catalogue: pd.DataFrame):
    """Build content, collaborative and popularity assets from supplied interactions.

    Interactions are first aggregated to one mean rating per user-attraction pair so
    repeat visits by one visitor do not inflate item popularity or duplicate profile rows.
    """
    catalog = catalogue.reset_index(drop=True).copy()
    text = (
        "category " + catalog["AttractionCategory"].astype(str) + " "
        + "category " + catalog["AttractionCategory"].astype(str) + " "
        + catalog["Attraction"].astype(str) + " "
        + catalog["AttractionAddress"].astype(str)
    )
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        min_df=1, max_features=30000, sublinear_tf=True
    )
    content_matrix = vectorizer.fit_transform(text)

    interactions = enriched[["UserId", "AttractionId", "Rating"]].copy()
    interactions["UserId"] = interactions["UserId"].astype(str)
    interactions["AttractionId"] = interactions["AttractionId"].astype(str)
    interactions["Rating"] = pd.to_numeric(interactions["Rating"], errors="coerce")
    interactions = interactions.dropna(subset=["UserId", "AttractionId", "Rating"])
    user_item_interactions = interactions.groupby(
        ["UserId", "AttractionId"], as_index=False
    ).agg(Rating=("Rating", "mean"))

    user_item = user_item_interactions.pivot_table(
        index="UserId", columns="AttractionId", values="Rating",
        aggfunc="mean", fill_value=0
    )
    observed_item_ids = user_item.columns.astype(str).tolist()
    item_similarity = cosine_similarity(user_item.T.values)
    np.fill_diagonal(item_similarity, 0.0)
    item_similarity = np.clip(item_similarity, 0, 1)

    # Latent models are fitted on available interaction history for deployment.
    from sklearn.decomposition import NMF, TruncatedSVD
    n_users, n_items = user_item.shape
    n_components = max(2, min(10, n_items - 1, n_users - 1)) if n_items > 2 and n_users > 1 else 0
    svd_item_factors = np.zeros((n_items, 0), dtype=np.float32)
    nmf_item_factors = np.zeros((n_items, 0), dtype=np.float32)
    if n_components >= 2:
        factor_matrix = user_item.to_numpy(dtype=np.float32)
        svd = TruncatedSVD(n_components=n_components, n_iter=7, random_state=42)
        svd.fit(factor_matrix)
        svd_item_factors = (svd.components_.T * svd.singular_values_[None, :]).astype(np.float32)
        nmf = NMF(n_components=n_components, init="nndsvda", max_iter=120, random_state=42, tol=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nmf.fit(factor_matrix)
        nmf_item_factors = nmf.components_.T.astype(np.float32)

    popularity = user_item_interactions.groupby("AttractionId").agg(
        InteractionCount=("Rating", "count"),
        AverageRating=("Rating", "mean"),
        UniqueUsers=("UserId", "nunique")
    ).reset_index()
    max_count = max(int(popularity["InteractionCount"].max()), 1)
    popularity["PopularityScore"] = (
        (popularity["AverageRating"] / 5.0)
        * np.log1p(popularity["InteractionCount"])
        / np.log1p(max_count)
    )
    popularity_map = dict(zip(popularity["AttractionId"].astype(str), popularity["PopularityScore"]))
    popularity_count = dict(zip(popularity["AttractionId"].astype(str), popularity["InteractionCount"]))
    popularity_rating = dict(zip(popularity["AttractionId"].astype(str), popularity["AverageRating"]))

    user_item_enriched = user_item_interactions.merge(
        enriched[["UserId", "Continent", "Country", "VisitMode", "AttractionId", "AttractionCategory"]]
        .drop_duplicates(["UserId", "AttractionId"]),
        on=["UserId", "AttractionId"], how="left"
    )
    cohort = user_item_enriched.groupby(
        ["Continent", "Country", "VisitMode", "AttractionId", "AttractionCategory"],
        dropna=False
    ).agg(
        MeanRating=("Rating", "mean"),
        Interactions=("Rating", "count"),
        Users=("UserId", "nunique")
    ).reset_index()

    return {
        "vectorizer": vectorizer,
        "content_matrix": content_matrix,
        "user_item": user_item,
        "observed_item_ids": observed_item_ids,
        "item_similarity": item_similarity,
        "svd_item_factors": svd_item_factors,
        "nmf_item_factors": nmf_item_factors,
        "selected_method": "Hybrid",
        "popularity": popularity,
        "popularity_map": popularity_map,
        "popularity_count": popularity_count,
        "popularity_rating": popularity_rating,
        "cohort": cohort,
        "interaction_unit": "unique user-attraction pairs with mean rating",
    }


def recommend_attractions(
    *,
    catalogue: pd.DataFrame,
    assets: dict,
    history: pd.DataFrame | None = None,
    preferred_category: str | None = None,
    top_n: int = 5,
    exclude_seen: bool = True
) -> pd.DataFrame:
    catalog = catalogue.reset_index(drop=True).copy()
    matrix = assets["content_matrix"]
    vectorizer = assets["vectorizer"]
    history = pd.DataFrame() if history is None else history.copy()
    if not history.empty:
        history = history[["AttractionId", "Rating"]].copy()
        history["AttractionId"] = history["AttractionId"].astype(str)
        history["Rating"] = pd.to_numeric(history["Rating"], errors="coerce")
        history = history.dropna(subset=["AttractionId", "Rating"]).groupby(
            "AttractionId", as_index=False
        ).agg(Rating=("Rating", "mean"))

    # A profile is constructed from positively rated attractions. If none are positive,
    # use all observed attractions with rating weights.
    profile_rows = history[history["Rating"] >= 4].copy() if not history.empty else history
    if profile_rows.empty and not history.empty:
        profile_rows = history.copy()

    if not profile_rows.empty:
        profile_rows["AttractionId"] = profile_rows["AttractionId"].astype(str)
        profile_rows = profile_rows[profile_rows["AttractionId"].isin(catalog["AttractionId"].astype(str))]
        ids = profile_rows["AttractionId"].tolist()
        weights = np.maximum(profile_rows["Rating"].astype(float).to_numpy(), 1.0)
        row_indices = catalog.index[catalog["AttractionId"].astype(str).isin(ids)].tolist()
        # Aggregate duplicate history rows by the corresponding catalogue item.
        id_to_idx = {str(aid): i for i, aid in enumerate(catalog["AttractionId"].astype(str))}
        selected_indices = np.array([id_to_idx[x] for x in ids], dtype=int)
        profile = matrix[selected_indices].multiply(weights[:, None]).sum(axis=0)
        profile = np.asarray(profile)
        content_scores = cosine_similarity(profile, matrix).ravel() if np.linalg.norm(profile) > 0 else np.zeros(len(catalog))
    elif preferred_category:
        query = vectorizer.transform([f"category {preferred_category} category {preferred_category}"])
        content_scores = cosine_similarity(query, matrix).ravel()
    else:
        # Cold-start fallback: popularity and category breadth.
        query = vectorizer.transform(["popular tourism attraction travel site"])
        content_scores = cosine_similarity(query, matrix).ravel()

    # Collaborative score only exists for the historically interacted attraction subset.
    collab_scores = np.zeros(len(catalog), dtype=float)
    observed_ids = assets["observed_item_ids"]
    similarity = assets["item_similarity"]
    if not profile_rows.empty:
        profile_ids = profile_rows["AttractionId"].astype(str).tolist()
        profile_weights = np.maximum(profile_rows["Rating"].astype(float).to_numpy() - 2.0, 0.1)
        id_pos = {aid: i for i, aid in enumerate(observed_ids)}
        valid = [(id_pos[aid], weight) for aid, weight in zip(profile_ids, profile_weights) if aid in id_pos]
        if valid:
            hist_idx = np.array([v[0] for v in valid], dtype=int)
            hist_w = np.array([v[1] for v in valid], dtype=float)
            collab_by_item = np.average(similarity[:, hist_idx], axis=1, weights=hist_w)
            if collab_by_item.max() > 0:
                collab_by_item = collab_by_item / collab_by_item.max()
            collab_map = dict(zip(observed_ids, collab_by_item))
            collab_scores = np.array([collab_map.get(str(aid), 0.0) for aid in catalog["AttractionId"]])

    # Normalize content similarity and add a modest category preference bonus.
    if content_scores.max() > 0:
        content_scores = content_scores / content_scores.max()
    popularity_scores = np.array([
        assets["popularity_map"].get(str(aid), 0.0) for aid in catalog["AttractionId"]
    ], dtype=float)
    observed_id_set = set(observed_ids)
    has_collab = np.array([str(aid) in observed_id_set for aid in catalog["AttractionId"]], dtype=float)
    has_popularity = np.array([str(aid) in assets["popularity_map"] for aid in catalog["AttractionId"]], dtype=float)

    def _scale_scores(values):
        values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(values.min(initial=0.0)), float(values.max(initial=0.0))
        return (values - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(values)

    content_norm = _scale_scores(content_scores)
    collab_norm = _scale_scores(collab_scores * has_collab)
    popularity_norm = _scale_scores(popularity_scores * has_popularity)
    latent_norm = {"SVD": np.zeros(len(catalog)), "NMF": np.zeros(len(catalog))}
    if not profile_rows.empty:
        profile_ids = profile_rows["AttractionId"].astype(str).tolist()
        profile_weights = np.maximum(profile_rows["Rating"].astype(float).to_numpy() - 2.0, 0.1)
        id_pos = {aid: i for i, aid in enumerate(observed_ids)}
        valid = [(id_pos[aid], weight) for aid, weight in zip(profile_ids, profile_weights) if aid in id_pos]
        for factor_key, score_name in [("svd_item_factors", "SVD"), ("nmf_item_factors", "NMF")]:
            factors = np.asarray(assets.get(factor_key, np.zeros((len(observed_ids), 0))))
            scores = np.zeros(len(catalog), dtype=float)
            if factors.ndim == 2 and factors.shape[1] and valid:
                hist_idx = np.array([v[0] for v in valid], dtype=int)
                hist_w = np.array([v[1] for v in valid], dtype=float)
                user_vector = np.average(factors[hist_idx], axis=0, weights=hist_w)
                factor_scores = factors @ user_vector
                score_map = dict(zip(observed_ids, factor_scores))
                scores = np.array([score_map.get(str(aid), 0.0) for aid in catalog["AttractionId"]])
            latent_norm[score_name] = _scale_scores(scores)

    model_scores = {
        "Popularity": popularity_norm,
        "ContentBased": content_norm,
        "ItemCF": collab_norm,
        "SVD": latent_norm["SVD"],
        "NMF": latent_norm["NMF"],
        "Hybrid": (0.30 * content_norm + 0.20 * collab_norm + 0.15 * latent_norm["SVD"]
                   + 0.15 * latent_norm["NMF"] + 0.20 * popularity_norm),
    }
    selected_method = str(assets.get("selected_method", "Hybrid"))
    if history.empty and selected_method in {"ItemCF", "SVD", "NMF"}:
        selected_method = "Popularity"
    final_scores = model_scores.get(selected_method, model_scores["Hybrid"]).copy()

    if preferred_category:
        is_category = catalog["AttractionCategory"].str.casefold().eq(preferred_category.casefold()).to_numpy()
        final_scores = final_scores + 0.10 * is_category.astype(float)

    if exclude_seen and not history.empty:
        seen_ids = set(history["AttractionId"].astype(str))
        mask_seen = catalog["AttractionId"].astype(str).isin(seen_ids).to_numpy()
        final_scores[mask_seen] = -1.0

    catalog["RelevanceScore"] = final_scores
    catalog["HistoricalInteractions"] = catalog["AttractionId"].astype(str).map(
        assets["popularity_count"]
    ).fillna(0).astype(int)
    catalog["HistoricalAverageRating"] = catalog["AttractionId"].astype(str).map(
        assets["popularity_rating"]
    )
    catalog = catalog.sort_values(
        ["RelevanceScore", "HistoricalInteractions", "Attraction"],
        ascending=[False, False, True]
    )
    result = catalog.head(top_n).copy()
    return result[[
        "AttractionId", "Attraction", "AttractionCategory", "AttractionAddress",
        "RelevanceScore", "HistoricalInteractions", "HistoricalAverageRating"
    ]].reset_index(drop=True)


def save_recommendation_assets(assets: dict, catalogue: pd.DataFrame, artifacts_dir: Path):
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(assets["vectorizer"], artifacts_dir / "attraction_tfidf_vectorizer.joblib")
    save_npz(artifacts_dir / "attraction_content_matrix.npz", assets["content_matrix"])
    assets["user_item"].to_pickle(artifacts_dir / "user_item_matrix.pkl")
    np.save(artifacts_dir / "item_similarity.npy", assets["item_similarity"])
    np.save(artifacts_dir / "svd_item_factors.npy", assets.get("svd_item_factors", np.zeros((len(assets["observed_item_ids"]), 0))))
    np.save(artifacts_dir / "nmf_item_factors.npy", assets.get("nmf_item_factors", np.zeros((len(assets["observed_item_ids"]), 0))))
    (artifacts_dir / "recommendation_selection.json").write_text(
        json.dumps({"selected_method": assets.get("selected_method", "Hybrid")}, indent=2), encoding="utf-8"
    )
    pd.DataFrame({"AttractionId": assets["observed_item_ids"]}).to_csv(
        artifacts_dir / "observed_item_ids.csv", index=False
    )
    assets["popularity"].to_csv(artifacts_dir / "attraction_popularity.csv", index=False)
    assets["cohort"].to_csv(artifacts_dir / "visitor_cohort_preferences.csv", index=False)
    catalogue.to_csv(artifacts_dir / "attraction_catalogue.csv", index=False)


def load_recommendation_assets(artifacts_dir: Path):
    vectorizer = joblib.load(artifacts_dir / "attraction_tfidf_vectorizer.joblib")
    content_matrix = load_npz(artifacts_dir / "attraction_content_matrix.npz")
    user_item = pd.read_pickle(artifacts_dir / "user_item_matrix.pkl")
    similarity = np.load(artifacts_dir / "item_similarity.npy")
    svd_item_factors = np.load(artifacts_dir / "svd_item_factors.npy") if (artifacts_dir / "svd_item_factors.npy").exists() else np.zeros((similarity.shape[0], 0))
    nmf_item_factors = np.load(artifacts_dir / "nmf_item_factors.npy") if (artifacts_dir / "nmf_item_factors.npy").exists() else np.zeros((similarity.shape[0], 0))
    selection_path = artifacts_dir / "recommendation_selection.json"
    selected_method = json.loads(selection_path.read_text(encoding="utf-8")).get("selected_method", "Hybrid") if selection_path.exists() else "Hybrid"
    observed_ids = pd.read_csv(artifacts_dir / "observed_item_ids.csv")["AttractionId"].astype(str).tolist()
    popularity = pd.read_csv(artifacts_dir / "attraction_popularity.csv")
    cohort = pd.read_csv(artifacts_dir / "visitor_cohort_preferences.csv")
    pop_map = dict(zip(popularity["AttractionId"].astype(str), popularity["PopularityScore"]))
    pop_count = dict(zip(popularity["AttractionId"].astype(str), popularity["InteractionCount"]))
    pop_rating = dict(zip(popularity["AttractionId"].astype(str), popularity["AverageRating"]))
    return {
        "vectorizer": vectorizer,
        "content_matrix": content_matrix,
        "user_item": user_item,
        "observed_item_ids": observed_ids,
        "item_similarity": similarity,
        "svd_item_factors": svd_item_factors,
        "nmf_item_factors": nmf_item_factors,
        "selected_method": selected_method,
        "popularity": popularity,
        "popularity_map": pop_map,
        "popularity_count": pop_count,
        "popularity_rating": pop_rating,
        "cohort": cohort,
    }


def evaluate_recommendations(
    enriched: pd.DataFrame,
    catalogue: pd.DataFrame,
    sample_users: int | None = 250,
    random_state: int = 42,
    n_splits: int = 5,
):
    """Five-fold user-partitioned leave-one-interaction-out recommendation test.

    One distinct attraction is held out for each sampled returning user. The other
    attractions in that user's history remain available for personalization. Each
    user is assigned to exactly one fold, and all popularity/collaborative/cohort
    statistics for that fold are rebuilt without its held-out interactions.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    rng = np.random.default_rng(random_state)
    interactions = enriched[[
        "UserId", "AttractionId", "Rating", "Continent", "Country", "VisitMode", "AttractionCategory"
    ]].copy()
    interactions["UserId"] = interactions["UserId"].astype(str)
    interactions["AttractionId"] = interactions["AttractionId"].astype(str)
    interactions["Rating"] = pd.to_numeric(interactions["Rating"], errors="coerce")
    interactions = interactions.dropna(subset=["UserId", "AttractionId", "Rating"])
    interactions = interactions.groupby(
        ["UserId", "AttractionId"], as_index=False
    ).agg({
        "Rating": "mean",
        "Continent": "first",
        "Country": "first",
        "VisitMode": "first",
        "AttractionCategory": "first",
    }).reset_index(drop=True)

    counts = interactions.groupby("UserId").size()
    eligible_users = counts[counts >= 2].index.to_numpy()
    if len(eligible_users) == 0:
        return {
            "validation": "5-fold user-partitioned per-user leave-one-interaction-out",
            "users_sampled": 0,
            "users_evaluated": 0,
            "fold_metrics": [],
            "MAP@5": None,
            "Precision@5": None,
            "Recall@5": None,
            "NDCG@5": None,
            "HitRate@5": None,
        }

    if sample_users is not None and sample_users > 0 and len(eligible_users) > sample_users:
        chosen_users = rng.choice(eligible_users, size=sample_users, replace=False)
    else:
        chosen_users = eligible_users
    chosen_users = set(map(str, chosen_users))
    sample = interactions[interactions["UserId"].isin(chosen_users)].copy().reset_index(drop=True)

    # Select a unique held-out attraction for each user. Remaining attractions form
    # that user's available profile. Then partition users—not transactions—into folds.
    holdout_index_by_user = {}
    for user_id, group in sample.groupby("UserId", sort=False):
        holdout_index_by_user[str(user_id)] = int(rng.choice(group.index.to_numpy()))
    ordered_users = np.array(sorted(chosen_users), dtype=object)
    rng.shuffle(ordered_users)
    user_folds = np.array_split(ordered_users, n_splits)

    all_metrics = {"ap": [], "precision": [], "recall": [], "ndcg": [], "hit": []}
    fold_summaries = []
    users_with_relevant_test = set()
    catalogue_ids = set(catalogue["AttractionId"].astype(str))

    # All non-sampled users stay in the fold's collaborative training pool.
    non_sampled = interactions[~interactions["UserId"].isin(chosen_users)]
    for fold_id, fold_users in enumerate(user_folds, start=1):
        heldout_indices = [holdout_index_by_user[user_id] for user_id in fold_users]
        test = sample.loc[heldout_indices].copy()
        train = sample.drop(index=heldout_indices).copy()
        if not non_sampled.empty:
            train = pd.concat([train, non_sampled], ignore_index=True)

        fold_assets = build_recommendation_assets(train, catalogue)
        fold_metrics = {"ap": [], "precision": [], "recall": [], "ndcg": [], "hit": []}
        for _, row in test.iterrows():
            user_id = str(row["UserId"])
            history = train.loc[
                train["UserId"].astype(str).eq(user_id), ["AttractionId", "Rating"]
            ].copy()
            if history.empty:
                continue
            relevant = str(row["AttractionId"])
            if float(row["Rating"]) < 4 or relevant not in catalogue_ids:
                continue
            users_with_relevant_test.add(user_id)

            recs = recommend_attractions(
                catalogue=catalogue,
                assets=fold_assets,
                history=history,
                top_n=5,
                exclude_seen=True,
            )
            recommended = recs["AttractionId"].astype(str).tolist()[:5]
            hits_at_rank = [1 if item == relevant else 0 for item in recommended]
            hit_count = sum(hits_at_rank)
            precision = hit_count / 5.0
            recall = float(hit_count > 0)
            precision_sum = 0.0
            dcg = 0.0
            cumulative_hits = 0
            for rank, is_hit in enumerate(hits_at_rank, start=1):
                if is_hit:
                    cumulative_hits += 1
                    precision_sum += cumulative_hits / rank
                    dcg += 1.0 / np.log2(rank + 1)
            ap = precision_sum
            ndcg = dcg  # One relevant held-out item; IDCG@5 is 1.0.
            vals = {
                "ap": float(ap),
                "precision": float(precision),
                "recall": float(recall),
                "ndcg": float(ndcg),
                "hit": float(hit_count > 0),
            }
            for key, value in vals.items():
                all_metrics[key].append(value)
                fold_metrics[key].append(value)

        fold_summaries.append({
            "fold": int(fold_id),
            "users_in_fold": int(len(fold_users)),
            "training_user_attraction_pairs": int(len(train)),
            "heldout_users": int(len(test)),
            "evaluable_users": int(len(fold_metrics["hit"])),
            "MAP@5": float(np.mean(fold_metrics["ap"])) if fold_metrics["ap"] else None,
            "Precision@5": float(np.mean(fold_metrics["precision"])) if fold_metrics["precision"] else None,
            "Recall@5": float(np.mean(fold_metrics["recall"])) if fold_metrics["recall"] else None,
            "NDCG@5": float(np.mean(fold_metrics["ndcg"])) if fold_metrics["ndcg"] else None,
            "HitRate@5": float(np.mean(fold_metrics["hit"])) if fold_metrics["hit"] else None,
        })
        print(
            f"   recommender fold {fold_id}/{n_splits}: "
            f"{len(test):,} held-out users; {len(fold_metrics['hit']):,} evaluable users",
            flush=True,
        )

    return {
        "validation": "5-fold user-partitioned per-user leave-one-interaction-out for known-user recommendation",
        "folds_count": int(len(fold_summaries)),
        "users_sampled": int(len(chosen_users)),
        "users_evaluated": int(len(users_with_relevant_test)),
        "unique_user_attraction_pairs": int(len(interactions)),
        "relevance_definition": "The held-out unique attraction is relevant when the user's mean rating is >= 4; all other known attractions form the user history.",
        "training_asset_policy": "Popularity, collaborative similarity, and cohort preferences are rebuilt per fold without that fold's held-out interactions; catalogue text features are unsupervised and use the supplied catalogue.",
        "MAP@5": float(np.mean(all_metrics["ap"])) if all_metrics["ap"] else None,
        "Precision@5": float(np.mean(all_metrics["precision"])) if all_metrics["precision"] else None,
        "Recall@5": float(np.mean(all_metrics["recall"])) if all_metrics["recall"] else None,
        "NDCG@5": float(np.mean(all_metrics["ndcg"])) if all_metrics["ndcg"] else None,
        "HitRate@5": float(np.mean(all_metrics["hit"])) if all_metrics["hit"] else None,
        "fold_metrics": fold_summaries,
    }



def build_sqlite_database(tables: dict[str, pd.DataFrame], enriched: pd.DataFrame, catalogue: pd.DataFrame, db_path: Path):
    """Rebuild the local SQLite analytics database without unlinking the DB file.

    Updating the database in place avoids Windows WinError 32 when another process
    (for example, a SQLite viewer) has the database file open. Existing user tables
    are dropped within the SQLite connection, then rebuilt in the same transaction.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # SQLite coordinates file access itself. Do not use Path.unlink() here: Windows
    # refuses to delete a database file while another process has an open handle.
    with sqlite3.connect(db_path, timeout=30.0) as conn:
        conn.execute("PRAGMA busy_timeout = 30000")
        existing_tables = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table_name,) in existing_tables:
            safe_name = str(table_name).replace('"', '""')
            conn.execute(f'DROP TABLE IF EXISTS "{safe_name}"')

        table_names = {
            "Transaction": "raw_transaction",
            "User": "raw_user",
            "City": "dim_city",
            "Continent": "dim_continent",
            "Region": "dim_region",
            "Country": "dim_country",
            "Type": "dim_attraction_type",
            "Mode": "dim_visit_mode",
            "Item": "base_attraction",
            "Updated_Item": "expanded_attraction_source",
        }
        for src_name, df in tables.items():
            df.to_sql(table_names[src_name], conn, index=False, if_exists="replace")
        enriched.to_sql("fact_visit_enriched", conn, index=False, if_exists="replace")
        catalogue.to_sql("dim_attraction_catalogue", conn, index=False, if_exists="replace")
        conn.execute("CREATE INDEX idx_fact_user ON fact_visit_enriched(UserId)")
        conn.execute("CREATE INDEX idx_fact_attraction ON fact_visit_enriched(AttractionId)")
        conn.execute("CREATE INDEX idx_fact_year_month ON fact_visit_enriched(VisitYear, VisitMonth)")
        conn.commit()


# Expanded cross-validated model tournament overrides the earlier compact trainer.
def train_predictive_models(
    enriched: pd.DataFrame,
    artifacts_dir: Path,
    reports_dir: Path,
    *,
    n_splits: int = 5,
    test_size: float = 0.20,
    random_state: int = 42,
    cv_user_fraction: float = 1.0,
):
    from .model_tournament import train_predictive_models as run_tournament
    return run_tournament(
        enriched, artifacts_dir, reports_dir, n_splits=n_splits,
        test_size=test_size, random_state=random_state,
        cv_user_fraction=cv_user_fraction,
    )
