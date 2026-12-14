"""Leakage-aware comparison of popularity, content, collaborative and hybrid recommenders."""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from .tourism_pipeline import build_recommendation_assets


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(values.min(initial=0.0)), float(values.max(initial=0.0))
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _fit_latent_assets(assets: dict, random_state: int) -> dict:
    # build_recommendation_assets already fits these fold-local factors.
    return {
        "svd_item_factors": assets.get("svd_item_factors"),
        "nmf_item_factors": assets.get("nmf_item_factors"),
    }


def _score_user(catalogue: pd.DataFrame, assets: dict, latent: dict, history: pd.DataFrame) -> dict[str, np.ndarray]:
    catalog_ids = catalogue["AttractionId"].astype(str).to_numpy()
    history = history.copy()
    history["AttractionId"] = history["AttractionId"].astype(str)
    history = history.groupby("AttractionId", as_index=False).Rating.mean()
    positive = history[history.Rating >= 4]
    profile_rows = positive if not positive.empty else history
    observed_ids = list(map(str, assets["observed_item_ids"]))
    id_pos = {item: i for i, item in enumerate(observed_ids)}
    item_sim = assets["item_similarity"]
    item_index = {str(a): i for i, a in enumerate(catalog_ids)}
    content_matrix = assets["content_matrix"]

    # Content profile from the user's own known, positive history.
    content_scores = np.zeros(len(catalogue), dtype=float)
    hist_ids = profile_rows.AttractionId.astype(str).tolist()
    cat_index = {str(a): i for i, a in enumerate(catalog_ids)}
    valid_cat = [(cat_index[a], max(float(r), 1.0)) for a, r in zip(hist_ids, profile_rows.Rating) if a in cat_index]
    if valid_cat:
        rows = np.array([x[0] for x in valid_cat], dtype=int)
        weights = np.array([x[1] for x in valid_cat], dtype=float)
        profile = np.asarray(content_matrix[rows].multiply(weights[:, None]).sum(axis=0))
        content_scores = cosine_similarity(profile, content_matrix).ravel()

    # Item-item collaborative filtering trained only on the fold's training interactions.
    collab_scores = np.zeros(len(catalogue), dtype=float)
    valid_history = [(id_pos[a], max(float(r) - 2.0, 0.1)) for a, r in zip(hist_ids, profile_rows.Rating) if a in id_pos]
    if valid_history:
        idx = np.array([x[0] for x in valid_history], dtype=int)
        weights = np.array([x[1] for x in valid_history], dtype=float)
        item_scores = np.average(item_sim[:, idx], axis=1, weights=weights)
        item_score_map = dict(zip(observed_ids, item_scores))
        collab_scores = np.array([item_score_map.get(a, 0.0) for a in catalog_ids])

    popularity_scores = np.array([assets["popularity_map"].get(a, 0.0) for a in catalog_ids], dtype=float)

    # SVD/NMF latent item factors are fold-trained. A known user's profile is
    # constructed exclusively from their remaining (non-held-out) attraction history.
    latent_scores: dict[str, np.ndarray] = {}
    for key in ("svd_item_factors", "nmf_item_factors"):
        scores = np.zeros(len(catalogue), dtype=float)
        factors = latent.get(key)
        if factors is not None and valid_history:
            item_profile_idx = np.array([x[0] for x in valid_history], dtype=int)
            item_weights = np.array([x[1] for x in valid_history], dtype=float)
            # Weighted centroid of item vectors gives an inductive profile for this user.
            user_vector = np.average(factors[item_profile_idx], axis=0, weights=item_weights)
            observed_score = factors @ user_vector
            score_map = dict(zip(observed_ids, observed_score))
            scores = np.array([score_map.get(a, 0.0) for a in catalog_ids])
        latent_scores[key] = _normalise(scores)

    scores = {
        "Popularity": _normalise(popularity_scores),
        "ContentBased": _normalise(content_scores),
        "ItemCF": _normalise(collab_scores),
        "SVD": latent_scores["svd_item_factors"],
        "NMF": latent_scores["nmf_item_factors"],
    }
    scores["Hybrid"] = (
        0.30 * scores["ContentBased"]
        + 0.20 * scores["ItemCF"]
        + 0.15 * scores["SVD"]
        + 0.15 * scores["NMF"]
        + 0.20 * scores["Popularity"]
    )
    seen = set(history.AttractionId.astype(str))
    for name in scores:
        scores[name] = scores[name].astype(float)
        scores[name][np.isin(catalog_ids, list(seen))] = -1.0
    return scores


def _ranking_metrics(recommended: list[str], relevant: str, k: int = 5) -> dict:
    items = recommended[:k]
    if relevant in items:
        rank = items.index(relevant) + 1
        return {"MAP@5": 1.0 / rank, "Precision@5": 1.0 / k,
                "Recall@5": 1.0, "NDCG@5": 1.0 / np.log2(rank + 1), "HitRate@5": 1.0}
    return {"MAP@5": 0.0, "Precision@5": 0.0, "Recall@5": 0.0, "NDCG@5": 0.0, "HitRate@5": 0.0}


def evaluate_recommendation_tournament(
    enriched: pd.DataFrame,
    catalogue: pd.DataFrame,
    reports_dir: Path,
    sample_users: int | None = 500,
    random_state: int = 42,
    n_splits: int = 5,
):
    """Compare six recommenders on identical user-partitioned held-out interactions."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    rng = np.random.default_rng(random_state)
    interactions = enriched[["UserId", "AttractionId", "Rating", "Continent", "Country", "VisitMode", "AttractionCategory"]].copy()
    interactions["UserId"] = interactions.UserId.astype(str)
    interactions["AttractionId"] = interactions.AttractionId.astype(str)
    interactions["Rating"] = pd.to_numeric(interactions.Rating, errors="coerce")
    interactions = interactions.dropna(subset=["UserId", "AttractionId", "Rating"])
    interactions = interactions.groupby(["UserId", "AttractionId"], as_index=False).agg(
        Rating=("Rating", "mean"), Continent=("Continent", "first"),
        Country=("Country", "first"), VisitMode=("VisitMode", "first"),
        AttractionCategory=("AttractionCategory", "first"),
    )
    user_counts = interactions.groupby("UserId").size()
    eligible = user_counts[user_counts >= 2].index.to_numpy()
    if sample_users and len(eligible) > sample_users:
        sampled = set(map(str, rng.choice(eligible, size=sample_users, replace=False)))
    else:
        sampled = set(map(str, eligible))
    sample = interactions[interactions.UserId.isin(sampled)].copy().reset_index(drop=True)
    if not sampled:
        raise ValueError("No users with at least two distinct attractions are available for recommendation testing.")

    heldout_by_user = {str(uid): int(rng.choice(g.index.to_numpy())) for uid, g in sample.groupby("UserId", sort=False)}
    ordered = np.array(sorted(sampled), dtype=object)
    rng.shuffle(ordered)
    user_folds = np.array_split(ordered, n_splits)
    non_sampled = interactions[~interactions.UserId.isin(sampled)]
    catalog_ids = set(catalogue.AttractionId.astype(str))
    methods = ["Popularity", "ContentBased", "ItemCF", "SVD", "NMF", "Hybrid"]
    fold_records = []
    all_scores = {m: {k: [] for k in ["MAP@5", "Precision@5", "Recall@5", "NDCG@5", "HitRate@5"]} for m in methods}
    coverage = {m: set() for m in methods}
    evaluated_users = set()

    for fold_no, fold_users in enumerate(user_folds, start=1):
        holdout_idx = [heldout_by_user[u] for u in fold_users]
        heldout = sample.loc[holdout_idx].copy()
        train = sample.drop(index=holdout_idx).copy()
        if not non_sampled.empty:
            train = pd.concat([train, non_sampled], ignore_index=True)
        # Every fitted recommendation signal uses train only; held-out user-item
        # pairs are absent from popularity, item similarity, SVD and NMF.
        assets = build_recommendation_assets(train, catalogue)
        latent = _fit_latent_assets(assets, random_state + fold_no)
        fold_records_by_method = {m: {k: [] for k in all_scores[m]} for m in methods}
        for _, target in heldout.iterrows():
            uid, relevant = str(target.UserId), str(target.AttractionId)
            history = train.loc[train.UserId.eq(uid), ["AttractionId", "Rating"]].copy()
            if history.empty or float(target.Rating) < 4 or relevant not in catalog_ids:
                continue
            evaluated_users.add(uid)
            user_scores = _score_user(catalogue, assets, latent, history)
            for method in methods:
                ranked_idx = np.argsort(-user_scores[method])[:5]
                ranked_ids = catalogue.iloc[ranked_idx].AttractionId.astype(str).tolist()
                coverage[method].update(ranked_ids)
                metrics = _ranking_metrics(ranked_ids, relevant)
                for key, value in metrics.items():
                    all_scores[method][key].append(value)
                    fold_records_by_method[method][key].append(value)
        for method in methods:
            rec = {"Fold": fold_no, "Model": method,
                   "UsersInFold": int(len(fold_users)),
                   "EvaluableUsers": int(len(fold_records_by_method[method]["HitRate@5"]))}
            for key, vals in fold_records_by_method[method].items():
                rec[key] = float(np.mean(vals)) if vals else np.nan
            rec["CatalogueCoverage"] = float(len(coverage[method]) / max(len(catalogue), 1))
            fold_records.append(rec)
        print(f"   recommender fold {fold_no}/{n_splits}: {len(heldout)} held-out users; {len(fold_records_by_method['Hybrid']['HitRate@5'])} evaluable", flush=True)

    observed_catalogue_share = len(set(interactions["AttractionId"].astype(str))) / max(len(catalogue), 1)
    candidate_coverage = {
        "Popularity": observed_catalogue_share,
        "ContentBased": 1.0,
        "ItemCF": observed_catalogue_share,
        "SVD": observed_catalogue_share,
        "NMF": observed_catalogue_share,
        "Hybrid": 1.0,
    }
    rows = []
    for method in methods:
        row = {"Model": method, "EvaluatedUsers": len(all_scores[method]["HitRate@5"]),
               "RecommendationCoverage": len(coverage[method]) / max(len(catalogue), 1),
               "CandidateCatalogueCoverage": candidate_coverage[method]}
        for key, vals in all_scores[method].items():
            row[key] = float(np.mean(vals)) if vals else np.nan
            row[f"{key}_Std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    comparison = pd.DataFrame(rows)
    # Deployment selection requires a method that can score the expanded catalogue,
    # not only the 30 items with historical interactions. CF methods remain in the
    # tournament, but cannot win deployment selection on this highly sparse catalogue.
    deployable = comparison[comparison["CandidateCatalogueCoverage"] >= 0.50]
    if deployable.empty:
        deployable = comparison
    best_model = str(deployable.sort_values(["NDCG@5", "MAP@5"], ascending=False).iloc[0].Model)
    comparison = comparison.sort_values(["NDCG@5", "MAP@5"], ascending=False).reset_index(drop=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(reports_dir / "recommendation_model_comparison.csv", index=False)
    pd.DataFrame(fold_records).to_csv(reports_dir / "recommendation_fold_metrics.csv", index=False)
    output = {
        "validation": "5-fold user-partitioned leave-one-distinct-attraction-out; each held-out user-item pair is excluded from every fold-fitted signal",
        "folds": n_splits, "folds_count": n_splits,
        "users_sampled": len(sampled), "users_evaluated": len(evaluated_users),
        "unique_user_attraction_pairs": int(len(interactions)),
        "relevance_definition": "A held-out attraction is relevant when the user's mean rating is >= 4.",
        "candidate_models": methods,
        "primary_selection_metric": "NDCG@5, with MAP@5 as tie-breaker, among methods scoring at least 50% of the expanded catalogue",
        "deployment_coverage_constraint": "CandidateCatalogueCoverage >= 0.50; collaborative-only models are evaluated but cannot be deployed alone because historical interactions cover only 30 of 1,698 catalogue items.",
        "best_model": best_model,
        "comparison": comparison.to_dict(orient="records"),
        "fold_metrics": fold_records,
        "hybrid_weights": {"ContentBased": 0.30, "ItemCF": 0.20, "SVD": 0.15, "NMF": 0.15, "Popularity": 0.20},
        "notes": [
            "SVD and NMF are trained only on the fold training user-item matrix; held-out user-item pairs are excluded.",
            "The evaluation covers returning users with at least two distinct attractions and does not estimate performance for one-time visitors.",
            "Only 30 distinct attractions occur in transaction history; catalogue coverage must be interpreted with the expanded 1,698-item catalogue.",
        ],
    }
    (reports_dir / "recommendation_metrics.json").write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    return output
