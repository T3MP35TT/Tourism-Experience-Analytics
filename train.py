from pathlib import Path
import json
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.tourism_pipeline import (
    prepare_tourism_data, train_predictive_models,
    build_recommendation_assets, save_recommendation_assets,
    recommend_attractions, build_sqlite_database
)
from src.recommender_tournament import evaluate_recommendation_tournament

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
DATABASE = ROOT / "database" / "tourism_analytics.db"
for folder in [PROCESSED, REPORTS, ARTIFACTS, DATABASE.parent]:
    folder.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

def save_eda(data, catalogue):
    # Transaction and geography EDA
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    data["Rating"].value_counts().sort_index().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set_title("Visitor Rating Distribution")
    axes[0, 0].set_xlabel("Rating (1–5)")
    axes[0, 0].set_ylabel("Transactions")

    data["VisitMode"].value_counts().plot(kind="bar", ax=axes[0, 1])
    axes[0, 1].set_title("Transactions by Visit Mode")
    axes[0, 1].set_xlabel("Visit mode")

    data["Continent"].value_counts().head(10).plot(kind="bar", ax=axes[1, 0])
    axes[1, 0].set_title("Visitor Distribution by Continent")
    axes[1, 0].set_xlabel("Continent")

    data.groupby("VisitYear")["Rating"].mean().plot(marker="o", ax=axes[1, 1])
    axes[1, 1].set_title("Average Rating by Visit Year")
    axes[1, 1].set_ylabel("Average rating")
    fig.tight_layout()
    fig.savefig(REPORTS / "eda_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    attraction_stats = data.groupby(["AttractionId", "Attraction"]).agg(
        Interactions=("Rating", "size"),
        AverageRating=("Rating", "mean"),
        UniqueVisitors=("UserId", "nunique")
    ).reset_index().sort_values("Interactions", ascending=False)
    attraction_stats.to_csv(REPORTS / "observed_attraction_performance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    top = attraction_stats.head(12).sort_values("Interactions")
    axes[0].barh(top["Attraction"].astype(str), top["Interactions"])
    axes[0].set_title("Most Visited Attractions (Observed Transactions)")
    axes[0].set_xlabel("Transaction count")
    by_category = data.groupby("AttractionCategory")["Rating"].agg(["mean", "count"]).sort_values("count", ascending=False).head(12)
    axes[1].barh(by_category.index.astype(str), by_category["mean"])
    axes[1].set_title("Average Rating by Attraction Category")
    axes[1].set_xlabel("Average rating")
    fig.tight_layout()
    fig.savefig(REPORTS / "attraction_insights.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    pd.crosstab(data["Continent"], data["VisitMode"]).plot(kind="bar", stacked=True, ax=axes[0])
    axes[0].set_title("Visit Mode Mix by Continent")
    axes[0].set_ylabel("Transactions")
    axes[0].tick_params(axis="x", rotation=35)
    # A deterministic sample keeps EDA responsive without affecting model training.
    boxplot_data = data.sample(n=min(10000, len(data)), random_state=42)
    sns.boxplot(data=boxplot_data, x="VisitMode", y="Rating", ax=axes[1])
    axes[1].set_title("Rating Distribution by Visit Mode")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(REPORTS / "visitor_patterns.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    category_counts = catalogue["AttractionCategory"].value_counts().rename_axis("AttractionCategory").reset_index(name="CatalogueCount")
    category_counts.to_csv(REPORTS / "catalogue_category_distribution.csv", index=False)


def build_user_segments(data):
    users = data.groupby("UserId").agg(
        Visits=("TransactionId", "nunique"),
        AverageRating=("Rating", "mean"),
        DistinctAttractions=("AttractionId", "nunique"),
        MostCommonVisitMode=("VisitMode", lambda x: x.mode().iat[0] if not x.mode().empty else "Unknown"),
        Continent=("Continent", lambda x: x.mode().iat[0] if not x.mode().empty else "Unknown"),
        Country=("Country", lambda x: x.mode().iat[0] if not x.mode().empty else "Unknown"),
    ).reset_index()
    users["VisitorSegment"] = np.select(
        [users["Visits"].eq(1), users["Visits"].between(2, 3), users["Visits"].ge(4)],
        ["One-time visitor", "Repeat visitor", "Frequent visitor"],
        default="Unclassified"
    )
    users.to_csv(PROCESSED / "user_profiles_and_segments.csv", index=False)
    return users


def save_model_charts(model_results):
    # Regression model comparison
    reg = model_results["regression_comparison"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(reg["Model"], reg["RMSE"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("5-Fold User-Grouped Model Tournament: Rating RMSE (Lower Is Better)")
    ax.set_ylabel("RMSE")
    fig.tight_layout()
    fig.savefig(REPORTS / "regression_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    clf = model_results["classification_comparison"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(clf["Model"], clf["MacroF1"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("5-Fold Stratified User-Grouped Model Tournament: Visit-Mode Macro F1")
    ax.set_ylabel("Macro F1")
    fig.tight_layout()
    fig.savefig(REPORTS / "classification_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    print("[1/7] Reading and cleaning source tables...")
    prepared = prepare_tourism_data(ROOT)
    enriched = prepared["enriched"]
    catalogue = prepared["catalogue"]
    audit = prepared["audit"]

    # Persist processed data products.
    enriched.to_csv(PROCESSED / "cleaned_enriched_transactions.csv", index=False)
    catalogue.to_csv(PROCESSED / "cleaned_attraction_catalogue.csv", index=False)
    prepared["users"].to_csv(PROCESSED / "cleaned_user_geography.csv", index=False)
    (REPORTS / "data_quality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"   Clean visit transactions: {len(enriched):,}")
    print(f"   Users: {enriched['UserId'].nunique():,}; transaction attractions: {enriched['AttractionId'].nunique():,}")
    print(f"   Expanded attraction catalogue: {len(catalogue):,}")

    print("[2/7] Generating exploratory analysis...")
    save_eda(enriched, catalogue)
    user_segments = build_user_segments(enriched)
    print("   EDA charts and user profiles saved.")

    print("[3/7] Training and comparing regression/classification models...")
    model_results = train_predictive_models(enriched, ARTIFACTS, REPORTS, cv_user_fraction=0.60)
    save_model_charts(model_results)
    print("   Rating regressor:", model_results["metrics"]["regression"]["best_model"])
    print("   Visit-mode classifier:", model_results["metrics"]["classification"]["best_model"])

    print("[4/7] Comparing popularity, content, item-CF, SVD, NMF and hybrid recommenders...", flush=True)
    recommendation_metrics = evaluate_recommendation_tournament(
        enriched, catalogue, REPORTS, sample_users=500, random_state=42, n_splits=5
    )
    print("   Selected recommender:", recommendation_metrics["best_model"], flush=True)

    print("[5/7] Fitting full-data recommendation assets for Streamlit deployment...", flush=True)
    recommendation_assets = build_recommendation_assets(enriched, catalogue)
    recommendation_assets["selected_method"] = recommendation_metrics["best_model"]
    save_recommendation_assets(recommendation_assets, catalogue, ARTIFACTS)

    # Example output for the report and a smoke test.
    sample_user = str(enriched["UserId"].iloc[0])
    history = enriched.loc[enriched["UserId"].astype(str) == sample_user, ["AttractionId", "Rating"]]
    example_recs = recommend_attractions(
        catalogue=catalogue,
        assets=recommendation_assets,
        history=history,
        top_n=5
    )
    example_recs.to_csv(REPORTS / "sample_user_recommendations.csv", index=False)

    print("[6/7] Building SQLite database for SQL analysis...", flush=True)
    build_sqlite_database(
        prepared["tables"], enriched, catalogue, DATABASE
    )

    print("[7/7] Writing run metadata...")
    metadata = {
        "project": "Tourism Experience Analytics",
        "transaction_rows": int(len(enriched)),
        "unique_users": int(enriched["UserId"].nunique()),
        "historical_attractions": int(enriched["AttractionId"].nunique()),
        "catalogue_attractions": int(len(catalogue)),
        "rating_min": float(enriched["Rating"].min()),
        "rating_max": float(enriched["Rating"].max()),
        "visit_year_min": int(enriched["VisitYear"].min()),
        "visit_year_max": int(enriched["VisitYear"].max()),
        "visit_modes": sorted(enriched["VisitMode"].dropna().astype(str).unique().tolist()),
        "rating_model": model_results["metrics"]["regression"]["best_model"],
        "visit_mode_model": model_results["metrics"]["classification"]["best_model"],
        "predictive_validation": model_results["metrics"]["cross_validation"],
        "predictive_final_test": {
            "regression": model_results["metrics"]["regression"]["final_test"],
            "classification": {
                key: value for key, value in model_results["metrics"]["classification"]["final_test"].items()
                if key not in {"class_report", "class_distribution"}
            },
        },
        "deployment_fit_rows": int(len(enriched)),
        "recommendation_method": recommendation_metrics["best_model"],
        "recommendation_evaluation": recommendation_metrics,
        "known_data_limitations": [
            "Transaction history covers 30 unique attractions; the expanded catalogue has 1,698 attractions.",
            "The additional attraction catalogue contains mixed numeric and text attraction type values; they were normalized.",
            f"{audit['user_city_country_key_mismatches']:,} user records have a CityId dimension country that disagrees with User.xlsx CountryId; city and country labels are retained separately.",
            f"{audit['user_region_continent_key_mismatches']:,} user records have a RegionId dimension continent that disagrees with User.xlsx ContinentId.",
            f"{audit['user_country_region_key_mismatches']:,} user records have a CountryId dimension region that disagrees with User.xlsx RegionId.",
            "The attraction catalogue has no latitude/longitude. Address text is shown; distance and map ranking are not claimed.",
            "VisitYear/VisitMonth are coarse historical time fields; no exact visit timestamp exists."
        ]
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (REPORTS / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTRAINING COMPLETE")
    print(json.dumps(metadata, indent=2))
    print("\nLaunch the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
