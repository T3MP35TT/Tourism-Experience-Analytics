"""Evidence-led attraction business metrics derived from historical transactions.

No revenue, cost, capacity, booking or service-cause estimates are fabricated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_attraction_business_insights(
    data: pd.DataFrame,
    attraction_id: str,
    year_range: tuple[int, int] | None = None,
    continent: str = "All",
    visit_mode: str = "All",
    min_peer_transactions: int = 20,
) -> dict:
    """Build descriptive business evidence for one attraction and a filtered cohort."""
    required = {
        "TransactionId", "UserId", "AttractionId", "Attraction", "AttractionCategory",
        "Rating", "VisitYear", "VisitMonth", "VisitMode", "Country", "Continent"
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns for attraction business analysis: {sorted(missing)}")

    scoped = data.copy()
    if year_range is not None:
        scoped = scoped[scoped["VisitYear"].between(int(year_range[0]), int(year_range[1]))]
    if continent != "All":
        scoped = scoped[scoped["Continent"].astype(str) == str(continent)]
    if visit_mode != "All":
        scoped = scoped[scoped["VisitMode"].astype(str) == str(visit_mode)]

    site = scoped[scoped["AttractionId"].astype(str) == str(attraction_id)].copy()
    if site.empty:
        return {"empty": True, "scoped_rows": int(len(scoped))}

    # Normalize values used by aggregations.
    site["Rating"] = pd.to_numeric(site["Rating"], errors="coerce")
    site["VisitYear"] = pd.to_numeric(site["VisitYear"], errors="coerce")
    site["VisitMonth"] = pd.to_numeric(site["VisitMonth"], errors="coerce")
    site = site.dropna(subset=["Rating", "VisitYear", "VisitMonth"])
    interactions = int(site["TransactionId"].nunique())
    unique_visitors = int(site["UserId"].nunique())
    average_rating = float(site["Rating"].mean())
    positive_share = float(site["Rating"].ge(4).mean())
    low_share = float(site["Rating"].le(2).mean())
    rating_counts = site["Rating"].round().astype(int).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)

    user_visits = site.groupby("UserId")["TransactionId"].nunique()
    repeat_visitors = int(user_visits.ge(2).sum())
    repeat_share = repeat_visitors / max(unique_visitors, 1)
    visits_per_visitor = interactions / max(unique_visitors, 1)
    demand_share = interactions / max(int(scoped["TransactionId"].nunique()), 1)

    portfolio = scoped.groupby(["AttractionId", "Attraction", "AttractionCategory"], as_index=False).agg(
        Transactions=("TransactionId", "nunique"),
        UniqueVisitors=("UserId", "nunique"),
        AverageRating=("Rating", "mean"),
        PositiveShare=("Rating", lambda x: float(pd.to_numeric(x, errors="coerce").ge(4).mean())),
    )
    portfolio = portfolio[portfolio["Transactions"] >= min_peer_transactions].copy()
    portfolio = portfolio.sort_values("Transactions", ascending=False).reset_index(drop=True)
    selected_rows = portfolio[portfolio["AttractionId"].astype(str) == str(attraction_id)]
    demand_rank = int(selected_rows.index[0] + 1) if not selected_rows.empty else None
    eligible_count = int(len(portfolio))
    median_demand = float(portfolio["Transactions"].median()) if eligible_count else float("nan")
    median_rating = float(portfolio["AverageRating"].median()) if eligible_count else float("nan")
    satisfaction_percentile = (
        float((portfolio["AverageRating"] <= average_rating).mean() * 100)
        if eligible_count else float("nan")
    )

    category = str(site["AttractionCategory"].dropna().iloc[0]) if site["AttractionCategory"].notna().any() else "Unknown"
    peer = scoped[
        (scoped["AttractionCategory"].astype(str) == category)
        & (scoped["AttractionId"].astype(str) != str(attraction_id))
    ].copy()
    peer_counts = peer.groupby("AttractionId")["TransactionId"].nunique()
    peer_ids = peer_counts[peer_counts >= min_peer_transactions].index.astype(str)
    peer = peer[peer["AttractionId"].astype(str).isin(set(peer_ids))]
    if peer["AttractionId"].nunique() >= 2:
        benchmark_rating = float(peer["Rating"].mean())
        benchmark_label = f"same-category peers ({category})"
        benchmark_sites = int(peer["AttractionId"].nunique())
    else:
        peer = scoped[scoped["AttractionId"].astype(str) != str(attraction_id)].copy()
        if peer["AttractionId"].nunique() >= 1 and not peer.empty:
            benchmark_rating = float(peer["Rating"].mean())
            benchmark_label = "other rated attractions in the selected market"
            benchmark_sites = int(peer["AttractionId"].nunique())
        else:
            benchmark_rating = float("nan")
            benchmark_label = "no available peer benchmark"
            benchmark_sites = 0
    rating_gap = average_rating - benchmark_rating if np.isfinite(benchmark_rating) else float("nan")

    markets = site.groupby("Country", as_index=False).agg(
        Interactions=("TransactionId", "nunique"),
        Visitors=("UserId", "nunique"),
        AverageRating=("Rating", "mean"),
        PositiveShare=("Rating", lambda x: float(pd.to_numeric(x, errors="coerce").ge(4).mean())),
    )
    markets["InteractionShare"] = markets["Interactions"] / max(interactions, 1)
    markets = markets.sort_values("Interactions", ascending=False).head(12).reset_index(drop=True)

    modes = site.groupby("VisitMode", as_index=False).agg(
        Interactions=("TransactionId", "nunique"),
        Visitors=("UserId", "nunique"),
        AverageRating=("Rating", "mean"),
        PositiveShare=("Rating", lambda x: float(pd.to_numeric(x, errors="coerce").ge(4).mean())),
    )
    modes["InteractionShare"] = modes["Interactions"] / max(interactions, 1)
    modes = modes.sort_values("Interactions", ascending=False).reset_index(drop=True)

    yearly = site.groupby("VisitYear", as_index=False).agg(
        Interactions=("TransactionId", "nunique"),
        Visitors=("UserId", "nunique"),
        AverageRating=("Rating", "mean"),
        PositiveShare=("Rating", lambda x: float(pd.to_numeric(x, errors="coerce").ge(4).mean())),
    ).sort_values("VisitYear")
    monthly = site.groupby("VisitMonth", as_index=False).agg(
        Interactions=("TransactionId", "nunique"),
        AverageRating=("Rating", "mean"),
    ).sort_values("VisitMonth")
    month_names = {1:"Jan", 2:"Feb", 3:"Mar", 4:"Apr", 5:"May", 6:"Jun", 7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"}
    monthly["Month"] = monthly["VisitMonth"].astype(int).map(month_names)
    monthly["MonthNumber"] = monthly["VisitMonth"]

    latest_year = int(site["VisitYear"].max())
    earliest_year = int(site["VisitYear"].min())
    valid_years = yearly[yearly["Interactions"] >= 10]
    trend_change = None
    if len(valid_years) >= 2:
        first, last = valid_years.iloc[0], valid_years.iloc[-1]
        trend_change = float(last["AverageRating"] - first["AverageRating"])

    top_market = markets.iloc[0].to_dict() if not markets.empty else None
    top_mode = modes.iloc[0].to_dict() if not modes.empty else None
    top_month = monthly.sort_values("Interactions", ascending=False).iloc[0].to_dict() if not monthly.empty else None

    # Evidence-led managerial interpretation: recommendations are prompts for review,
    # not claims about causes (the source has no review text or operating data).
    actions: list[dict[str, str]] = []
    if interactions >= 100 and low_share >= 0.15:
        actions.append({
            "priority": "Quality review",
            "evidence": f"{low_share:.1%} of recorded ratings are 1–2, across {interactions:,} interactions.",
            "action": "Review on-site feedback, visitor complaints and service conditions for the periods and visitor groups contributing the low ratings. The dataset does not contain review text, so it cannot identify the cause.",
        })
    if np.isfinite(rating_gap) and rating_gap <= -0.20 and interactions >= 50:
        actions.append({
            "priority": "Below-peer satisfaction",
            "evidence": f"Average rating is {abs(rating_gap):.2f} points below {benchmark_label}.",
            "action": "Prioritise a service-quality review before increasing promotion. Break the result down by month, origin market and visit mode to locate where the gap is largest.",
        })
    if eligible_count and interactions < median_demand and average_rating >= median_rating + 0.15:
        actions.append({
            "priority": "Visibility opportunity",
            "evidence": f"Demand is below the portfolio median while satisfaction is above the portfolio median ({median_rating:.2f}/5).",
            "action": "Test targeted destination content in the attraction's strongest observed origin markets and visit modes. Validate campaign cost and capacity separately; neither is captured in this dataset.",
        })
    if top_market and float(top_market["InteractionShare"]) >= 0.30 and interactions >= 50:
        actions.append({
            "priority": "Origin-market concentration",
            "evidence": f"{top_market['Country']} accounts for {float(top_market['InteractionShare']):.1%} of recorded attraction interactions.",
            "action": "Check whether visitor information, transport guidance and destination content adequately serve this leading origin market; compare other markets before allocating resources.",
        })
    if top_mode and int(top_mode["Interactions"]) >= 30 and float(top_mode["InteractionShare"]) >= 0.45:
        actions.append({
            "priority": "Core audience concentration",
            "evidence": f"{top_mode['VisitMode']} accounts for {float(top_mode['InteractionShare']):.1%} of recorded visits and rates the attraction {float(top_mode['AverageRating']):.2f}/5.",
            "action": "Protect the experience for this established audience. Test whether the attraction also performs well with smaller visitor groups before broadening campaigns.",
        })

    weaker_modes = modes[(modes["Interactions"] >= 20) & (modes["AverageRating"] <= average_rating - 0.25)] if not modes.empty else pd.DataFrame()
    if not weaker_modes.empty:
        weakest = weaker_modes.sort_values(["AverageRating", "Interactions"]).iloc[0]
        actions.append({
            "priority": "Visit-segment satisfaction gap",
            "evidence": f"{weakest['VisitMode']} visitors average {float(weakest['AverageRating']):.2f}/5, at least 0.25 points below the attraction average ({average_rating:.2f}/5; n={int(weakest['Interactions']):,}).",
            "action": "Review the visit journey and information needs for this group. The records reveal a rating gap but do not explain its cause.",
        })

    weaker_markets = markets[(markets["Interactions"] >= 20) & (markets["AverageRating"] <= average_rating - 0.25)] if not markets.empty else pd.DataFrame()
    if not weaker_markets.empty:
        weakest_market = weaker_markets.sort_values(["AverageRating", "Interactions"]).iloc[0]
        actions.append({
            "priority": "Origin-market satisfaction gap",
            "evidence": f"Visitors from {weakest_market['Country']} average {float(weakest_market['AverageRating']):.2f}/5, below the site average of {average_rating:.2f}/5 (n={int(weakest_market['Interactions']):,}).",
            "action": "Check whether pre-visit information, access guidance or visitor expectations differ for this market. Validate the hypothesis with qualitative feedback before making changes.",
        })
    if not actions:
        actions.append({
            "priority": "Maintain and monitor",
            "evidence": f"The selected attraction has {interactions:,} recorded interactions and an observed average rating of {average_rating:.2f}/5.",
            "action": "Track demand, satisfaction and visitor mix together. There is not enough evidence in this dataset to justify a specific operational intervention.",
        })

    return {
        "empty": False,
        "attraction_id": str(attraction_id),
        "attraction": str(site["Attraction"].dropna().iloc[0]),
        "category": category,
        "address": str(site["AttractionAddress"].dropna().iloc[0]) if "AttractionAddress" in site and site["AttractionAddress"].notna().any() else "Address not supplied",
        "transactions": interactions,
        "visitors": unique_visitors,
        "average_rating": average_rating,
        "positive_share": positive_share,
        "low_share": low_share,
        "rating_counts": rating_counts,
        "repeat_visitors": repeat_visitors,
        "repeat_share": repeat_share,
        "visits_per_visitor": visits_per_visitor,
        "demand_share": demand_share,
        "demand_rank": demand_rank,
        "portfolio_count": eligible_count,
        "satisfaction_percentile": satisfaction_percentile,
        "benchmark_rating": benchmark_rating,
        "benchmark_label": benchmark_label,
        "benchmark_sites": benchmark_sites,
        "rating_gap": rating_gap,
        "top_market": top_market,
        "top_mode": top_mode,
        "top_month": top_month,
        "year_min": earliest_year,
        "year_max": latest_year,
        "trend_change": trend_change,
        "markets": markets,
        "modes": modes,
        "yearly": yearly,
        "monthly": monthly,
        "portfolio": portfolio,
        "actions": actions,
        "scoped_transactions": int(scoped["TransactionId"].nunique()),
    }
