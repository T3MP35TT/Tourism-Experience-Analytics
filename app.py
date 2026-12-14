from pathlib import Path
from html import escape
import json
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.tourism_pipeline import (
    CAT_FEATURES_REG, CAT_FEATURES_CLS, NUM_FEATURES,
    load_recommendation_assets, recommend_attractions
)
from src.business_insights import build_attraction_business_insights

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_tables():
    enriched = pd.read_csv(ROOT / "data" / "processed" / "cleaned_enriched_transactions.csv")
    catalogue = pd.read_csv(ROOT / "artifacts" / "attraction_catalogue.csv", dtype={"AttractionId": str})
    for frame in [enriched]:
        for col in ["UserId", "AttractionId", "AttractionCityId"]:
            frame[col] = frame[col].astype(str)
    catalogue["AttractionId"] = catalogue["AttractionId"].astype(str)
    catalogue["AttractionCityId"] = catalogue["AttractionCityId"].astype(str)
    segments_path = ROOT / "data" / "processed" / "user_profiles_and_segments.csv"
    segments = pd.read_csv(segments_path) if segments_path.exists() else pd.DataFrame()
    return enriched, catalogue, segments

@st.cache_resource
def load_models():
    artifacts = ROOT / "artifacts"
    rating_model = joblib.load(artifacts / "rating_regressor.joblib")
    mode_model = joblib.load(artifacts / "visit_mode_classifier.joblib")
    recommendation_assets = load_recommendation_assets(artifacts)
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    return rating_model, mode_model, recommendation_assets, metadata

def get_location_options(data):
    locations = data[["Continent", "Region", "Country"]].drop_duplicates()
    locations = locations[
        (locations["Continent"] != "Unknown")
        & (locations["Country"] != "Unknown")
    ].sort_values(["Continent", "Country", "Region"])
    return locations

def chosen_region(locations, continent, country):
    rows = locations[
        (locations["Continent"] == continent)
        & (locations["Country"] == country)
    ]
    options = sorted(rows["Region"].dropna().astype(str).unique().tolist())
    return options[0] if options else "Unknown"


def attraction_image_path(attraction_id):
    """Return the locally downloaded photo for an attraction ID, if available."""
    image_dir = ROOT / "images"
    safe_id = str(attraction_id).strip()
    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = image_dir / f"{safe_id}{suffix}"
        try:
            if candidate.is_file() and candidate.stat().st_size > 2_000:
                return candidate
        except OSError:
            continue
    return None


def render_attraction_photo(attraction_id, width=420, caption=None):
    """Show the attraction's ID-matched local photo or a clear no-photo state."""
    photo = attraction_image_path(attraction_id)
    if photo is not None:
        st.image(str(photo), width=width, caption=caption)
        return True
    st.markdown(
        "<div class='photo-unavailable'>"
        "<span class='photo-unavailable-icon'>◎</span>"
        "<span>Verified photo not available yet</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    return False

def make_model_row(continent, region, country, mode, attraction_row, year, month):
    return pd.DataFrame([{
        "Continent": continent,
        "Region": region,
        "Country": country,
        "VisitMode": mode,
        "AttractionCategory": str(attraction_row["AttractionCategory"]),
        "AttractionId": str(attraction_row["AttractionId"]),
        "AttractionCityId": str(attraction_row["AttractionCityId"]),
        "VisitYear": int(year),
        "VisitMonth": int(month),
    }])

def recommendation_history(assets, continent, country, visit_mode):
    """Build an anonymous cohort preference profile; never requires a User ID."""
    cohort = assets["cohort"].copy()
    match = cohort[
        (cohort["Continent"].astype(str) == str(continent))
        & (cohort["Country"].astype(str) == str(country))
        & (cohort["VisitMode"].astype(str) == str(visit_mode))
    ]
    source = "Country + visit-mode cohort"
    if match.empty:
        match = cohort[
            (cohort["Continent"].astype(str) == str(continent))
            & (cohort["VisitMode"].astype(str) == str(visit_mode))
        ]
        source = "Continent + visit-mode cohort"
    if match.empty:
        match = cohort[cohort["VisitMode"].astype(str) == str(visit_mode)]
        source = "Visit-mode cohort"
    if match.empty:
        match = cohort.copy()
        source = "All visitor history fallback"

    history = match.groupby("AttractionId").agg(
        Rating=("MeanRating", "mean"),
        Support=("Interactions", "sum")
    ).reset_index()
    history = history.sort_values(["Rating", "Support"], ascending=False).head(15)
    return history[["AttractionId", "Rating"]], source


def _most_common_or_unknown(values):
    """Stable mode helper used for aggregate visitor profiles."""
    values = values.dropna().astype(str)
    if values.empty:
        return "Unknown"
    modes = values.mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def build_visitor_profiles(data: pd.DataFrame) -> pd.DataFrame:
    """Build aggregate visitor profiles without exposing individual identifiers.

    Segments follow the project's documented thresholds: one visit, 2–3 visits,
    and 4+ visits. Visits are counted by unique TransactionId.
    """
    required = {
        "UserId", "TransactionId", "Rating", "AttractionId", "VisitMode",
        "Continent", "Country", "Region", "Attraction"
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"User analysis data is missing columns: {sorted(missing)}")

    grouped = data.groupby("UserId", dropna=False, sort=False)
    profiles = grouped.agg(
        Visits=("TransactionId", "nunique"),
        AverageRating=("Rating", "mean"),
        DistinctAttractions=("AttractionId", "nunique"),
    )

    # Determine each user's modal categorical value with a vectorized
    # frequency table instead of running Python callbacks for 33K groups.
    def dominant_value(column):
        counts = (
            data.groupby(["UserId", column], dropna=False, observed=True)
            .size().rename("Frequency").reset_index()
        )
        counts["_tie_break"] = counts[column].astype("string").fillna("Unknown")
        winners = counts.sort_values(
            ["UserId", "Frequency", "_tie_break"],
            ascending=[True, False, True], kind="mergesort"
        ).drop_duplicates("UserId")
        return winners.set_index("UserId")[column]

    for column, output in [
        ("VisitMode", "MostCommonVisitMode"),
        ("Continent", "Continent"),
        ("Country", "Country"),
    ]:
        profiles[output] = dominant_value(column).reindex(profiles.index)

    profiles = profiles.reset_index()
    profiles["VisitorSegment"] = np.select(
        [
            profiles["Visits"].eq(1),
            profiles["Visits"].between(2, 3),
            profiles["Visits"].ge(4),
        ],
        ["One-time visitor", "Repeat visitor", "Frequent visitor"],
        default="Unclassified",
    )
    return profiles


def render_user_analysis(enriched: pd.DataFrame):
    """Render one consolidated, cohort-level user analysis page (no user ID input)."""
    render_page_header(
        "VISITOR INTELLIGENCE",
        "User Analysis & Behaviour",
        "Understand who visits, how often they return, what they prefer and how satisfaction differs across visitor groups. All results are aggregated across cohorts; no individual User ID is required or displayed.",
    )

    years = sorted(enriched["VisitYear"].dropna().astype(int).unique().tolist())
    year_min, year_max = int(min(years)), int(max(years))
    continents = ["All"] + sorted(enriched["Continent"].dropna().astype(str).unique().tolist())

    with st.container(border=True):
        st.markdown("#### Analyse a visitor population")
        f1, f2, f3 = st.columns([1.05, 1.05, 1.5])
        year_range = f1.slider(
            "Visit-year range", min_value=year_min, max_value=year_max,
            value=(year_min, year_max), step=1, key="user_analysis_year_range"
        )
        selected_continent = f2.selectbox(
            "Visitor continent", continents, key="user_analysis_continent"
        )
        country_pool = sorted(
            enriched.loc[
                (enriched["Continent"].astype(str) == selected_continent)
                if selected_continent != "All" else enriched.index == enriched.index,
                "Country",
            ].dropna().astype(str).unique().tolist()
        )
        selected_country = f3.selectbox(
            "Visitor country", ["All"] + country_pool, key="user_analysis_country"
        )

    scoped = enriched.loc[enriched["VisitYear"].between(int(year_range[0]), int(year_range[1]))].copy()
    if selected_continent != "All":
        scoped = scoped[scoped["Continent"].astype(str) == selected_continent]
    if selected_country != "All":
        scoped = scoped[scoped["Country"].astype(str) == selected_country]

    if scoped.empty:
        st.warning("No visitor records match these filters. Broaden the year range or geography.")
        return

    profiles = build_visitor_profiles(scoped)
    total_users = len(profiles)
    returning = int(profiles["Visits"].ge(2).sum())
    repeat_share = returning / max(total_users, 1)
    avg_visits = float(profiles["Visits"].mean())
    avg_attractions = float(profiles["DistinctAttractions"].mean())
    avg_rating = float(profiles["AverageRating"].mean())

    render_kpi_panel(
        "Visitor population at a glance",
        [
            ("Unique visitors", f"{total_users:,}"),
            ("Returning visitors", f"{repeat_share:.1%}", f"{returning:,} visitors"),
            ("Visits per visitor", f"{avg_visits:.2f}"),
            ("Attractions per visitor", f"{avg_attractions:.2f}"),
            ("Average rating", f"{avg_rating:.2f} / 5"),
        ],
        columns=5,
        caption=(
            f"Scope: {int(year_range[0])}–{int(year_range[1])} · {selected_continent} · {selected_country}. "
            "Visitor segments are recalculated within the selected period and geography."
        ),
    )

    segment_order = ["One-time visitor", "Repeat visitor", "Frequent visitor"]
    segment_counts = (
        profiles["VisitorSegment"].value_counts().reindex(segment_order, fill_value=0)
        .rename_axis("Visitor segment").reset_index(name="Visitors")
    )
    segment_counts["Share"] = segment_counts["Visitors"] / max(total_users, 1)

    st.markdown("### 1 · Visitor segments and loyalty")
    a, b = st.columns([1, 1.25])
    with a:
        with st.container(border=True):
            st.markdown("#### Visitor frequency segments")
            fig = px.pie(
                segment_counts, names="Visitor segment", values="Visitors", hole=.62,
                color="Visitor segment",
                color_discrete_map={
                    "One-time visitor": "#70a7ff",
                    "Repeat visitor": "#39c6b4",
                    "Frequent visitor": "#efbd68",
                },
            )
            fig.update_traces(textinfo="percent+label", textposition="outside")
            render_plotly(fig, 340, panel=False)
            st.caption("One-time: 1 visit · Repeat: 2–3 visits · Frequent: 4 or more visits.")
    with b:
        with st.container(border=True):
            st.markdown("#### How often visitors return")
            frequency = profiles["Visits"].value_counts().sort_index().rename_axis("Visits per visitor").reset_index(name="Visitors")
            frequency["Visit band"] = np.where(frequency["Visits per visitor"] >= 6, "6+", frequency["Visits per visitor"].astype(str))
            frequency = frequency.groupby("Visit band", as_index=False)["Visitors"].sum()
            order = [str(x) for x in range(1, 6)] + ["6+"]
            frequency["Visit band"] = pd.Categorical(frequency["Visit band"], categories=order, ordered=True)
            frequency = frequency.sort_values("Visit band")
            fig = px.bar(frequency, x="Visit band", y="Visitors", text="Visitors", title="Unique visitors by visit count", color="Visitors", color_continuous_scale="Teal")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside")
            render_plotly(fig, 340, panel=False)

    st.markdown("### 2 · Who visits and from where")
    c, d = st.columns([1.05, 1.25])
    with c:
        with st.container(border=True):
            st.markdown("#### Visitor origins by continent")
            origin = profiles["Continent"].value_counts().rename_axis("Continent").reset_index(name="Visitors")
            fig = px.pie(origin, names="Continent", values="Visitors", hole=.58, title="Share of unique visitors")
            fig.update_traces(textinfo="percent+label")
            render_plotly(fig, 340, panel=False)
    with d:
        with st.container(border=True):
            st.markdown("#### Top visitor-origin countries")
            country_data = profiles["Country"].value_counts().head(12).rename_axis("Country").reset_index(name="Visitors")
            fig = px.bar(country_data.sort_values("Visitors"), x="Visitors", y="Country", orientation="h", text="Visitors", color="Visitors", color_continuous_scale="Blues")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            fig.update_traces(textposition="outside")
            render_plotly(fig, 390, panel=False)

    st.markdown("### 3 · Travel behaviour and satisfaction")
    e, f = st.columns(2)
    with e:
        with st.container(border=True):
            st.markdown("#### Preferred visit mode by visitor segment")
            mode_by_segment = profiles.groupby(["VisitorSegment", "MostCommonVisitMode"], observed=False).size().rename("Visitors").reset_index()
            fig = px.bar(
                mode_by_segment, x="VisitorSegment", y="Visitors", color="MostCommonVisitMode",
                barmode="stack", title="Most common visit mode in each segment",
                color_discrete_sequence=["#39c6b4", "#70a7ff", "#efbd68", "#bd8af0", "#f08a82"],
            )
            render_plotly(fig, 370, panel=False)
    with f:
        with st.container(border=True):
            st.markdown("#### Rating and exploration by segment")
            segment_summary = profiles.groupby("VisitorSegment", as_index=False).agg(
                Visitors=("Visits", "size"),
                AverageRating=("AverageRating", "mean"),
                AttractionsPerVisitor=("DistinctAttractions", "mean"),
                AverageVisits=("Visits", "mean"),
            )
            fig = px.bar(
                segment_summary, x="VisitorSegment", y="AverageRating", color="AttractionsPerVisitor",
                text=segment_summary["AverageRating"].map(lambda x: f"{x:.2f}"),
                title="Average visitor rating by segment", color_continuous_scale="Tealgrn",
                hover_data=["Visitors", "AverageVisits", "AttractionsPerVisitor"],
            )
            fig.update_traces(textposition="outside")
            fig.update_yaxes(range=[1, 5], title="Average rating / 5")
            render_plotly(fig, 370, panel=False)

    st.markdown("### 4 · What different visitor groups explore")
    seg_options = [s for s in segment_order if (profiles["VisitorSegment"] == s).any()]
    selected_segment = st.selectbox(
        "Explore attraction preferences for", ["All visitors"] + seg_options,
        key="user_analysis_segment_attractions",
    )
    segment_profiles = profiles if selected_segment == "All visitors" else profiles[profiles["VisitorSegment"] == selected_segment]
    segment_user_ids = set(segment_profiles["UserId"].astype(str))
    segment_transactions = scoped[scoped["UserId"].astype(str).isin(segment_user_ids)]
    top_attractions = segment_transactions.groupby("Attraction", as_index=False).agg(
        Transactions=("TransactionId", "nunique"),
        Visitors=("UserId", "nunique"),
        AverageRating=("Rating", "mean"),
        AttractionId=("AttractionId", "first"),
    ).sort_values(["Visitors", "Transactions"], ascending=False).head(10)

    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Most explored attractions")
            if not top_attractions.empty:
                chart = top_attractions.sort_values("Visitors")
                fig = px.bar(chart, x="Visitors", y="Attraction", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", hover_data=["Transactions", "AverageRating"], title="Visitors by attraction")
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig, 430, panel=False)
            else:
                st.info("No attraction activity is available for this segment.")
    with right:
        st.markdown("#### Featured visitor preferences")
        if not top_attractions.empty:
            for _, attraction in top_attractions.head(3).iterrows():
                with st.container(border=True):
                    photo_col, text_col = st.columns([1, 2.1], vertical_alignment="center")
                    with photo_col:
                        render_attraction_photo(attraction["AttractionId"], width=145)
                    with text_col:
                        st.markdown(f"**{escape(str(attraction['Attraction']))}**")
                        st.caption(f"{int(attraction['Visitors']):,} visitors · {float(attraction['AverageRating']):.2f}/5 average")

    st.markdown("### 5 · Segment performance summary")
    summary = profiles.groupby("VisitorSegment", as_index=False).agg(
        Visitors=("Visits", "size"),
        AverageVisits=("Visits", "mean"),
        AverageRating=("AverageRating", "mean"),
        AttractionsPerVisitor=("DistinctAttractions", "mean"),
        LeadingVisitMode=("MostCommonVisitMode", _most_common_or_unknown),
    )
    summary["VisitorShare"] = summary["Visitors"] / max(total_users, 1)
    summary = summary.rename(columns={
        "VisitorShare": "Visitor share", "AverageVisits": "Average visits",
        "AverageRating": "Average rating", "AttractionsPerVisitor": "Attractions per visitor",
        "LeadingVisitMode": "Leading visit mode",
    })
    summary["Visitor share"] = (summary["Visitor share"] * 100).round(1).astype(str) + "%"
    render_table_panel("Visitor segment performance summary", summary)

    st.markdown(
        "<div class='callout-soft'><b>Privacy and interpretation.</b> This page analyses aggregated visitor cohorts. "
        "It does not ask for, display or export individual User IDs. Visit-frequency segments describe behaviour "
        "within the selected filters and historical period; they are not demographic identities or predictions "
        "about a specific person.</div>",
        unsafe_allow_html=True,
    )


NAV_ITEMS = [
    ("Home", "⌂", "Project landing page"),
    ("Executive Overview", "▦", "Management summary and key findings"),
    ("User Analysis", "◉", "Explore visitor segments, origins and behaviour"),
    ("Tourism Explorer", "◫", "Explore destinations, visitors and trends"),
    ("Attraction Performance", "◷", "Attraction demand, satisfaction, visitor markets and business priorities"),
    ("Visit Mode Prediction", "◎", "Experimental visitor-mode signal"),
    ("Attraction Recommendations", "✦", "Explore ranked attractions"),
    ("ML Training & Results", "⌁", "Training, validation and model performance"),
]


def inject_dashboard_styles():
    """Apply a consistent executive-dashboard visual system."""
    px.defaults.template = "plotly_dark"
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #0b1220;
            --panel: #111c2e;
            --panel-2: #152238;
            --line: rgba(148, 163, 184, .17);
            --muted: #9fb0c5;
            --text: #edf4fb;
            --teal: #39c6b4;
            --blue: #70a7ff;
            --gold: #efbd68;
            --coral: #f08a82;
        }
        .stApp { background: radial-gradient(ellipse at 70% 0%, #14253c 0%, #0b1220 48%, #080e19 100%); color: var(--text); }
        [data-testid="stHeader"] { background: rgba(8, 14, 25, .55); }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container { max-width: 1580px; padding-top: 2.1rem; padding-bottom: 3.2rem; }
        h1, h2, h3 { color: #f2f7fc; letter-spacing: -.025em; }
        h1 { font-weight: 750 !important; }
        h2 { font-weight: 700 !important; }
        p, li, label { color: #d7e2ee; }
        [data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1728 0%, #0a1321 100%); border-right: 1px solid rgba(148,163,184,.16); }
        [data-testid="stSidebar"] > div:first-child { padding-top: .30rem !important; }
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .30rem !important; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #a9bad0; }
        [data-testid="stSidebar"] [data-testid="stButton"] { margin: .16rem 0; }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
            min-height: 2.72rem; border-radius: 12px; border: 1px solid rgba(148,163,184,.13);
            text-align: left; justify-content: flex-start; padding-left: .95rem;
            font-weight: 600; transition: all .18s ease; background: rgba(255,255,255,.025);
            color: #c4d2e2;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(100deg, #0f766e 0%, #166b87 100%);
            border: 1px solid rgba(75, 220, 202, .42); color: #f3fffd;
            box-shadow: 0 7px 22px rgba(8, 145, 130, .18);
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
            background: rgba(96, 165, 250, .10); border-color: rgba(96,165,250,.40); color: white;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(21,34,56,.96), rgba(15,27,45,.96));
            border: 1px solid var(--line); padding: 1rem 1.05rem; border-radius: 16px;
            box-shadow: 0 8px 26px rgba(0,0,0,.12); min-height: 112px;
        }
        /* When metrics sit inside a larger evidence panel, avoid a second card around each number. */
        div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"] {
            background:rgba(7,17,30,.12) !important;
            border:0 !important; border-radius:0 !important; box-shadow:none !important;
            min-height:unset !important; padding:.42rem .15rem !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"] + [data-testid="stMetric"] {
            border-top:1px solid rgba(148,163,184,.10) !important;
        }
        [data-testid="stMetricLabel"] { color: #9fb3ca !important; font-size: .84rem !important; }
        [data-testid="stMetricValue"] { color: #f5f9fd !important; font-size: 1.85rem !important; font-weight: 720 !important; }
        [data-testid="stMetricDelta"] { font-size: .78rem !important; }
        /* KPI hierarchy: a quiet section title followed by distinct, balanced metric cards. */
        .kpi-panel { width:100%; box-sizing:border-box; margin:.35rem 0 1.35rem; }
        .kpi-panel-heading {
            color:#e8f1fa; font-size:1.12rem; font-weight:780; letter-spacing:-.015em;
            text-transform:none; padding:0; margin:0 0 .72rem; border:0;
        }
        .kpi-panel-grid {
            display:grid; grid-template-columns:repeat(var(--kpi-columns,4),minmax(0,1fr));
            gap:.85rem; align-items:stretch;
        }
        .kpi-panel-item {
            position:relative; min-width:0; min-height:126px; box-sizing:border-box;
            display:flex; flex-direction:column; justify-content:flex-start;
            padding:1rem 1.05rem .95rem; border:1px solid rgba(137,163,194,.20);
            border-top:3px solid #39c6b4; border-radius:14px;
            background:linear-gradient(150deg,rgba(21,37,59,.98),rgba(14,27,45,.98));
            box-shadow:0 7px 20px rgba(0,0,0,.10);
            transition:transform .16s ease,border-color .16s ease,box-shadow .16s ease;
        }
        .kpi-panel-item:nth-child(4n+2) { border-top-color:#70a7ff; }
        .kpi-panel-item:nth-child(4n+3) { border-top-color:#efbd68; }
        .kpi-panel-item:nth-child(4n+4) { border-top-color:#a88bea; }
        .kpi-panel-item:nth-child(5n) { border-top-color:#e58c83; }
        .kpi-panel-item:hover {
            transform:translateY(-2px); border-color:rgba(115,221,208,.42);
            box-shadow:0 12px 28px rgba(0,0,0,.18);
        }
        .kpi-panel-label { color:#aebed0; font-size:.78rem; font-weight:650; line-height:1.4; margin-bottom:.55rem; }
        .kpi-panel-value { color:#f5f9fd; font-size:1.9rem; font-weight:790; letter-spacing:-.035em; line-height:1.1; overflow-wrap:anywhere; }
        .kpi-panel-note { color:#91a6bc; font-size:.73rem; line-height:1.45; margin-top:.55rem; }
        .kpi-panel-caption { color:#91a7c0; font-size:.77rem; line-height:1.5; margin-top:.75rem; }
        @media (max-width: 1050px) { .kpi-panel-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
        @media (max-width: 560px) { .kpi-panel-grid { grid-template-columns:1fr; } .kpi-panel-item { min-height:unset; } }
        .metric-group-heading {
            color:#c8d9e9; font-size:.72rem; font-weight:800;
            letter-spacing:.13em; text-transform:uppercase;
            padding:0 0 .55rem; margin:0 0 .5rem;
            border-bottom:1px solid rgba(148,163,184,.14);
        }
        [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] { gap: 1rem; }
        div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(17,28,46,.72); border: 1px solid var(--line); border-radius: 16px; }
        .stButton > button { border-radius: 11px; font-weight: 650; min-height: 2.65rem; }
        .stButton > button[kind="primary"] { background: linear-gradient(100deg, #0f766e, #16799a); border: 1px solid rgba(57,198,180,.45); }
        .stTabs [data-baseweb="tab-list"] { gap: .45rem; border-bottom: 1px solid var(--line); }
        .stTabs [data-baseweb="tab"] { background: rgba(21,34,56,.65); border-radius: 10px 10px 0 0; padding: .65rem 1rem; }
        .stTabs [aria-selected="true"] { background: rgba(15,118,110,.25); border-bottom: 2px solid var(--teal); }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
        [data-testid="stPlotlyChart"] {
            border:0 !important; border-radius:10px !important;
            background:transparent !important; padding:0 !important; overflow:hidden;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stPlotlyChart"] {
            border:0 !important; border-radius:10px !important;
            background:transparent !important; padding:0 !important;
        }
        /* Tables also use the surrounding evidence panel as their single frame. */
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stDataFrame"] {
            border:0 !important; border-radius:10px !important;
            background:transparent !important;
        }
        [data-testid="stAlert"] { border-radius: 13px; }
        [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: rgba(17,28,46,.55); }
        .brand-lockup { padding: .12rem .35rem .85rem .35rem !important; margin-top: -.22rem !important; }
        .brand-lockup .brand-mark { display:inline-flex; width: 2.45rem; height:2.45rem; border-radius: .85rem; align-items:center; justify-content:center; background:linear-gradient(135deg,#0f766e,#2563eb); font-size:1.25rem; margin-bottom:.55rem; box-shadow:0 6px 20px rgba(37,99,235,.22); }
        .brand-lockup .brand-title { color:#f0f7ff; font-size:1.04rem; font-weight:750; line-height:1.25; }
        .brand-lockup .brand-sub { color:#7f96b3; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; margin-top:.32rem; }
        .photo-unavailable {
            min-height: 116px; display: flex; flex-direction: column;
            align-items: center; justify-content: center; gap: 7px;
            border: 1px dashed rgba(148,163,184,.28); border-radius: 12px;
            background: rgba(17,28,46,.72); color: #9fb0c5;
            font-size: .78rem; text-align: center; padding: 12px;
        }
        .photo-unavailable-icon { font-size: 1.8rem; color: #39c6b4; }
        .attraction-photo-caption { color: #9fb0c5; font-size: .78rem; }
        .sidebar-foot { margin-top:1.4rem; border:1px solid rgba(148,163,184,.14); background:rgba(255,255,255,.025); border-radius:12px; padding:.75rem; color:#94a9c2; font-size:.75rem; line-height:1.55; }
        /* Shared framed page title: every analytical page uses the same visual anchor as Home. */
        .page-header-shell {
            position:relative; overflow:hidden; isolation:isolate;
            border:1px solid rgba(120,174,220,.25); border-radius:19px;
            padding:1.55rem 1.65rem 1.3rem; margin:.35rem 0 1.35rem;
            background:
                radial-gradient(circle at 88% 12%, rgba(45,212,191,.15), transparent 25%),
                radial-gradient(circle at 100% 100%, rgba(59,130,246,.14), transparent 30%),
                linear-gradient(125deg,#14263d 0%,#11243a 58%,#102b39 100%);
            box-shadow:0 16px 38px rgba(0,0,0,.17);
        }
        .page-header-shell::after {
            content:""; position:absolute; inset:0; z-index:-1; pointer-events:none;
            background:linear-gradient(110deg,rgba(255,255,255,.025),transparent 45%);
        }
        .page-header-kicker {
            color:#73ddd0; font-size:.69rem; font-weight:820;
            letter-spacing:.17em; text-transform:uppercase; margin:0 0 .48rem;
        }
        .page-header-title {
            color:#f5f9ff; font-size:clamp(1.7rem,3vw,2.65rem);
            line-height:1.12; letter-spacing:-.04em; font-weight:830;
            margin:0; overflow-wrap:anywhere;
        }
        .page-header-subtitle {
            color:#c0d0e2; font-size:.96rem; max-width:1120px;
            line-height:1.68; margin:.58rem 0 0;
        }
        /* Clean hierarchy: section labels are typography, not extra rectangles. */
        .section-head {
            display:block; margin:1.55rem 0 .78rem; padding:0;
            color:#eef5fb; font-weight:780; font-size:1.28rem; line-height:1.3;
            border:0; border-radius:0; background:transparent; box-shadow:none;
        }
        .stMarkdown h3 {
            display:block; margin:1.45rem 0 .72rem !important; padding:0 !important;
            color:#eef5fb !important; font-size:1.22rem !important; line-height:1.3 !important;
            font-weight:760 !important; border:0 !important; border-radius:0 !important;
            background:transparent !important; box-shadow:none !important;
        }
        .stMarkdown h4 {
            display:block; margin:.18rem 0 .72rem !important; padding:0 !important;
            color:#e7f1fa !important; font-size:1rem !important; line-height:1.35 !important;
            font-weight:740 !important; border:0 !important; border-radius:0 !important;
            background:transparent !important; box-shadow:none !important;
        }
        /* One card owns the heading, chart and caption. The Plotly canvas itself is transparent. */
        .chart-panel-heading {
            color:#eef6fd; font-size:1.03rem; font-weight:770; line-height:1.35;
            padding:.05rem 0 .62rem; margin:0 0 .42rem;
            border-bottom:1px solid rgba(120,174,220,.14);
        }
        .chart-panel-caption {
            color:#9fb3c8; font-size:.79rem; line-height:1.55;
            border-top:1px solid rgba(120,174,220,.12); margin-top:.42rem; padding-top:.52rem;
        }
        .chart-panel-kicker {
            color:#73ddd0; font-size:.66rem; font-weight:800;
            letter-spacing:.13em; text-transform:uppercase; margin-bottom:.3rem;
        }
        .section-note { color:#91a5bc; font-size:.86rem; margin-top:-.35rem; margin-bottom:.9rem; }
        .hero-shell { position:relative; overflow:hidden; border-radius:24px; padding:2.25rem 2.35rem; border:1px solid rgba(120,174,220,.25); background:radial-gradient(circle at 82% 18%,rgba(45,212,191,.22),transparent 28%),radial-gradient(circle at 98% 90%,rgba(59,130,246,.23),transparent 30%),linear-gradient(125deg,#14273d 0%,#11243a 52%,#102b39 100%); box-shadow:0 22px 55px rgba(0,0,0,.22); }
        .hero-kicker { color:#6ee7d6; font-size:.73rem; font-weight:800; letter-spacing:.17em; text-transform:uppercase; }
        .hero-title { color:#f4f9ff; font-size:clamp(2rem,4vw,3.55rem); line-height:1.08; letter-spacing:-.045em; font-weight:820; margin:.85rem 0 .85rem; max-width:850px; }
        .hero-title span { color:#73ddd0; }
        .hero-copy { color:#c0d0e2; font-size:1.02rem; line-height:1.7; max-width:790px; margin-bottom:1.3rem; }
        .hero-chip-row { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.1rem; }
        .hero-chip { display:inline-block; padding:.42rem .7rem; border-radius:999px; background:rgba(8,17,31,.38); border:1px solid rgba(187,218,244,.18); color:#d5e6f4; font-size:.76rem; }
        .hero-side { height:100%; min-height:210px; border:1px solid rgba(180,220,241,.18); border-radius:18px; padding:1.1rem; background:rgba(5,16,30,.30); backdrop-filter:blur(8px); }
        .hero-side-label { color:#8ca9c3; font-size:.72rem; text-transform:uppercase; letter-spacing:.13em; }
        .hero-side-value { color:#f5fbff; font-weight:780; font-size:2rem; margin:.45rem 0 .2rem; }
        .hero-side-copy { color:#b6c8d9; font-size:.84rem; line-height:1.55; }
        .section-head { margin:1.55rem 0 .78rem; padding:0; color:#eef5fb; font-weight:780; font-size:1.28rem; border:0; background:transparent; box-shadow:none; }
        .section-note { color:#91a5bc; font-size:.86rem; margin-top:-.45rem; margin-bottom:.9rem; }
        .insight-card { min-height:150px; border:1px solid rgba(148,163,184,.17); border-radius:16px; padding:1.05rem 1.1rem; background:linear-gradient(150deg,rgba(21,34,56,.93),rgba(13,25,42,.92)); }
        .insight-label { color:#8ea5be; font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; font-weight:750; }
        .insight-value { color:#f4f8fc; font-size:1.45rem; font-weight:760; margin:.38rem 0; }
        .insight-copy { color:#aebfd1; font-size:.84rem; line-height:1.55; }
        .callout-soft { border:1px solid rgba(57,198,180,.22); background:rgba(15,118,110,.10); border-radius:14px; padding:1rem 1.15rem; color:#c6e8e4; line-height:1.6; }
        .callout-warn { border:1px solid rgba(239,189,104,.28); background:rgba(180,115,31,.12); border-radius:14px; padding:1rem 1.15rem; color:#f4d9a8; line-height:1.6; }
        .result-card { border:1px solid rgba(111,167,255,.25); background:linear-gradient(145deg,rgba(21,43,69,.96),rgba(16,31,51,.96)); border-radius:18px; padding:1.25rem 1.35rem; }
        .result-eyebrow { color:#91b8e4; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; font-weight:750; }
        .result-number { color:#f4f9ff; font-size:2.45rem; font-weight:820; line-height:1.1; margin:.35rem 0; }
        .result-caption { color:#a9bdd2; font-size:.86rem; line-height:1.55; }
        .rec-result-card { display:grid; grid-template-columns:3.1rem minmax(0,1fr) auto; gap:1rem; align-items:start; padding:1.15rem 1.2rem; margin:.7rem 0; border:1px solid rgba(148,163,184,.18); border-radius:17px; background:linear-gradient(145deg,rgba(21,34,56,.96),rgba(12,23,39,.96)); box-shadow:0 9px 28px rgba(0,0,0,.13); }
        .rec-rank { display:flex; align-items:center; justify-content:center; width:2.55rem; height:2.55rem; border-radius:13px; background:linear-gradient(135deg,rgba(15,118,110,.42),rgba(22,107,135,.42)); border:1px solid rgba(57,198,180,.32); color:#a5f3e8; font-weight:850; font-size:1rem; }
        .rec-title { color:#f3f8fe; font-size:1.1rem; font-weight:760; margin:.05rem 0 .24rem; }
        .rec-category { display:inline-block; color:#8de4d9; font-size:.75rem; font-weight:700; letter-spacing:.04em; margin-bottom:.3rem; }
        .rec-address { color:#a5b7ca; font-size:.81rem; margin-bottom:.65rem; line-height:1.4; }
        .rec-evidence { font-size:.8rem; line-height:1.5; margin-bottom:.35rem; }
        .evidence-observed { color:#9be5c1; }
        .evidence-catalogue { color:#f2cf91; }
        .rec-basis { color:#849bb4; font-size:.74rem; }
        .rec-score-wrap { min-width:6.6rem; text-align:right; padding:.35rem .2rem 0 .7rem; border-left:1px solid rgba(148,163,184,.15); }
        .rec-score-label { color:#8299b2; font-size:.63rem; letter-spacing:.1em; font-weight:800; }
        .rec-score { color:#eef8ff; font-size:1.45rem; font-weight:800; margin:.25rem 0; }
        .rec-score-note { color:#8299b2; font-size:.68rem; }
        .small-muted { color:#91a5bc; font-size:.8rem; }
        @media (max-width: 780px) { .rec-result-card { grid-template-columns:2.6rem minmax(0,1fr); } .rec-score-wrap { grid-column:2; display:flex; gap:.45rem; align-items:baseline; text-align:left; border-left:0; border-top:1px solid rgba(148,163,184,.15); padding:.55rem 0 0; min-width:0; } .rec-score { font-size:1.1rem; } }
        @media (max-width: 800px) { .hero-shell { padding:1.45rem; } .block-container { padding-left:1rem; padding-right:1rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_page(page_name: str):
    st.session_state["active_page"] = page_name


def render_sidebar():
    """Render the persistent sidebar navigation and project identity."""
    pages = [
        ("Home", "⌂  Home", "Project introduction and structure"),
        ("Executive Overview", "▦  Executive Overview", "Management summary"),
        ("User Analysis", "◉  User Analysis", "Visitor segments and behaviour"),
        ("Tourism Explorer", "◫  Tourism Explorer", "Explore historical records"),
        ("Attraction Performance", "◷  Attraction Performance", "Attraction business insights"),
        ("Visit Mode Prediction", "◎  Visit Mode Prediction", "Experimental visit-mode signals"),
        ("Attraction Recommendations", "✦  Attraction Recommendations", "Ranked attraction suggestions"),
        ("ML Training & Results", "⌁  ML Training & Results", "Training and model evaluation"),
    ]
    if st.session_state.get("active_page") == "Attraction Rating Prediction":
        st.session_state["active_page"] = "Attraction Performance"
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-mark">🌍</div>
              <div class="brand-title">Tourism Experience<br>Analytics</div>
              <div class="brand-sub">Visitor intelligence workspace</div>
            </div>
            <div style="color:#8ea5be;font-size:.69rem;font-weight:800;letter-spacing:.15em;text-transform:uppercase;margin:.25rem .35rem .55rem">Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        active_page = st.session_state["active_page"]
        for page_name, label, help_text in pages:
            if st.button(
                label,
                key=f"sidebar_nav_{page_name.lower().replace(' ', '_').replace('&', 'and')}",
                type="primary" if active_page == page_name else "secondary",
                width="stretch",
                help=help_text,
            ):
                set_page(page_name)
                st.rerun()
        st.markdown(
            """
            <div class="sidebar-foot">
              <b style="color:#c6d8e9">RESEARCH PROTOTYPE</b><br>
              Historical data: 2013–2022<br>
              52.9K transactions · 33.5K visitors<br>
              Use the sidebar buttons to move between project sections.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return st.session_state["active_page"]



def render_page_header(kicker: str, title: str, subtitle: str):
    """Render a shared framed title panel for every non-Home workspace page."""
    st.markdown(
        f"""
        <section class="page-header-shell" aria-label="Page introduction">
          <div class="page-header-kicker">{escape(str(kicker))}</div>
          <h1 class="page-header-title">{escape(str(title))}</h1>
          <p class="page-header-subtitle">{escape(str(subtitle))}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_plotly(fig, height=None, *, panel=True, title=None, caption=None):
    """Render a chart with its title and supporting note in one framed panel.

    Set panel=False only when the chart is already inside a bordered Streamlit
    container that also owns its heading and supporting content.
    """
    plot_title = title or getattr(getattr(fig.layout, "title", None), "text", None)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d8e5f2", "family": "Arial"},
        title={"font": {"color": "#eef5fc", "size": 16}},
        margin={"l": 18, "r": 18, "t": 42 if panel else 58, "b": 18},
        hoverlabel={"bgcolor": "#17263b", "font": {"color": "#f4f8fc"}},
    )
    if height:
        fig.update_layout(height=height)

    if panel:
        # Move Plotly's title into the Streamlit panel header so the heading,
        # visualization and explanatory note share one visible rectangle.
        fig.update_layout(title=None)
        with st.container(border=True):
            if plot_title:
                st.markdown(
                    f"<div class='chart-panel-heading'>{escape(str(plot_title))}</div>",
                    unsafe_allow_html=True,
                )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            if caption:
                st.markdown(
                    f"<div class='chart-panel-caption'>{escape(str(caption))}</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if caption:
            st.caption(caption)


def render_table_panel(title, data, *, caption=None, height=None, hide_index=True):
    """Keep a table's title, data and note together in a bordered panel."""
    with st.container(border=True):
        st.markdown(
            f"<div class='chart-panel-heading'>{escape(str(title))}</div>",
            unsafe_allow_html=True,
        )
        # Streamlit rejects ``height=None``. Only pass the height option when
        # the caller explicitly requests a fixed/managed table height.
        dataframe_kwargs = {"width": "stretch", "hide_index": hide_index}
        if height is not None:
            dataframe_kwargs["height"] = height
        st.dataframe(data, **dataframe_kwargs)
        if caption:
            st.markdown(
                f"<div class='chart-panel-caption'>{escape(str(caption))}</div>",
                unsafe_allow_html=True,
            )


def render_kpi_panel(title, items, *, caption=None, columns=4):
    """Render a titled KPI group as one self-contained visual rectangle.

    Each item is (label, value) or (label, value, supporting_note). The HTML
    layout deliberately avoids nested Streamlit metric cards so the heading,
    labels, values and notes all live inside one shared frame.
    """
    cells = []
    for item in items:
        label, value = item[0], item[1]
        note = item[2] if len(item) > 2 else ""
        note_html = (
            f"<div class='kpi-panel-note'>{escape(str(note))}</div>" if note else ""
        )
        cells.append(
            "<div class='kpi-panel-item'>"
            f"<div class='kpi-panel-label'>{escape(str(label))}</div>"
            f"<div class='kpi-panel-value'>{escape(str(value))}</div>"
            f"{note_html}"
            "</div>"
        )

    column_count = max(1, min(int(columns), max(len(cells), 1)))
    caption_html = (
        f"<div class='kpi-panel-caption'>{escape(str(caption))}</div>" if caption else ""
    )
    html = (
        "<section class='kpi-panel' role='group' aria-label='"
        f"{escape(str(title))}'>"
        f"<div class='kpi-panel-heading'>{escape(str(title))}</div>"
        f"<div class='kpi-panel-grid' style='--kpi-columns:{column_count}'>"
        f"{''.join(cells)}"
        "</div>"
        f"{caption_html}"
        "</section>"
    )
    st.markdown(html, unsafe_allow_html=True)

def comparison_cohort(enriched: pd.DataFrame, continent: str, country: str, minimum_rows: int = 30):
    """Return a sufficiently sized geographic cohort for descriptive context."""
    cohort = enriched.loc[enriched["Country"].astype(str) == str(country)].copy()
    if len(cohort) < minimum_rows:
        cohort = enriched.loc[enriched["Continent"].astype(str) == str(continent)].copy()
        label = f"{continent} visitor history"
    else:
        label = f"{country} visitor history"
    return cohort, label


def render_recommendation_card(rank: int, item: pd.Series):
    """Show an ID-matched attraction image beside its ranking and evidence."""
    name = str(item.get("Attraction", "Unnamed attraction"))
    category = str(item.get("AttractionCategory", "Unclassified"))
    address = str(item.get("AttractionAddress", "Location not supplied"))
    attraction_id = str(item.get("AttractionId", ""))
    score = float(item.get("RelevanceScore", 0.0))
    interactions = int(item.get("HistoricalInteractions", 0) or 0)
    average = item.get("HistoricalAverageRating")
    if interactions > 0 and pd.notna(average):
        evidence = f"{float(average):.2f}/5 observed average · {interactions:,} historical ratings"
        evidence_prefix = "Historical evidence"
    else:
        evidence = "No direct rating history · ranked using catalogue and similarity signals"
        evidence_prefix = "Evidence"
    basis = "Comparable visitor preferences + content"

    with st.container(border=True):
        photo_col, detail_col, score_col = st.columns([1.05, 4.6, 1.15], vertical_alignment="center")
        with photo_col:
            render_attraction_photo(attraction_id, width=170, caption=f"Attraction ID {attraction_id}")
        with detail_col:
            st.markdown(f"**#{rank:02d} · {name}**")
            st.caption(f"{category}  |  {address}")
            st.markdown(f"{evidence_prefix}: {evidence}")
            st.caption(f"Ranking basis: {basis}")
        with score_col:
            st.metric("Relative score", f"{score:.3f}")
            st.caption("Within this shortlist")


def render_home(enriched: pd.DataFrame, catalogue: pd.DataFrame):
    """Render a project-oriented landing page; deliberately contains no charts."""
    years = pd.to_numeric(enriched["VisitYear"], errors="coerce").dropna().astype(int)
    year_min = int(years.min()) if not years.empty else 2013
    year_max = int(years.max()) if not years.empty else 2022
    transaction_count = int(enriched["TransactionId"].nunique()) if "TransactionId" in enriched else len(enriched)
    visitor_count = int(enriched["UserId"].nunique())
    catalogue_count = int(catalogue["AttractionId"].nunique()) if "AttractionId" in catalogue else len(catalogue)
    rated_attractions = int(enriched["AttractionId"].nunique())

    # Landing-page-only styles: consistent with the rest of the navy/teal workspace.
    st.markdown(
        """
        <style>
        .home-hero { position:relative; overflow:hidden; border:1px solid rgba(121,174,220,.24);
          border-radius:23px; padding:2.35rem 2.5rem; margin:.15rem 0 1.55rem;
          background:radial-gradient(circle at 88% 10%,rgba(45,212,191,.17),transparent 25%),
          radial-gradient(circle at 100% 100%,rgba(59,130,246,.18),transparent 32%),
          linear-gradient(125deg,#14263d 0%,#102136 58%,#102b39 100%);
          box-shadow:0 20px 52px rgba(0,0,0,.18); }
        .home-hero-kicker { color:#73ddd0; font-size:.72rem; font-weight:800; letter-spacing:.17em; text-transform:uppercase; }
        .home-hero-title { color:#f5f9ff; font-size:clamp(2.05rem,4vw,3.45rem); line-height:1.06;
          letter-spacing:-.045em; font-weight:850; margin:.8rem 0 .85rem; max-width:960px; }
        .home-hero-title span { color:#76dfd2; }
        .home-hero-copy { color:#c0d0e2; font-size:1.02rem; line-height:1.75; max-width:900px; }
        .home-meta-row { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.25rem; }
        .home-meta { border:1px solid rgba(187,218,244,.18); background:rgba(7,17,31,.34); color:#d5e6f4;
          border-radius:999px; padding:.42rem .75rem; font-size:.76rem; }
        .home-section-title { color:#f0f6fc; font-size:1.3rem; font-weight:780; letter-spacing:-.02em; margin:1.55rem 0 .28rem; }
        .home-section-copy { color:#9fb2c8; font-size:.88rem; line-height:1.65; margin-bottom:.85rem; }
        .home-card { height:100%; border:1px solid rgba(148,163,184,.17); border-radius:15px;
          background:linear-gradient(150deg,rgba(21,34,56,.9),rgba(12,23,39,.9)); padding:1.05rem 1.1rem; }
        .home-card-kicker { color:#69d8ca; font-size:.68rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
        .home-card-title { color:#f1f6fc; font-size:1.03rem; font-weight:760; margin:.36rem 0 .4rem; }
        .home-card-copy { color:#aebfd1; font-size:.83rem; line-height:1.58; }
        .home-step { border-left:2px solid rgba(57,198,180,.65); padding:.2rem 0 .25rem .85rem; min-height:105px; }
        .home-step-num { color:#66d6c8; font-size:.7rem; font-weight:850; letter-spacing:.12em; }
        .home-step-title { color:#eff6fd; font-weight:760; margin:.22rem 0; }
        .home-step-copy { color:#9fb2c8; font-size:.81rem; line-height:1.52; }
        .home-structure { border:1px solid rgba(148,163,184,.19); border-radius:14px; background:#0b1422;
          color:#c6d6e6; padding:1.1rem 1.25rem; font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
          font-size:.78rem; line-height:1.65; white-space:pre; overflow-x:auto; }
        .home-note { border:1px solid rgba(239,189,104,.25); background:rgba(180,115,31,.10);
          border-radius:13px; color:#f1d8aa; padding:.95rem 1.05rem; font-size:.84rem; line-height:1.62; }
        .home-workspace-heading { color:#f0f6fc; font-size:1.28rem; font-weight:780; letter-spacing:-.02em; margin:.2rem 0 .25rem; }
        .home-workspace-copy { color:#9fb2c8; font-size:.88rem; line-height:1.6; margin-bottom:.8rem; }
        /* Whole-card click target: overlay the native Streamlit button on the visual card. */
        [class*="st-key-home_workspace_card_"] {
          position:relative !important; display:block !important;
          min-height:196px !important; height:100% !important; isolation:isolate !important;
        }
        [class*="st-key-home_workspace_card_"] [data-testid="stVerticalBlock"] {
          position:relative !important; min-height:196px !important; height:100% !important;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-card {
          box-sizing:border-box; display:flex; flex-direction:column; position:relative;
          min-height:196px; height:100%; padding:1.15rem 1.2rem 1.05rem;
          border:1px solid rgba(148,163,184,.20); border-radius:18px;
          background:linear-gradient(150deg,rgba(21,34,56,.97),rgba(12,23,39,.97));
          box-shadow:0 8px 22px rgba(0,0,0,.13);
          transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease, background .22s ease;
          pointer-events:none;
        }
        [class*="st-key-home_workspace_card_"]:hover .home-workspace-card {
          transform:translateY(-6px) scale(1.012);
          border-color:rgba(57,198,180,.78);
          background:linear-gradient(150deg,rgba(24,48,72,.99),rgba(13,43,53,.99));
          box-shadow:0 18px 36px rgba(0,0,0,.32), 0 0 0 1px rgba(57,198,180,.14), 0 0 22px rgba(45,212,191,.12);
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-card-top {
          display:flex; align-items:center; justify-content:space-between; gap:.8rem;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-kicker {
          color:#69d8ca; font-size:.68rem; font-weight:850; letter-spacing:.14em; text-transform:uppercase;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-icon {
          color:#75ddd0; font-size:1.2rem; font-weight:800; opacity:.9;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-title {
          color:#f1f6fc; font-size:1.1rem; font-weight:780; line-height:1.3;
          margin:.72rem 0 .5rem;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-copy {
          color:#aebfd1; font-size:.84rem; line-height:1.58; margin:0;
        }
        [class*="st-key-home_workspace_card_"] .home-workspace-footer {
          display:flex; align-items:center; justify-content:space-between;
          margin-top:auto; padding-top:.9rem; color:#75ddd0; font-size:.73rem;
          font-weight:800; letter-spacing:.07em; text-transform:uppercase;
        }
        /* The keyed Streamlit element container (not just its inner button) must be
           absolute; otherwise Streamlit reserves a separate visible button row. */
        [class*="st-key-home_workspace_card_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
          position:absolute !important; inset:0 !important; z-index:30 !important;
          width:100% !important; height:100% !important; min-height:196px !important;
          margin:0 !important; padding:0 !important; pointer-events:auto !important;
        }
        [class*="st-key-home_workspace_card_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) [data-testid="stButton"],
        [class*="st-key-home_workspace_card_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) [data-testid="stButton"] > div {
          position:absolute !important; inset:0 !important; width:100% !important; height:100% !important;
          margin:0 !important; padding:0 !important;
        }
        [class*="st-key-home_workspace_card_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) button {
          position:absolute !important; inset:0 !important; box-sizing:border-box !important;
          display:block !important; width:100% !important; height:100% !important; min-height:196px !important;
          padding:0 !important; margin:0 !important; border:0 !important; border-radius:18px !important;
          opacity:0 !important; color:transparent !important; background:transparent !important;
          box-shadow:none !important; cursor:pointer !important;
        }
        [class*="st-key-home_workspace_card_"]:has([data-testid="stButton"] button:focus-visible) .home-workspace-card {
          outline:3px solid rgba(57,198,180,.95); outline-offset:4px;
        }
        @media (prefers-reduced-motion: reduce) {
          [class*="st-key-home_workspace_card_"] .home-workspace-card { transition:none; }
          [class*="st-key-home_workspace_card_"]:hover .home-workspace-card { transform:none; }
        }
        .page-subtitle { margin-top:.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <section class="home-hero">
          <div class="home-hero-kicker">PROJECT OVERVIEW · HISTORICAL TOURISM DATA · {year_min}–{year_max}</div>
          <div class="home-hero-title">Tourism Experience Analytics<br><span>From visitor records to destination insight.</span></div>
          <div class="home-hero-copy">
            This project studies how people travel, which attractions they visit and how they rate those experiences.
            It combines data engineering, exploratory analytics, supervised machine learning and attraction
            recommendation methods in one reproducible research and decision-support workspace.
          </div>
          <div class="home-meta-row">
            <span class="home-meta">Descriptive tourism analytics</span>
            <span class="home-meta">Rating regression</span>
            <span class="home-meta">Visit-mode classification</span>
            <span class="home-meta">Attraction recommendation</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # Each card has semantic, separately laid-out visual content plus a transparent
    # native Streamlit button overlay. Clicking anywhere on the card updates the
    # existing in-app page state; it does not navigate to another URL or tab.
    st.markdown(
        "<div class='home-workspace-heading'>Explore the workspace</div>"
        "<div class='home-workspace-copy'>Choose a section based on the question you want to answer.</div>",
        unsafe_allow_html=True,
    )
    workspace_cards = [
        ("Executive Overview", "▦", "WORKSPACE 01", "Management summary", "Review visitor demand, origin markets, attraction performance and model readiness."),
        ("User Analysis", "◉", "WORKSPACE 02", "User analysis", "Understand visitor segments, repeat behaviour, travel preferences and origin markets."),
        ("Tourism Explorer", "◫", "WORKSPACE 03", "Tourism explorer", "Filter historical records by visitor origin, trip purpose, attraction and year."),
        ("Attraction Performance", "◷", "WORKSPACE 04", "Attraction performance", "Assess attraction demand, observed satisfaction, audience mix and management priorities."),
        ("Visit Mode Prediction", "◎", "WORKSPACE 05", "Visit-mode assessment", "Review experimental visit-mode signals alongside actual historical visitor patterns."),
        ("Attraction Recommendations", "✦", "WORKSPACE 06", "Attraction discovery", "Explore ranked attraction suggestions, photographs and the evidence behind each result."),
        ("ML Training & Results", "⌁", "WORKSPACE 07", "ML training & results", "Inspect candidate algorithms, cross-validation, holdout metrics and recommendation benchmarks."),
    ]
    for row_start in range(0, len(workspace_cards), 3):
        card_cols = st.columns(3, gap="medium")
        row_items = workspace_cards[row_start:row_start + 3]
        for offset, (col, (page_name, icon, kicker, title, description)) in enumerate(zip(card_cols, row_items)):
            card_index = row_start + offset
            with col:
                # The container provides the hover surface; its inner native button
                # is positioned as a transparent full-card click target.
                with st.container(key=f"home_workspace_card_{card_index}"):
                    card_html = (
                        "<div class='home-workspace-card' aria-hidden='true'>"
                        "<div class='home-workspace-card-top'>"
                        f"<span class='home-workspace-kicker'>{escape(kicker)}</span>"
                        f"<span class='home-workspace-icon'>{escape(icon)}</span>"
                        "</div>"
                        f"<div class='home-workspace-title'>{escape(title)}</div>"
                        f"<p class='home-workspace-copy'>{escape(description)}</p>"
                        "<div class='home-workspace-footer'><span>Explore workspace</span><span>↗</span></div>"
                        "</div>"
                    )
                    st.markdown(card_html, unsafe_allow_html=True)
                    st.button(
                        " ",
                        key=f"home_workspace_overlay_{card_index}",
                        on_click=set_page,
                        args=(page_name,),
                        type="secondary",
                        width="stretch",
                        help=f"Open {page_name}",
                    )

    st.markdown("<div class='home-section-title'>Project brief</div><div class='home-section-copy'>The business problem, analytical scope and intended use of the application.</div>", unsafe_allow_html=True)
    brief_left, brief_right = st.columns([1.2, 1], gap="large")
    with brief_left:
        with st.container(border=True):
            st.markdown("#### Why this project exists")
            st.write(
                "Tourism organisations collect large volumes of visit and feedback records, but those records "
                "are useful only when they are converted into clear evidence. This workspace brings visitor "
                "origin, trip context, attraction information and ratings together so destination teams can "
                "understand demand, compare visitor groups and explore where decision-support models may help."
            )
            st.markdown("**Primary business question**")
            st.write(
                "What can historical visitor behaviour tell us about tourism demand, attraction experience "
                "and the attractions that may be relevant to different visitor groups?"
            )
    with brief_right:
        with st.container(border=True):
            st.markdown("#### Intended users")
            st.markdown(
                "- **Destination management teams** — understand visitor origins, demand and seasonality.\n"
                "- **Attraction operators** — review observed ratings, visitor mix and experience signals.\n"
                "- **Tourism analysts** — explore cleaned data, segment behaviour and model evaluation.\n"
                "- **Researchers and students** — inspect a documented, reproducible analytics workflow."
            )

    st.markdown("<div class='home-section-title'>What the project delivers</div><div class='home-section-copy'>Four connected analytical outcomes, each designed for a different business question.</div>", unsafe_allow_html=True)
    objective_cards = [
        ("01 · UNDERSTAND", "Visitor and destination analytics", "Describe visitor origins, visit modes, attraction demand, rating patterns and changes across the observed years."),
        ("02 · MEASURE", "Attraction experience", "Compare actual visitor feedback, rating volume, audience composition and demand across attractions and cohorts."),
        ("03 · EXPERIMENT", "Predictive modelling", "Benchmark rating regression and visit-mode classification models using grouped validation and a separate user holdout."),
        ("04 · DISCOVER", "Personalized attraction ranking", "Rank relevant attractions from visitor history or an anonymous visitor cohort, combining collaborative and content signals."),
    ]
    cols = st.columns(4, gap="medium")
    for col, (kicker, title, copy) in zip(cols, objective_cards):
        with col:
            st.markdown(
                f"<div class='home-card'><div class='home-card-kicker'>{kicker}</div>"
                f"<div class='home-card-title'>{title}</div><div class='home-card-copy'>{copy}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='home-section-title'>End-to-end project workflow</div><div class='home-section-copy'>The application follows a traceable path from supplied source files to analysis and model outputs.</div>", unsafe_allow_html=True)
    workflow = [
        ("01", "Source data", "Transaction, visitor, visit-mode, attraction and geography workbooks are brought into a common project structure."),
        ("02", "Cleaning and integration", "Keys, missing values, categories and data types are standardized before related tables are joined."),
        ("03", "Exploratory analysis", "Visitor distribution, attraction popularity, satisfaction and geographic patterns are examined."),
        ("04", "Feature preparation", "Visitor origin, visit context, attraction attributes and historical fields are prepared for modelling."),
        ("05", "Model evaluation", "Candidate algorithms are compared with user-aware folds; selected models are checked on held-out users."),
        ("06", "Decision workspace", "Streamlit pages expose descriptive findings, attraction insights, recommendations and model evidence."),
    ]
    for row_start in (0, 3):
        cols = st.columns(3, gap="large")
        for col, (number, title, copy) in zip(cols, workflow[row_start:row_start + 3]):
            with col:
                st.markdown(
                    f"<div class='home-step'><div class='home-step-num'>STEP {number}</div>"
                    f"<div class='home-step-title'>{title}</div><div class='home-step-copy'>{copy}</div></div>",
                    unsafe_allow_html=True,
                )

    st.markdown("<div class='home-section-title'>Dataset and analytical scope</div><div class='home-section-copy'>A factual summary of the data currently available to the project.</div>", unsafe_allow_html=True)
    scope_left, scope_right = st.columns([1, 1.15], gap="large")
    with scope_left:
        scope_table = pd.DataFrame([
            ("Historical period", f"{year_min}–{year_max}"),
            ("Visit transactions", f"{transaction_count:,}"),
            ("Unique visitors", f"{visitor_count:,}"),
            ("Attraction catalogue", f"{catalogue_count:,}"),
            ("Attractions with observed ratings", f"{rated_attractions:,}"),
            ("Visit-mode categories", str(enriched["VisitMode"].nunique())),
            ("Rating scale", "1 to 5"),
        ], columns=["Data element", "Current project scope"])
        render_table_panel("Dataset coverage at a glance", scope_table)
    with scope_right:
        with st.container(border=True):
            st.markdown("#### Source information represented")
            st.markdown(
                "- **Transactions:** visitor, attraction, visit year/month, visit mode and rating.\n"
                "- **Visitor geography:** continent, region, country and city identifiers.\n"
                "- **Attraction catalogue:** attraction name, location and attraction category.\n"
                "- **Reference tables:** visit-mode labels, attraction types and geographic names."
            )
            st.markdown("#### Important coverage boundary")
            st.write(
                f"Only {rated_attractions:,} of {catalogue_count:,} catalogue attractions have direct historical "
                "transaction ratings. Recommendations for other catalogue entries rely on available content "
                "signals, not observed rating history."
            )

    st.markdown("<div class='home-section-title'>Machine-learning workbench</div><div class='home-section-copy'>The notebook and training pipeline compare multiple approaches rather than assuming one algorithm is best for every task.</div>", unsafe_allow_html=True)
    ml_left, ml_right = st.columns([1.05, 1], gap="large")
    with ml_left:
        with st.container(border=True):
            st.markdown("#### Candidate experiments")
            st.markdown(
                "- **Rating regression:** 12 candidates, including linear models, tree ensembles, support-vector methods, CatBoost, XGBoost and LightGBM.\n"
                "- **Visit-mode classification:** 11 candidates, including linear classifiers, tree ensembles, support-vector methods and boosting libraries.\n"
                "- **Attraction recommendation:** 6 strategies across popularity, content-based, collaborative, matrix-factorization and hybrid approaches."
            )
    with ml_right:
        with st.container(border=True):
            st.markdown("#### Current selected methods")
            selection_rows = pd.DataFrame([
                ("Rating estimate", "LightGBM", "Experimental; held-out R² is modest."),
                ("Visit-mode signal", "HistGradientBoosting", "Experimental; test accuracy is below the majority baseline."),
                ("Attraction ranking", "Hybrid", "Selected to balance ranking quality and catalogue coverage."),
            ], columns=["Task", "Selected method", "Interpretation"])
            st.dataframe(selection_rows, hide_index=True, width="stretch")
            st.caption("Detailed fold scores, final test metrics, class-level diagnostics and recommendation comparisons are in ML Training & Results.")

    st.markdown("<div class='home-section-title'>Project structure</div><div class='home-section-copy'>Where the main application, reusable code, data, models and evidence live.</div>", unsafe_allow_html=True)
    structure = """Tourism_Experience_Analytics_Final/
├── app.py                    # Streamlit application and navigation
├── train.py                  # End-to-end data and model training entry point
├── run_app.bat               # Windows application launcher
├── requirements.txt          # Reproducible Python dependencies
├── notebooks/
│   ├── Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb
│   └── archive/               # Earlier notebook retained for reference
├── src/
│   ├── tourism_pipeline.py    # Shared preprocessing and recommendation logic
│   ├── model_tournament.py    # Regression/classification experiments
│   ├── recommender_tournament.py
│   ├── model_tournament_worker.py
│   └── business_insights.py
├── data/
│   ├── raw/                   # Original source workbooks
│   ├── source_archives/        # Supplied source ZIP files
│   └── processed/              # Cleaned and joined analytical datasets
├── artifacts/                 # Fitted models and recommender assets
├── reports/                   # EDA, CV, test and recommendation evidence
├── database/                  # SQLite analytical database
├── sql/                       # Schema and example analysis queries
├── scripts/                   # Verification and utility scripts
├── tests/                     # Automated project tests
└── images/                    # Attraction photos named by AttractionId"""
    st.markdown(f"<div class='home-structure'>{escape(structure)}</div>", unsafe_allow_html=True)

    st.markdown("<div class='home-section-title'>Technology stack</div><div class='home-section-copy'>Core tools used to prepare data, train models, evaluate recommendations and present results.</div>", unsafe_allow_html=True)
    tech = [
        ("Python", "Core language and project orchestration"),
        ("Pandas · NumPy · SciPy", "Data preparation, aggregation and numerical operations"),
        ("Scikit-learn", "Pipelines, preprocessing, validation and baseline models"),
        ("LightGBM · XGBoost · CatBoost", "Gradient-boosted model candidates"),
        ("Streamlit · Plotly", "Interactive analytics application and visual reporting"),
        ("SQLite · Joblib", "Local analytical database and saved model artifacts"),
    ]
    tech_cols = st.columns(3, gap="medium")
    for col, (name, description) in zip(tech_cols, tech):
        with col:
            st.markdown(
                f"<div class='home-card' style='min-height:108px;margin-bottom:.65rem'>"
                f"<div class='home-card-title'>{name}</div><div class='home-card-copy'>{description}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown(
        "<div class='home-note'><b>How to interpret the results.</b> This is a historical research and decision-support prototype, "
        "not a live booking or revenue system. The rating model has modest explanatory power, and visit-mode accuracy "
        "does not exceed the majority-class baseline. Use observed visitor and attraction evidence as the primary basis "
        "for business interpretation; treat predictive outputs as experiments. The source data does not include age, "
        "gender, income, revenue or booking-conversion fields.</div>",
        unsafe_allow_html=True,
    )


def render_executive_overview(enriched: pd.DataFrame, catalogue: pd.DataFrame):
    render_page_header(
        "MANAGEMENT BRIEFING",
        "Executive Overview",
        "A decision-oriented view of visitor demand, attraction performance, geographic concentration, data coverage and the readiness of the predictive models.",
    )
    visitors_per_user = enriched.groupby("UserId").size()
    single_visit_share = float((visitors_per_user == 1).mean())
    mode_counts = enriched["VisitMode"].value_counts()
    country_counts = enriched["Country"].value_counts()
    attraction_counts = enriched["Attraction"].value_counts()
    attraction_summary = enriched.groupby("Attraction", as_index=False).agg(
        Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"), UniqueVisitors=("UserId", "nunique")
    )
    top_attraction_row = attraction_summary.sort_values("Transactions", ascending=False).iloc[0]
    avg_rating = float(enriched["Rating"].mean())
    positive_share = float((enriched["Rating"] >= 4).mean())
    observed_ids = enriched["AttractionId"].nunique()
    coverage = observed_ids / max(len(catalogue), 1)
    year_min = int(enriched["VisitYear"].min())
    year_max = int(enriched["VisitYear"].max())

    metrics_path = ROOT / "reports" / "model_metrics.json"
    model_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    rec_path = ROOT / "reports" / "recommendation_metrics.json"
    rec_metrics = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    rating_test = model_metrics.get("regression", {}).get("final_test", {})
    mode_test = model_metrics.get("classification", {}).get("final_test", {})
    class_dist = mode_test.get("class_distribution", {})
    majority_baseline = max(class_dist.values()) / max(mode_test.get("rows", 1), 1) if class_dist else float(mode_counts.max() / len(enriched))
    rec_hybrid = next((r for r in rec_metrics.get("comparison", []) if r.get("Model") == rec_metrics.get("best_model", "Hybrid")), {})

    render_kpi_panel(
        "Key performance indicators",
        [
            ("Transactions", f"{len(enriched):,}", f"Historical records from {year_min} to {year_max}"),
            ("Unique visitors", f"{enriched['UserId'].nunique():,}", f"{single_visit_share:.1%} have one recorded transaction"),
            ("Average visitor rating", f"{avg_rating:.2f} / 5", f"{positive_share:.1%} of ratings are 4 or 5"),
            ("Rated attraction coverage", f"{coverage:.1%}", f"{observed_ids:,} of {len(catalogue):,} catalogue attractions"),
        ],
        columns=4,
    )

    st.markdown("<div class='section-head'>What the data is telling us</div>", unsafe_allow_html=True)
    insight_cols = st.columns(3)
    with insight_cols[0]:
        st.markdown(f"<div class='insight-card'><div class='insight-label'>Visitor segment</div><div class='insight-value'>{escape(str(mode_counts.index[0]))} · {mode_counts.iloc[0]/len(enriched):.1%}</div><div class='insight-copy'>This is the largest recorded visit mode. The full visit-mode mix is shown below for resource and marketing context.</div></div>", unsafe_allow_html=True)
    with insight_cols[1]:
        st.markdown(f"<div class='insight-card'><div class='insight-label'>Demand concentration</div><div class='insight-value'>{escape(str(top_attraction_row['Attraction']))}</div><div class='insight-copy'>{int(top_attraction_row['Transactions']):,} transactions and {top_attraction_row['AverageRating']:.2f}/5 average rating. Demand is concentrated among a small set of historically observed attractions.</div></div>", unsafe_allow_html=True)
    with insight_cols[2]:
        st.markdown(f"<div class='insight-card'><div class='insight-label'>Visitor history depth</div><div class='insight-value'>{single_visit_share:.1%} one-time</div><div class='insight-copy'>The median visitor has {visitors_per_user.median():.0f} recorded transaction. This limits the strength of individual-level personalization for most users.</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-head'>Demand, experience and geography</div><div class='section-note'>Historical activity is concentrated in 30 rated attractions; later years contain much smaller transaction volumes.</div>", unsafe_allow_html=True)
    annual = enriched.groupby("VisitYear").agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean")).reset_index().sort_values("VisitYear")
    top_attr = attraction_summary.sort_values("Transactions", ascending=False).head(12)
    top_country = enriched.groupby("Country", as_index=False).agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"), Visitors=("UserId", "nunique")).sort_values("Transactions", ascending=False).head(12)
    left, right = st.columns(2)
    with left:
        fig = px.line(annual, x="VisitYear", y="Transactions", markers=True, title="Historical demand by year", labels={"VisitYear": "Visit year", "Transactions": "Transactions"})
        fig.add_scatter(x=annual["VisitYear"], y=annual["AverageRating"], mode="lines+markers", name="Average rating", yaxis="y2", line={"color": "#efbd68"})
        fig.update_layout(yaxis2={"overlaying": "y", "side": "right", "title": "Average rating", "range": [1,5], "showgrid": False}, legend={"orientation":"h","y":1.12})
        render_plotly(fig, 360)
    with right:
        fig = px.bar(top_attr.sort_values("Transactions"), x="Transactions", y="Attraction", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", title="Most visited attractions", hover_data=["AverageRating", "UniqueVisitors"])
        fig.update_layout(yaxis={"categoryorder":"total ascending"})
        render_plotly(fig, 360)

    left, right = st.columns(2)
    with left:
        fig = px.bar(top_country.sort_values("Transactions"), x="Transactions", y="Country", orientation="h", color="AverageRating", color_continuous_scale="Blues", title="Visitor origin countries", hover_data=["Visitors", "AverageRating"])
        fig.update_layout(yaxis={"categoryorder":"total ascending"})
        render_plotly(fig, 360)
    with right:
        mode_summary = enriched.groupby("VisitMode", as_index=False).agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"), Visitors=("UserId", "nunique"))
        fig = px.bar(mode_summary.sort_values("Transactions"), x="Transactions", y="VisitMode", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", title="Visit modes: volume and average rating", hover_data=["Visitors", "AverageRating"])
        fig.update_layout(yaxis={"categoryorder":"total ascending"})
        render_plotly(fig, 360)

    left, right = st.columns(2)
    with left:
        rating_dist = enriched["Rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).rename_axis("Rating").reset_index(name="Transactions")
        fig = px.bar(rating_dist, x="Rating", y="Transactions", color="Rating", color_discrete_sequence=["#f08a82", "#efbd68", "#a7b2c2", "#70a7ff", "#39c6b4"], title="Visitor rating distribution")
        render_plotly(fig, 320)
    with right:
        month_summary = enriched.groupby("VisitMonth", as_index=False).agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"))
        fig = px.line(month_summary, x="VisitMonth", y="Transactions", markers=True, title="Visit seasonality by month", hover_data=["AverageRating"])
        fig.update_xaxes(dtick=1, title="Calendar month")
        render_plotly(fig, 320)

    audit_path = ROOT / "reports" / "data_quality_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    duplicates = audit.get("exact_duplicate_rows", {}).get("Transaction", 0)
    key_mismatches = audit.get("user_city_country_key_mismatches", 0)
    missing_geo = audit.get("transaction_rows_missing_user_geo", 0)
    missing_attraction = audit.get("transaction_rows_missing_attraction", 0)
    st.markdown("<div class='section-head'>Data quality and representativeness</div>", unsafe_allow_html=True)
    with st.container(border=True):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Duplicate transaction rows", f"{duplicates:,}")
        q2.metric("User/city country-key mismatches", f"{key_mismatches:,}", help="The city dimension can disagree with the country recorded for the user; the pipeline retains the user-country field.")
        q3.metric("Rows missing visitor geography", f"{missing_geo:,}")
        q4.metric("Rows missing attraction details", f"{missing_attraction:,}")
        st.caption("The records are suitable for historical exploration, but they are not a complete census of global tourism. Visitor activity is concentrated in a small attraction subset and the later years have sparse observations.")

    st.markdown("<div class='section-head'>Model readiness — what can and cannot be claimed</div>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    with r1:
        with st.container(border=True):
            st.markdown("#### Rating estimate")
            st.metric("Selected model", model_metrics.get("regression", {}).get("best_model", "Not available"))
            st.metric("Held-out MAE", f"{rating_test.get('MAE', float('nan')):.3f} rating points")
            st.metric("Held-out R²", f"{rating_test.get('R2', float('nan')):.3f}")
            st.caption("Low explanatory power. Use historical attraction ratings as the primary evidence when available; the ML estimate is experimental.")
    with r2:
        with st.container(border=True):
            st.markdown("#### Visit-mode classifier")
            st.metric("Selected model", model_metrics.get("classification", {}).get("best_model", "Not available"))
            st.metric("Held-out accuracy", f"{mode_test.get('Accuracy', float('nan')):.1%}")
            st.metric("Majority baseline", f"{majority_baseline:.1%}")
            st.caption("The model is below the majority baseline on accuracy. Its individual visit-mode predictions are exploratory, not reliable customer classifications.")
    with r3:
        with st.container(border=True):
            st.markdown("#### Attraction recommender")
            st.metric("Selected method", rec_metrics.get("best_model", "Not available"))
            st.metric("NDCG@5", f"{rec_hybrid.get('NDCG@5', float('nan')):.3f}")
            st.metric("Catalogue coverage", f"{rec_hybrid.get('CandidateCatalogueCoverage', 0):.0%}")
            st.caption(f"Offline evaluation covers {rec_metrics.get('users_evaluated', 0):,} evaluable returning users. Coverage means it can rank catalogue items, not that every item has observed rating evidence.")

    st.markdown(
        f"""
        <div class="callout-warn"><b>Management takeaway.</b> The dataset is useful for describing historical visitor patterns and attraction demand.
        Individual predictions remain weak: rating R² is {rating_test.get('R2', 0):.3f}, and visit-mode accuracy is below the {majority_baseline:.1%} majority-class baseline.
        The strongest current ML deliverable is the offline attraction recommender, but its results apply to the sampled returning-user evaluation.</div>
        """,
        unsafe_allow_html=True,
    )

def render_attraction_business_insights(
    enriched: pd.DataFrame,
    catalogue: pd.DataFrame,
    rating_model,
    continents: list[str],
    countries_by_continent: dict[str, list[str]],
    modes: list[str],
):
    """Business-first attraction performance page with an optional ML diagnostic."""
    render_page_header(
        "ATTRACTION INTELLIGENCE · BUSINESS VIEW",
        "Attraction Performance & Business Insights",
        "Understand demand, visitor mix, satisfaction and repeat visitation for an attraction. The analysis uses observed historical transactions; the ML estimate is kept separate because its predictive accuracy is modest.",
    )

    observed_counts = enriched.groupby("AttractionId")["TransactionId"].nunique().sort_values(ascending=False)
    observed_ids = [str(x) for x in observed_counts.index.tolist()]
    attr_lookup_local = catalogue.copy()
    attr_lookup_local["AttractionId"] = attr_lookup_local["AttractionId"].astype(str)
    attr_lookup_local = attr_lookup_local.set_index("AttractionId", drop=False)
    observed_ids = [x for x in observed_ids if x in attr_lookup_local.index]
    if not observed_ids:
        st.warning("No attraction in the catalogue has historical visit transactions.")
        return

    years = sorted(enriched["VisitYear"].dropna().astype(int).unique().tolist())
    year_min, year_max = int(min(years)), int(max(years))
    default_attraction = observed_ids[0]

    with st.container(border=True):
        st.markdown("#### Select the business view")
        f1, f2, f3, f4 = st.columns([1.65, 1.15, 1.0, 1.0])
        selected_id = f1.selectbox(
            "Attraction",
            observed_ids,
            index=observed_ids.index(default_attraction),
            format_func=lambda x: f"{attr_lookup_local.loc[x, 'Attraction']} · ID {x}",
            key="business_attraction_id",
        )
        year_range = f2.select_slider(
            "Historical period",
            options=years,
            value=(year_min, year_max),
            key="business_year_range",
        )
        if isinstance(year_range, int):
            year_range = (year_range, year_range)
        selected_continent = f3.selectbox("Visitor origin", ["All"] + continents, key="business_continent")
        selected_mode = f4.selectbox("Visit segment", ["All"] + modes, key="business_visit_mode")

    result = build_attraction_business_insights(
        enriched,
        attraction_id=selected_id,
        year_range=(int(year_range[0]), int(year_range[1])),
        continent=selected_continent,
        visit_mode=selected_mode,
    )
    if result.get("empty"):
        st.warning("There are no transactions for this attraction under the selected filters. Broaden the period, origin or visit segment.")
        return

    attraction_row = attr_lookup_local.loc[selected_id]
    st.markdown("### Business snapshot")
    photo_col, intro_col = st.columns([1.0, 3.0], vertical_alignment="center")
    with photo_col:
        render_attraction_photo(selected_id, width=240, caption=f"Attraction ID {selected_id}")
    with intro_col:
        st.markdown(f"## {escape(str(result['attraction']))}")
        st.caption(f"{escape(str(result['category']))} · {escape(str(result['address']))}")
        st.markdown(
            f"**Observed period:** {result['year_min']}–{result['year_max']} &nbsp; · &nbsp; "
            f"**Share of filtered transactions:** {result['demand_share']:.1%} &nbsp; · &nbsp; "
            f"**Demand rank:** {'#' + str(result['demand_rank']) + ' of ' + str(result['portfolio_count']) if result['demand_rank'] else 'Not ranked'}",
            unsafe_allow_html=True,
        )

    render_kpi_panel(
        "Attraction performance indicators",
        [
            ("Recorded visits", f"{result['transactions']:,}", "Transactions within the selected filters"),
            ("Unique visitors", f"{result['visitors']:,}"),
            ("Average rating", f"{result['average_rating']:.2f} / 5", f"{result['rating_gap']:+.2f} vs benchmark" if np.isfinite(result['rating_gap']) else "No benchmark available"),
            ("Positive ratings", f"{result['positive_share']:.1%}", "Share of ratings equal to 4 or 5"),
            ("Repeat-to-site visitors", f"{result['repeat_share']:.1%}", "Visitors with multiple recorded visits to this attraction"),
        ],
        columns=5,
    )

    benchmark_delta = result["rating_gap"]
    if np.isfinite(benchmark_delta):
        with st.container(border=True):
            st.markdown("#### Satisfaction benchmark")
            if benchmark_delta >= 0.20:
                st.success(f"Satisfaction is {benchmark_delta:.2f} points above the {result['benchmark_label'].lower()} benchmark ({result['benchmark_rating']:.2f}/5). This is a positive experience signal, not proof of profitability.")
            elif benchmark_delta <= -0.20:
                st.warning(f"Satisfaction is {abs(benchmark_delta):.2f} points below the {result['benchmark_label'].lower()} benchmark ({result['benchmark_rating']:.2f}/5). Review the visitor segments and periods below before deciding what to change.")
            else:
                st.info(f"Satisfaction is close to the {result['benchmark_label'].lower()} benchmark ({result['benchmark_rating']:.2f}/5; gap {benchmark_delta:+.2f}).")

    # Business evidence is grouped into purposeful views rather than a single ML result.
    tab_perf, tab_markets, tab_demand, tab_actions = st.tabs([
        "Performance & satisfaction",
        "Visitor markets",
        "Demand & seasonality",
        "Management actions",
    ])

    with tab_perf:
        left, right = st.columns([1.0, 1.35])
        with left:
            rating_df = result["rating_counts"].rename_axis("Rating").reset_index(name="Interactions")
            rating_df["Rating"] = rating_df["Rating"].astype(str)
            rating_df["Rating label"] = rating_df["Rating"].map({"1":"1 · Very poor", "2":"2 · Poor", "3":"3 · Average", "4":"4 · Good", "5":"5 · Excellent"})
            fig = px.bar(
                rating_df, x="Rating label", y="Interactions", color="Rating",
                text="Interactions", title="Observed rating distribution",
                color_discrete_map={"1":"#df6b68", "2":"#e99b67", "3":"#b6a5db", "4":"#70a7ff", "5":"#39c6b4"},
            )
            fig.update_layout(showlegend=False, xaxis_title="Visitor rating", yaxis_title="Recorded ratings")
            render_plotly(
                fig, 330,
                title="What visitors rated · observed rating distribution",
                caption=f"Low ratings (1–2): {result['low_share']:.1%} · Positive ratings (4–5): {result['positive_share']:.1%} · {result['transactions']:,} recorded ratings.",
            )
        with right:
            portfolio = result["portfolio"].copy()
            if not portfolio.empty:
                fig = px.scatter(
                    portfolio, x="Transactions", y="AverageRating", size="UniqueVisitors",
                    color="AttractionCategory", hover_name="Attraction",
                    hover_data={"Transactions": True, "UniqueVisitors": True, "AverageRating": ":.2f", "PositiveShare": ":.1%"},
                    title="Demand versus satisfaction · observed attractions",
                )
                fig.add_trace(go.Scatter(
                    x=[result["transactions"]], y=[result["average_rating"]],
                    mode="markers+text", name="Selected attraction",
                    marker={"size": 19, "color": "#f2c66d", "symbol": "star", "line": {"color":"#fff1c7", "width":1.5}},
                    text=[result["attraction"]], textposition="top center",
                    hovertemplate="Selected: %{text}<br>Visits: %{x}<br>Average rating: %{y:.2f}<extra></extra>",
                ))
                fig.add_vline(x=result["portfolio"]["Transactions"].median(), line_dash="dash", line_color="#9fb0c5", annotation_text="Median demand")
                fig.add_hline(y=result["portfolio"]["AverageRating"].median(), line_dash="dash", line_color="#9fb0c5", annotation_text="Median rating")
                fig.update_yaxes(range=[1, 5.1], title="Average rating / 5")
                fig.update_xaxes(title="Recorded interactions (selected filters)")
                render_plotly(
                    fig, 390,
                    title="Performance against other attractions · demand versus satisfaction",
                    caption="Only attractions with at least 20 recorded interactions are plotted. This compares historical demand and ratings; it does not measure revenue or market share outside this dataset.",
                )
            else:
                st.info("There are not enough observed attractions to build a peer portfolio under these filters.")

        st.markdown("#### Satisfaction trend")
        yearly = result["yearly"].copy()
        if not yearly.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig = px.bar(yearly, x="VisitYear", y="Interactions", text="Interactions", title="Recorded attraction visits by year")
                fig.update_xaxes(dtick=1)
                render_plotly(fig, 310)
            with c2:
                fig = px.line(yearly, x="VisitYear", y="AverageRating", markers=True, title="Average visitor rating by year")
                fig.update_yaxes(range=[1, 5], title="Average rating / 5")
                fig.update_xaxes(dtick=1)
                render_plotly(fig, 310)
            if result["trend_change"] is not None:
                direction = "increased" if result["trend_change"] > 0.05 else "decreased" if result["trend_change"] < -0.05 else "remained broadly stable"
                with st.container(border=True):
                    st.markdown("#### Trend interpretation")
                    st.caption(f"Across years with at least 10 interactions, the average rating {direction} by {abs(result['trend_change']):.2f} points from the first to the latest qualifying year. This is a descriptive comparison, not a causal explanation.")

    with tab_markets:
        left, right = st.columns(2)
        with left:
            markets = result["markets"].head(10).copy()
            if not markets.empty:
                fig = px.bar(markets.sort_values("Interactions"), x="Interactions", y="Country", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", hover_data={"Visitors": True, "InteractionShare": ":.1%", "AverageRating": ":.2f"}, title="Top visitor-origin markets")
                fig.update_layout(yaxis={"categoryorder":"total ascending"})
                render_plotly(fig, 360, title="Where visitors come from · top visitor-origin markets")
            else:
                with st.container(border=True):
                    st.markdown("#### Where visitors come from")
                    st.info("No origin-market breakdown is available.")
        with right:
            mode_df = result["modes"].copy()
            if not mode_df.empty:
                fig = px.bar(mode_df.sort_values("Interactions"), x="Interactions", y="VisitMode", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", hover_data={"Visitors": True, "InteractionShare": ":.1%", "PositiveShare": ":.1%"}, title="Visits and satisfaction by visit mode")
                fig.update_layout(yaxis={"categoryorder":"total ascending"})
                render_plotly(fig, 360, title="Which travel groups visit · visits and satisfaction by mode")
            else:
                with st.container(border=True):
                    st.markdown("#### Which travel groups visit")
                    st.info("No visit-mode breakdown is available.")
        market_table = result["markets"].copy()
        if not market_table.empty:
            market_table["InteractionShare"] = (market_table["InteractionShare"] * 100).round(1)
            market_table["PositiveShare"] = (market_table["PositiveShare"] * 100).round(1)
            market_table["AverageRating"] = market_table["AverageRating"].round(2)
            render_table_panel(
                "Visitor-origin market performance",
                market_table.rename(columns={"InteractionShare":"Visit share (%)", "PositiveShare":"Positive ratings (%)", "AverageRating":"Average rating", "Interactions":"Visits", "Visitors":"Unique visitors"}),
            )
        mode_table = result["modes"].copy()
        if not mode_table.empty:
            mode_table["InteractionShare"] = (mode_table["InteractionShare"] * 100).round(1)
            mode_table["PositiveShare"] = (mode_table["PositiveShare"] * 100).round(1)
            mode_table["AverageRating"] = mode_table["AverageRating"].round(2)
            render_table_panel(
                "Visit-segment performance",
                mode_table.rename(columns={"InteractionShare":"Visit share (%)", "PositiveShare":"Positive ratings (%)", "AverageRating":"Average rating", "Interactions":"Visits", "Visitors":"Unique visitors"}),
            )

    with tab_demand:
        left, right = st.columns(2)
        with left:
            monthly = result["monthly"].copy()
            if not monthly.empty:
                fig = px.bar(monthly, x="Month", y="Interactions", text="Interactions", title="Historical visit volume by month", category_orders={"Month":["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]})
                peak_note = None
                if result["top_month"]:
                    peak_note = f"Highest recorded month: {result['top_month']['Month']} ({int(result['top_month']['Interactions']):,} interactions). This is historical seasonality in the dataset, not a live forecast."
                render_plotly(fig, 340, title="When visitors arrived · historical monthly demand", caption=peak_note)
            else:
                with st.container(border=True):
                    st.markdown("#### When visitors arrived")
                    st.info("No monthly visit history is available for these filters.")
        with right:
            with st.container(border=True):
                st.markdown("#### Demand and visitor reach")
                st.metric("Share of filtered dataset visits", f"{result['demand_share']:.1%}")
                st.metric("Average recorded visits per visitor", f"{result['visits_per_visitor']:.2f}")
                st.metric("Visitors with multiple recorded visits to this site", f"{result['repeat_visitors']:,}")
                st.metric("Latest year with a recorded visit", str(result["year_max"]))
                st.caption("Repeat visitation is based on multiple transaction records for the same UserId and attraction. It should not be confused with customer loyalty across all destinations.")

    with tab_actions:
        st.markdown("#### Evidence-led management readout")
        market_text = (
            f"{result['top_market']['Country']} contributes {float(result['top_market']['InteractionShare']):.1%} of this attraction's recorded visits"
            if result["top_market"] else "Origin-market evidence is unavailable"
        )
        mode_text = (
            f"{result['top_mode']['VisitMode']} is the largest observed visit segment at {float(result['top_mode']['InteractionShare']):.1%}"
            if result["top_mode"] else "Visit-mode evidence is unavailable"
        )
        rating_text = (
            f"Average rating is {result['average_rating']:.2f}/5, {result['rating_gap']:+.2f} versus {result['benchmark_label'].lower()}"
            if np.isfinite(result["rating_gap"]) else f"Average rating is {result['average_rating']:.2f}/5"
        )
        with st.container(border=True):
            st.markdown("#### Management readout")
            st.markdown(
                f"<div class='callout-soft'><b>At a glance:</b> {result['transactions']:,} recorded visits from {result['visitors']:,} visitors; {rating_text}. {market_text}. {mode_text}.</div>",
                unsafe_allow_html=True,
            )
        for action in result["actions"]:
            with st.container(border=True):
                st.markdown(f"**{escape(action['priority'])}**")
                st.markdown(f"Evidence: {escape(action['evidence'])}")
                st.write(action["action"])
        with st.container(border=True):
            st.markdown("#### What the dataset does not measure")
            st.info("These records contain historical visits, origin geography, visit mode, attraction and star ratings. They do not contain ticket prices, revenue, operating costs, capacity, booking conversion, review text or service incidents. Therefore this page supports demand and experience decisions, not profit, ROI or root-cause claims.")

    with st.expander("Optional: experimental ML rating estimate", expanded=False):
        st.caption("Use this only as a secondary research signal. The selected LightGBM model has modest held-out explanatory power (R² 0.125; MAE approximately 0.71 rating points). Historical attraction feedback above is the stronger business evidence.")
        a, b, c = st.columns(3)
        scenario_continent = a.selectbox("Visitor origin · continent", continents, key="biz_ml_continent")
        scenario_country = b.selectbox("Visitor origin · country", countries_by_continent.get(scenario_continent, []), key="biz_ml_country")
        scenario_mode = c.selectbox("Visit context · mode", modes, key="biz_ml_mode")
        d, e = st.columns(2)
        scenario_year = d.selectbox("Reference year", years, index=len(years)-1, key="biz_ml_year")
        scenario_month = e.selectbox("Reference month", list(range(1, 13)), index=5, key="biz_ml_month")
        if st.button("Calculate experimental rating estimate", key="biz_ml_submit", type="secondary"):
            region = chosen_region(get_location_options(enriched), scenario_continent, scenario_country)
            row = make_model_row(scenario_continent, region, scenario_country, scenario_mode, attraction_row, scenario_year, scenario_month)
            estimate = float(np.clip(rating_model.predict(row[CAT_FEATURES_REG + NUM_FEATURES])[0], 1, 5))
            st.metric("Experimental model estimate", f"{estimate:.2f} / 5", f"{estimate-result['average_rating']:+.2f} vs observed site average")
            st.caption("This is not a personal satisfaction prediction or a confidence score. Do not use it as the basis for investment, staffing or promotion decisions.")


def main():
    inject_dashboard_styles()
    page = render_sidebar()
    try:
        enriched, catalogue, user_segments = load_tables()
        rating_model, mode_model, rec_assets, metadata = load_models()
    except Exception as exc:
        st.error("The application could not load its data or trained model artifacts.")
        if "No module named '_loss'" in str(exc) or "sklearn" in str(exc).lower():
            st.warning(
                "This usually indicates a scikit-learn version mismatch. "
                "The included visit-mode model was trained with scikit-learn 1.8.0. "
                "Install the pinned dependencies into this project's .venv; do not use global pip."
            )
            st.code(
                r".\.venv\Scripts\python.exe -m pip install -r requirements.txt"
                + "\n" +
                r".\.venv\Scripts\python.exe -m streamlit run app.py",
                language="powershell",
            )
        else:
            st.code(
                r".\.venv\Scripts\python.exe scripts\verify_project.py"
                + "\n" +
                r".\.venv\Scripts\python.exe -m streamlit run app.py",
                language="powershell",
            )
        st.exception(exc)
        return

    locations = get_location_options(enriched)
    continents = sorted(locations["Continent"].unique().tolist())
    countries_by_continent = {
        continent: sorted(locations.loc[locations["Continent"] == continent, "Country"].unique().tolist())
        for continent in continents
    }
    modes = sorted(enriched["VisitMode"].dropna().unique().tolist())
    categories = sorted(catalogue["AttractionCategory"].dropna().unique().tolist())
    attraction_ids = catalogue["AttractionId"].astype(str).tolist()
    attr_lookup = catalogue.set_index("AttractionId", drop=False)

    if page == "Home":
        render_home(enriched, catalogue)

    elif page == "Executive Overview":
        render_executive_overview(enriched, catalogue)

    elif page == "User Analysis":
        render_user_analysis(enriched)

    elif page == "Tourism Explorer":
        render_page_header(
            "ANALYTICS WORKSPACE",
            "Tourism Explorer",
            "Explore visitor origins, trip purpose, attraction demand and satisfaction patterns. Use the filters to investigate specific markets and historical periods.",
        )
        f1, f2, f3, f4 = st.columns(4)
        selected_continent = f1.selectbox("Visitor continent", ["All"] + continents)
        country_pool = locations[locations["Continent"] == selected_continent]["Country"].unique().tolist() if selected_continent != "All" else locations["Country"].unique().tolist()
        selected_country = f2.selectbox("Visitor country", ["All"] + sorted(country_pool))
        selected_mode = f3.selectbox("Visit mode", ["All"] + modes)
        selected_year = f4.selectbox("Visit year", ["All"] + sorted(enriched["VisitYear"].unique().tolist()))
        filtered = enriched.copy()
        if selected_continent != "All":
            filtered = filtered[filtered["Continent"] == selected_continent]
        if selected_country != "All":
            filtered = filtered[filtered["Country"] == selected_country]
        if selected_mode != "All":
            filtered = filtered[filtered["VisitMode"] == selected_mode]
        if selected_year != "All":
            filtered = filtered[filtered["VisitYear"] == int(selected_year)]
        if filtered.empty:
            st.warning("No transactions match these filters. Broaden one or more selections.")
        else:
            render_kpi_panel(
                "Current filter snapshot",
                [
                    ("Transactions", f"{len(filtered):,}"),
                    ("Unique visitors", f"{filtered['UserId'].nunique():,}"),
                    ("Average rating", f"{filtered['Rating'].mean():.2f} / 5"),
                    ("Ratings 4–5", f"{(filtered['Rating'] >= 4).mean():.1%}"),
                ],
                columns=4,
                caption="All measures reflect the continent, country, visit-mode and year filters above.",
            )
            st.markdown("<div class='section-head'>Visitor and attraction patterns</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                top_attr = filtered.groupby("Attraction").agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean")).reset_index().sort_values("Transactions", ascending=False).head(15)
                fig = px.bar(top_attr.sort_values("Transactions"), x="Transactions", y="Attraction", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", title="Most visited attractions", hover_data=["AverageRating"])
                fig.update_layout(yaxis={"categoryorder":"total ascending"})
                render_plotly(fig, 410)
            with c2:
                mode_mix = filtered["VisitMode"].value_counts().rename_axis("VisitMode").reset_index(name="Visits")
                fig = px.pie(mode_mix, names="VisitMode", values="Visits", hole=.58, title="Visit-mode composition", color_discrete_sequence=["#39c6b4", "#70a7ff", "#efbd68", "#bd8af0", "#f08a82"])
                render_plotly(fig, 410)
            c3, c4 = st.columns(2)
            with c3:
                yearly = filtered.groupby("VisitYear").agg(Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean")).reset_index()
                fig = px.line(yearly, x="VisitYear", y="Transactions", markers=True, title="Historical visit volume by year")
                render_plotly(fig, 350)
            with c4:
                rating_by_mode = filtered.groupby("VisitMode", as_index=False).agg(AverageRating=("Rating", "mean"), Transactions=("Rating", "size"))
                fig = px.bar(rating_by_mode, x="VisitMode", y="AverageRating", color="Transactions", color_continuous_scale="Blues", title="Average rating by visit mode", hover_data=["Transactions"])
                fig.update_yaxes(range=[1, 5])
                render_plotly(fig, 350)
            c5, c6 = st.columns(2)
            with c5:
                rating_data = filtered["Rating"].value_counts().sort_index().rename_axis("Rating").reset_index(name="Transactions")
                fig = px.bar(rating_data, x="Rating", y="Transactions", title="Rating distribution", color="Rating", color_continuous_scale="Tealgrn")
                render_plotly(fig, 330)
            with c6:
                country_data = filtered.groupby("Country", as_index=False).agg(Transactions=("TransactionId", "count"), Visitors=("UserId", "nunique")).sort_values("Transactions", ascending=False).head(12)
                fig = px.bar(country_data.sort_values("Transactions"), x="Transactions", y="Country", orientation="h", title="Top visitor-origin countries", hover_data=["Visitors"])
                fig.update_layout(yaxis={"categoryorder":"total ascending"})
                render_plotly(fig, 330)
            detail = filtered.groupby(["Continent", "Country", "VisitMode"]).agg(
                Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"), Users=("UserId", "nunique")
            ).reset_index().sort_values("Transactions", ascending=False)
            render_table_panel("Detailed visitor-market table", detail.head(100))

    elif page == "Attraction Performance":
        render_attraction_business_insights(
            enriched=enriched,
            catalogue=catalogue,
            rating_model=rating_model,
            continents=continents,
            countries_by_continent=countries_by_continent,
            modes=modes,
        )

    elif page == "Visit Mode Prediction":
        render_page_header(
            "EXPERIMENTAL SEGMENT SIGNAL",
            "Visit Mode Assessment",
            "Compare the model's experimental class ranking with observed travel patterns in a comparable visitor market. This is a research signal, not a dependable individual prediction.",
        )
        year_values = sorted(enriched["VisitYear"].dropna().astype(int).unique().tolist())
        metrics_path = ROOT / "reports" / "model_metrics.json"
        metric_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        cls_test = metric_data.get("classification", {}).get("final_test", {})
        test_dist = cls_test.get("class_distribution", {})
        baseline_accuracy = max(test_dist.values()) / max(cls_test.get("rows", 1), 1) if test_dist else float(enriched["VisitMode"].value_counts(normalize=True).max())
        model_accuracy = float(cls_test.get("Accuracy", float("nan")))
        render_kpi_panel(
            "Visit-mode model performance",
            [
                ("Selected model", metric_data.get("classification", {}).get("best_model", "HistGradientBoosting")),
                ("Held-out accuracy", f"{model_accuracy:.1%}"),
                ("Majority baseline", f"{baseline_accuracy:.1%}", f"{(model_accuracy-baseline_accuracy)*100:+.1f} percentage points vs baseline"),
                ("Macro F1", f"{cls_test.get('MacroF1', float('nan')):.3f}"),
            ],
            columns=4,
        )
        if np.isfinite(model_accuracy) and model_accuracy < baseline_accuracy:
            with st.container(border=True):
                st.markdown("#### Model reliability")
                st.markdown("<div class='callout-warn'><b>Reliability warning.</b> The model is below the majority-class accuracy baseline. The page is designed to explain the historical class mix and show the model's experimental ranking, not to label an individual traveller.</div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("### 1 · Define the visitor scenario")
            a, b = st.columns(2)
            continent = a.selectbox("Visitor origin · continent", continents)
            country = b.selectbox("Visitor origin · country", countries_by_continent.get(continent, []))
            region = chosen_region(locations, continent, country)
            attraction_id = st.selectbox(
                "Planned attraction",
                attraction_ids,
                format_func=lambda x: f"{attr_lookup.loc[x, 'Attraction']} · {attr_lookup.loc[x, 'AttractionCategory']}",
                key="mode_attraction_id",
            )
            d, e = st.columns(2)
            year = d.selectbox("Reference year", year_values, index=len(year_values) - 1, key="mode_year")
            month = e.selectbox("Reference month", list(range(1, 13)), index=5, key="mode_month")
            submitted = st.button("Assess visit-mode signal  →", type="primary")

        planned_attraction = attr_lookup.loc[attraction_id]
        with st.container(border=True):
            photo_col, info_col = st.columns([1.0, 3.2], vertical_alignment="center")
            with photo_col:
                render_attraction_photo(attraction_id, width=240, caption=f"Attraction ID {attraction_id}")
            with info_col:
                st.markdown(f"**Planned attraction: {escape(str(planned_attraction['Attraction']))}**")
                st.caption(f"{escape(str(planned_attraction['AttractionCategory']))} · {escape(str(planned_attraction.get('AttractionAddress', 'Address not supplied')))}")

        cohort, cohort_label = comparison_cohort(enriched, continent, country)
        cohort_mix = cohort["VisitMode"].value_counts(normalize=True).rename_axis("Visit mode").reset_index(name="Historical share")
        cohort_top = str(cohort_mix.iloc[0]["Visit mode"]) if not cohort_mix.empty else "Unavailable"
        cohort_size = len(cohort)
        top_cohort_attractions = cohort["Attraction"].value_counts().head(5).rename_axis("Attraction").reset_index(name="Transactions")

        st.markdown("### 2 · What comparable visitors actually do")
        left, right = st.columns([1.25, 1])
        with left:
            with st.container(border=True):
                st.markdown(f"#### Visit-mode mix · {escape(cohort_label)}")
                st.metric("Transactions in comparison group", f"{cohort_size:,}")
                fig = px.bar(cohort_mix.sort_values("Historical share"), x="Historical share", y="Visit mode", orientation="h", color="Visit mode", text=cohort_mix.sort_values("Historical share")["Historical share"].map(lambda v: f"{v:.1%}"), title="Observed historical visit-mode distribution", color_discrete_sequence=["#39c6b4", "#70a7ff", "#efbd68", "#bd8af0", "#f08a82"])
                fig.update_layout(showlegend=False, xaxis_tickformat=".0%", yaxis={"categoryorder":"total ascending"})
                fig.update_traces(textposition="outside")
                render_plotly(fig, 315, panel=False)
        with right:
            with st.container(border=True):
                st.markdown("#### Most visited attractions in this market")
                st.caption("Descriptive cohort evidence, not a model output.")
                if not top_cohort_attractions.empty:
                    fig = px.bar(top_cohort_attractions.sort_values("Transactions"), x="Transactions", y="Attraction", orientation="h", text="Transactions", title="Top attractions", color="Transactions", color_continuous_scale="Teal")
                    fig.update_layout(yaxis={"categoryorder":"total ascending"})
                    render_plotly(fig, 315, panel=False)
                st.markdown(f"<div class='insight-card'><div class='insight-label'>Most common observed mode</div><div class='insight-value'>{escape(cohort_top)}</div><div class='insight-copy'>This is the most frequent mode across the comparison group. It is a market-level pattern and does not identify the selected traveller's actual purpose.</div></div>", unsafe_allow_html=True)

        if submitted:
            selected_attraction = attr_lookup.loc[attraction_id]
            row = make_model_row(continent, region, country, None, selected_attraction, year, month).drop(columns=["VisitMode"])
            features = row[CAT_FEATURES_CLS + NUM_FEATURES]
            predicted = str(mode_model.predict(features)[0])
            model_classes = mode_model.named_steps["model"].classes_
            raw_scores = mode_model.predict_proba(features)[0] if hasattr(mode_model, "predict_proba") else np.zeros(len(model_classes))
            score_df = pd.DataFrame({"Visit mode": model_classes, "Relative model score": raw_scores}).sort_values("Relative model score", ascending=False)
            margin = float(score_df.iloc[0]["Relative model score"] - score_df.iloc[1]["Relative model score"]) if len(score_df) > 1 else 0.0
            with st.container(border=True):
                st.markdown("### 3 · Experimental model assessment")
                x, y = st.columns([.9, 1.35])
                with x:
                    st.markdown(f"<div class='result-card'><div class='result-eyebrow'>Top-ranked class · not a confirmed outcome</div><div class='result-number' style='font-size:2.15rem'>{escape(predicted)}</div><div class='result-caption'>Relative score {float(score_df.iloc[0]['Relative model score']):.1%}; lead over the next class {margin:.1%}. Scores are not calibrated probabilities.</div></div>", unsafe_allow_html=True)
                    st.metric("Model accuracy", f"{model_accuracy:.1%}")
                    st.metric("Majority-class baseline", f"{baseline_accuracy:.1%}")
                    st.metric("Macro F1", f"{cls_test.get('MacroF1', float('nan')):.3f}")
                with y:
                    sorted_scores = score_df.sort_values("Relative model score")
                    fig = px.bar(sorted_scores, x="Relative model score", y="Visit mode", orientation="h", title="Relative model score by class", text=sorted_scores["Relative model score"].map(lambda v: f"{v:.1%}"), color="Relative model score", color_continuous_scale="Tealgrn")
                    fig.update_layout(yaxis={"categoryorder":"total ascending"}, xaxis_tickformat=".0%")
                    fig.update_traces(textposition="outside")
                    render_plotly(fig, 340, panel=False)
            if model_accuracy < baseline_accuracy:
                with st.container(border=True):
                    st.markdown("#### Interpretation and reliability")
                    st.error("The classifier is less accurate than always choosing the most common class on the held-out users. Treat this result as an experiment only; do not use it for individual targeting or automated decisions.")
            with st.container(border=True):
                st.markdown("#### Why this prediction is limited")
                st.write("The available features describe visitor origin, planned attraction/category and historical visit period. They do not include stated travel purpose, party composition, actual companions, budget or customer preferences. Those missing signals constrain individual-level prediction.")

    elif page == "Attraction Recommendations":
        render_page_header(
            "ATTRACTION DISCOVERY",
            "Find the next place worth exploring",
            "Explore attractions matched to an aggregate visitor profile. Select origin and visit preferences; no individual User ID is needed. Scores are ranking signals, not probabilities of satisfaction.",
        )
        observed_ids = enriched["AttractionId"].nunique()
        catalogue_n = len(catalogue)
        coverage = observed_ids / max(catalogue_n, 1)
        photo_count = sum(attraction_image_path(value) is not None for value in catalogue["AttractionId"].astype(str))
        render_kpi_panel(
            "Attraction discovery coverage",
            [
                ("Attractions in catalogue", f"{catalogue_n:,}"),
                ("With historical ratings", f"{observed_ids:,}"),
                ("Direct rating coverage", f"{coverage:.1%}"),
                ("Local attraction photos", f"{photo_count:,}"),
                ("Visitor profiles", f"{enriched['UserId'].nunique():,}"),
            ],
            columns=5,
        )
        if photo_count < 30:
            st.caption(f"{photo_count} of 30 identifiable real-world attraction sites currently have local photos. Synthetic catalogue placeholders are intentionally not assigned unrelated images.")

        st.markdown("### 1 · Tell us what kind of trip to explore")
        form_col, preview_col = st.columns([1.05, 1.2])
        with form_col:
            with st.container(border=True):
                st.markdown("#### Your discovery profile")
                st.caption("Recommendations use aggregate historical preferences from comparable visitor groups. No individual User ID is requested.")
                continent = st.selectbox("Visitor origin · continent", continents, key="rec_continent")
                country = st.selectbox("Visitor origin · country", countries_by_continent.get(continent, []), key="rec_country")
                mode = st.selectbox("Preferred visit mode", modes, key="rec_mode")
                preferred_category = st.selectbox("Attraction category", ["Any category"] + categories, key="rec_category")
                top_n = st.select_slider("Shortlist size", options=[5, 8, 10], value=5)
                submitted = st.button("Build my attraction shortlist  →", type="primary", width="stretch")
        with preview_col:
            cohort_preview, preview_label = comparison_cohort(enriched, continent, country)
            cohort_preview = cohort_preview[cohort_preview["VisitMode"] == mode]
            if len(cohort_preview) < 30:
                cohort_preview, preview_label = comparison_cohort(enriched, continent, country)
            top_preview = cohort_preview.groupby("Attraction", as_index=False).agg(
                Transactions=("TransactionId", "count"), AverageRating=("Rating", "mean"), Users=("UserId", "nunique")
            ).sort_values("Transactions", ascending=False).head(5)
            with st.container(border=True):
                st.markdown("#### Discovery snapshot")
                st.caption(f"What comparable visitors have explored · {escape(preview_label)} · {len(cohort_preview):,} transactions")
                if not top_preview.empty:
                    fig = px.bar(top_preview.sort_values("Transactions"), x="Transactions", y="Attraction", orientation="h", color="AverageRating", color_continuous_scale="Tealgrn", hover_data=["Users", "AverageRating"], title="Most visited attractions in this market")
                    fig.update_layout(yaxis={"categoryorder":"total ascending"})
                    render_plotly(fig, 290, panel=False)
                    st.caption("This is a descriptive popularity preview. Your ranked shortlist is generated from the chosen profile when you click the button.")
                else:
                    st.info("No sufficiently large market sample is available for this selection. The broader cohort will be used when you build the shortlist.")

        st.markdown("### 2 · Your ranked shortlist")
        if submitted:
            history, source = recommendation_history(rec_assets, continent, country, mode)
            selected_category = None if preferred_category == "Any category" else preferred_category
            recs = recommend_attractions(catalogue=catalogue, assets=rec_assets, history=history, preferred_category=selected_category, top_n=int(top_n), exclude_seen=True)
            with st.container(border=True):
                st.markdown("#### Recommendation profile")
                st.markdown(f"<div class='callout-soft'><b>Profile basis:</b> {escape(source)} &nbsp; · &nbsp; <b>Recommendations generated:</b> {len(recs)}</div>", unsafe_allow_html=True)
            if recs.empty:
                st.warning("No recommendations are available for this profile. Try a broader attraction category or a different visitor group.")
            else:
                for rank, (_, item) in enumerate(recs.iterrows(), start=1):
                    render_recommendation_card(rank, item)
                score_view = recs[["Attraction", "RelevanceScore"]].copy().sort_values("RelevanceScore", ascending=True)
                fig = px.bar(score_view, x="RelevanceScore", y="Attraction", orientation="h", title="Relative ranking scores within this shortlist", color="RelevanceScore", color_continuous_scale="Tealgrn", text=score_view["RelevanceScore"].map(lambda v: f"{v:.3f}"))
                fig.update_layout(yaxis={"categoryorder":"total ascending"})
                fig.update_traces(textposition="outside")
                render_plotly(fig, max(280, 55 * len(recs)))
            with st.container(border=True):
                st.markdown("#### How to interpret this shortlist")
                st.info("Ranking scores are comparable only within this result set. Only the historically observed attractions have direct transaction-rating evidence; other catalogue entries are content-based discovery candidates.")
        else:
            st.markdown(
                "<div class='callout-soft'><b>How the shortlist is built</b><br>1. Select a visitor origin and preferred visit mode; no individual identifier is required.<br>2. The system builds an anonymous preference profile from matching country, continent and visit-mode cohorts.<br>3. It combines cohort preferences with attraction content to rank a discovery shortlist. The ranking score is relative to this shortlist, not a satisfaction probability.</div>",
                unsafe_allow_html=True,
            )

    elif page == "ML Training & Results":
        render_page_header(
            "MODEL GOVERNANCE & EVALUATION",
            "ML Training & Results",
            "A transparent record of candidate algorithms, user-grouped validation, final holdout performance, feature importance and recommendation benchmarks.",
        )
        st.write(
            "A visual record of the completed model-training experiments: candidate algorithms, "
            "user-grouped cross-validation, finalist selection, untouched test evaluation, "
            "feature importance and attraction-recommender comparisons."
        )
        st.info(
            "This page displays the saved results from the latest completed training run. "
            "It does not retrain models every time the page opens. To reproduce the experiments, "
            "run `python train.py` from the project root."
        )

        reports_dir = ROOT / "reports"
        try:
            model_metrics = json.loads((reports_dir / "model_metrics.json").read_text(encoding="utf-8"))
            rec_metrics = json.loads((reports_dir / "recommendation_metrics.json").read_text(encoding="utf-8"))
            audit = json.loads((reports_dir / "data_quality_audit.json").read_text(encoding="utf-8"))
            reg = pd.read_csv(reports_dir / "regression_model_comparison.csv")
            clf = pd.read_csv(reports_dir / "classification_model_comparison.csv")
            rec = pd.read_csv(reports_dir / "recommendation_model_comparison.csv")
        except Exception as exc:
            st.error("Training reports are missing or could not be loaded.")
            st.caption("Run `python train.py` from the project root to regenerate the trained models and reports.")
            st.exception(exc)
            st.stop()

        split = model_metrics.get("split", {})
        cv = model_metrics.get("cross_validation", {})
        reg_test = model_metrics["regression"]["final_test"]
        clf_test = model_metrics["classification"]["final_test"]
        reg_winner = model_metrics["regression"]["best_model"]
        clf_winner = model_metrics["classification"]["best_model"]
        rec_winner = rec_metrics.get("best_model", "Hybrid")

        render_kpi_panel(
            "Training run overview",
            [
                ("Transactions", f"{len(enriched):,}"),
                ("Unique visitors", f"{enriched['UserId'].nunique():,}"),
                ("Regression candidates", f"{len(reg):,}"),
                ("Classification candidates", f"{len(clf):,}"),
                ("CV folds", f"{cv.get('folds', 5)}"),
            ],
            columns=5,
        )
        render_kpi_panel(
            "Holdout and recommendation evaluation",
            [
                ("Final test users", f"{split.get('test_users', 0):,}"),
                ("Final test rows", f"{split.get('test_rows', 0):,}"),
                ("Recommendation strategies", f"{len(rec):,}"),
                ("Evaluated returning users", f"{rec_metrics.get('users_evaluated', 0):,}"),
            ],
            columns=4,
        )

        with st.container(border=True):
            st.markdown("### What was trained and how")
            st.markdown(
                """
            1. **Data preparation:** cleaned and joined visitor transactions, visitor geography,
               visit-mode labels and attraction catalogue features.
            2. **User-disjoint holdout:** a 20% group split by `UserId` was reserved as the final
               test set. No visitor appears in both development and test sets.
            3. **Five-fold model screening:** all supervised candidates use the same deterministic
               60% sample of development users. Regression uses `GroupKFold`; classification keeps
               each user's transactions together using a user-level visit-mode stratum.
            4. **Fold-local preprocessing:** encoding and scaling are fitted only on each fold's
               training rows. `UserId` is used for grouping, never as a predictive feature.
            5. **Finalist selection:** the top two non-baseline candidates per task receive compact
               hyperparameter tuning on the development folds.
            6. **Independent evaluation:** selected models are evaluated on the untouched test users.
               The deployment estimators are then refitted on all labelled rows.
                """
            )
            st.warning(
                "The five-fold screening uses 60% of development users for runtime reasons, not every "
                "development user. Finalist tuning reuses the screening folds, so the selected CV scores "
                "may be mildly optimistic; the untouched user holdout is the primary final performance estimate."
            )

        with st.expander("Full algorithm registry used in the experiments", expanded=False):
            st.markdown("**Rating regression — 12 candidates**")
            st.write(", ".join(reg["Model"].astype(str).tolist()))
            st.markdown("**Visit-mode classification — 11 candidates**")
            st.write(", ".join(clf["Model"].astype(str).tolist()))
            st.markdown("**Attraction recommendation — 6 strategies**")
            st.write(", ".join(rec["Model"].astype(str).tolist()))

        tab_overview, tab_reg, tab_clf, tab_rec, tab_data = st.tabs([
            "Training overview",
            "Rating regression",
            "Visit-mode classification",
            "Attraction recommender",
            "Data quality",
        ])

        with tab_overview:
            render_kpi_panel(
                "Selected models",
                [
                    ("Rating model", reg_winner),
                    ("Visit-mode model", clf_winner),
                    ("Recommendation method", rec_winner),
                ],
                columns=3,
                caption="Each model is selected for a different objective. A winner in one task is not automatically the best model for another task.",
            )

            overview_rows = pd.DataFrame([
                {
                    "Task": "Rating regression",
                    "Selection criterion": "Lowest five-fold CV RMSE",
                    "Selected method": reg_winner,
                    "Final test result": f"MAE {reg_test['MAE']:.3f} · RMSE {reg_test['RMSE']:.3f} · R² {reg_test['R2']:.3f}",
                },
                {
                    "Task": "Visit-mode classification",
                    "Selection criterion": "Highest five-fold CV Macro F1",
                    "Selected method": clf_winner,
                    "Final test result": f"Accuracy {clf_test['Accuracy']:.3f} · Macro F1 {clf_test['MacroF1']:.3f}",
                },
                {
                    "Task": "Attraction recommendation",
                    "Selection criterion": "Ranking quality subject to catalogue coverage",
                    "Selected method": rec_winner,
                    "Final result": f"NDCG@5 {next((x['NDCG@5'] for x in rec_metrics['comparison'] if x['Model'] == rec_winner), float('nan')):.3f} · Coverage {next((x['CandidateCatalogueCoverage'] for x in rec_metrics['comparison'] if x['Model'] == rec_winner), float('nan')):.0%}",
                },
            ])
            render_table_panel("Selected-model comparison", overview_rows)

            st.markdown("### Cross-validation model-selection charts")
            left, right = st.columns(2)
            with left:
                reg_plot = reg.sort_values("RMSE", ascending=True)
                fig_reg = px.bar(
                    reg_plot, x="RMSE", y="Model", orientation="h",
                    error_x="RMSE_Std", title="Regression candidates — mean CV RMSE (lower is better)",
                    hover_data=["MAE", "R2", "FitTime_Seconds"],
                )
                fig_reg.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig_reg)
            with right:
                clf_plot = clf.sort_values("MacroF1", ascending=True)
                fig_clf = px.bar(
                    clf_plot, x="MacroF1", y="Model", orientation="h",
                    error_x="MacroF1_Std", title="Classification candidates — mean CV Macro F1 (higher is better)",
                    hover_data=["Accuracy", "WeightedF1", "BalancedAccuracy", "FitTime_Seconds"],
                )
                fig_clf.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig_clf)

        with tab_reg:
            render_kpi_panel(
                "Rating prediction · final test metrics",
                [
                    ("Selected model", reg_winner),
                    ("MAE", f"{reg_test['MAE']:.3f}"),
                    ("RMSE", f"{reg_test['RMSE']:.3f}"),
                    ("R²", f"{reg_test['R2']:.3f}"),
                ],
                columns=4,
            )
            st.caption(
                f"Five-fold screening CV: RMSE {next((x['RMSE'] for x in model_metrics['regression']['comparison'] if x['Model'] == reg_winner), float('nan')):.3f} "
                f"(SD {next((x['RMSE_Std'] for x in model_metrics['regression']['comparison'] if x['Model'] == reg_winner), float('nan')):.3f}). "
                f"Final test: {reg_test['rows']:,} transactions from {reg_test['users']:,} unseen users."
            )

            reg_view = reg[["Model", "RMSE", "RMSE_Std", "MAE", "R2", "FitTime_Seconds", "TunedFinalist"]].copy()
            render_table_panel("Regression candidate comparison", reg_view.sort_values("RMSE"))

            left, right = st.columns(2)
            with left:
                reg_plot = reg.sort_values("RMSE", ascending=True)
                fig = px.bar(
                    reg_plot, x="RMSE", y="Model", orientation="h", error_x="RMSE_Std",
                    title="Five-fold CV RMSE by model",
                    hover_data=["MAE", "R2"],
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig)
            with right:
                fig = px.scatter(
                    reg, x="RMSE", y="MAE", text="Model", size="FitTime_Seconds",
                    title="Regression model trade-off: RMSE vs MAE",
                    hover_data=["R2", "RMSE_Std"],
                )
                fig.update_traces(textposition="top center")
                render_plotly(fig)

            fold_metrics = model_metrics.get("fold_metrics", {}).get("regression", {}).get(reg_winner, [])
            if fold_metrics:
                fold_df = pd.DataFrame(fold_metrics)
                fig = px.line(
                    fold_df, x="Fold", y="RMSE", markers=True,
                    title=f"{reg_winner} — fold-by-fold validation RMSE",
                )
                render_plotly(fig)

            pred_path = reports_dir / "rating_test_predictions.csv"
            if pred_path.exists():
                pred = pd.read_csv(pred_path)
                pred["Residual"] = pred["Rating"] - pred["PredictedRating"]
                display_pred = pred.sample(n=min(2000, len(pred)), random_state=42) if len(pred) > 2000 else pred
                left, right = st.columns(2)
                with left:
                    fig = px.scatter(
                        display_pred, x="Rating", y="PredictedRating",
                        opacity=0.35, title="Final test users — actual vs predicted ratings",
                        labels={"Rating": "Actual rating", "PredictedRating": "Predicted rating"},
                    )
                    fig.add_shape(type="line", x0=1, y0=1, x1=5, y1=5, line={"dash": "dash"})
                    fig.update_xaxes(range=[1, 5])
                    fig.update_yaxes(range=[1, 5])
                    render_plotly(fig)
                with right:
                    fig = px.histogram(
                        pred, x="Residual", nbins=35,
                        title="Rating prediction residual distribution",
                        labels={"Residual": "Actual minus predicted rating"},
                    )
                    render_plotly(fig)

            importance_path = reports_dir / "feature_importance_rating.csv"
            if importance_path.exists():
                importance = pd.read_csv(importance_path).sort_values("Importance", ascending=False).head(15)
                importance["Feature"] = importance["Feature"].astype(str).str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False).str.replace("_", " ", regex=False)
                fig = px.bar(
                    importance.sort_values("Importance"), x="Importance", y="Feature",
                    orientation="h", title=f"Top rating-model feature importance — {reg_winner}",
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig)

            with st.container(border=True):
                st.markdown("#### Rating-model interpretation")
                st.warning(
                    "R² is modest. This model is the best candidate among those tested, but it explains "
                    "only a limited share of rating variation and should not be described as a highly precise predictor."
                )

        with tab_clf:
            render_kpi_panel(
                "Visit-mode prediction · final test metrics",
                [
                    ("Selected model", clf_winner),
                    ("Accuracy", f"{clf_test['Accuracy']:.1%}"),
                    ("Macro F1", f"{clf_test['MacroF1']:.3f}"),
                    ("Balanced accuracy", f"{clf_test['BalancedAccuracy']:.3f}"),
                ],
                columns=4,
            )
            st.caption(
                f"Five-fold screening CV Macro F1: "
                f"{next((x['MacroF1'] for x in model_metrics['classification']['comparison'] if x['Model'] == clf_winner), float('nan')):.3f} "
                f"(SD {next((x['MacroF1_Std'] for x in model_metrics['classification']['comparison'] if x['Model'] == clf_winner), float('nan')):.3f}). "
                f"Final test: {clf_test['rows']:,} transactions from {clf_test['users']:,} unseen users."
            )

            clf_view = clf[["Model", "MacroF1", "MacroF1_Std", "WeightedF1", "Accuracy", "BalancedAccuracy", "FitTime_Seconds", "TunedFinalist"]].copy()
            render_table_panel("Classification candidate comparison", clf_view.sort_values("MacroF1", ascending=False))

            left, right = st.columns(2)
            with left:
                clf_plot = clf.sort_values("MacroF1", ascending=True)
                fig = px.bar(
                    clf_plot, x="MacroF1", y="Model", orientation="h", error_x="MacroF1_Std",
                    title="Five-fold CV Macro F1 by model",
                    hover_data=["WeightedF1", "Accuracy", "BalancedAccuracy"],
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig)
            with right:
                fig = px.scatter(
                    clf, x="Accuracy", y="MacroF1", text="Model", size="FitTime_Seconds",
                    title="Classification trade-off: accuracy vs Macro F1",
                    hover_data=["WeightedF1", "BalancedAccuracy"],
                )
                fig.update_traces(textposition="top center")
                render_plotly(fig)

            class_report = clf_test.get("class_report", {})
            class_rows = [
                {"Visit mode": label, "Precision": values.get("precision", 0), "Recall": values.get("recall", 0), "F1": values.get("f1-score", 0), "Support": int(values.get("support", 0))}
                for label, values in class_report.items()
                if isinstance(values, dict) and label not in {"macro avg", "weighted avg"}
            ]
            if class_rows:
                class_df = pd.DataFrame(class_rows).sort_values("Support", ascending=False)
                left, right = st.columns(2)
                with left:
                    fig = px.bar(
                        class_df.melt(id_vars=["Visit mode", "Support"], value_vars=["Precision", "Recall", "F1"], var_name="Measure", value_name="Score"),
                        x="Visit mode", y="Score", color="Measure", barmode="group",
                        title="Final test performance by visit-mode class",
                    )
                    render_plotly(fig)
                with right:
                    fig = px.bar(
                        class_df, x="Support", y="Visit mode", orientation="h",
                        title="Final test class distribution",
                    )
                    render_plotly(fig)
                render_table_panel("Final test metrics by visit-mode class", class_df)

            pred_path = reports_dir / "visit_mode_test_predictions.csv"
            if pred_path.exists():
                pred = pd.read_csv(pred_path)
                classes = ["Business", "Couples", "Family", "Friends", "Solo"]
                confusion = pd.crosstab(
                    pd.Categorical(pred["VisitMode"], categories=classes, ordered=True),
                    pd.Categorical(pred["PredictedVisitMode"], categories=classes, ordered=True),
                    dropna=False,
                ).reindex(index=classes, columns=classes, fill_value=0)
                fig = go.Figure(
                    data=go.Heatmap(
                        z=confusion.values,
                        x=classes,
                        y=classes,
                        colorscale="Blues",
                        text=confusion.values,
                        texttemplate="%{text}",
                        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Transactions: %{z}<extra></extra>",
                    )
                )
                fig.update_layout(
                    title="Confusion matrix — untouched test users",
                    xaxis_title="Predicted visit mode",
                    yaxis_title="Actual visit mode",
                )
                render_plotly(fig)

            importance_path = reports_dir / "feature_importance_visit_mode.csv"
            if importance_path.exists():
                importance = pd.read_csv(importance_path).sort_values("Importance", ascending=False).head(15)
                importance["Feature"] = importance["Feature"].astype(str).str.replace("_", " ", regex=False)
                fig = px.bar(
                    importance.sort_values("Importance"), x="Importance", y="Feature",
                    orientation="h", title=f"Top visit-mode model feature importance — {clf_winner}",
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig)

            baseline = next((x for x in clf.to_dict("records") if x["Model"] == "DummyMostFrequent"), None)
            if baseline:
                with st.container(border=True):
                    st.markdown("#### Classification-model interpretation")
                    st.warning(
                        f"The classifier is selected by Macro F1, not accuracy. Its final test accuracy is "
                        f"{clf_test['Accuracy']:.1%}; the majority baseline's screening CV accuracy is "
                        f"{baseline['Accuracy']:.1%}. Business-class precision on the final test is "
                        f"{class_report.get('Business', {}).get('precision', float('nan')):.1%}. "
                        "The classifier remains exploratory and is not suitable for automated targeting."
                    )

        with tab_rec:
            hybrid_result = next((x for x in rec_metrics["comparison"] if x["Model"] == rec_winner), {})
            render_kpi_panel(
                "Attraction recommendation · offline evaluation",
                [
                    ("Selected method", rec_winner),
                    ("Evaluable users", f"{rec_metrics.get('users_evaluated', 0):,}"),
                    ("NDCG@5", f"{hybrid_result.get('NDCG@5', 0):.3f}"),
                    ("Catalogue coverage", f"{hybrid_result.get('CandidateCatalogueCoverage', 0):.0%}"),
                ],
                columns=4,
                caption=f"MAP@5: {hybrid_result.get('MAP@5', 0):.3f} · Precision@5: {hybrid_result.get('Precision@5', 0):.3f} · Hit Rate@5: {hybrid_result.get('HitRate@5', 0):.1%}",
            )

            rec_view = rec[["Model", "NDCG@5", "MAP@5", "Precision@5", "HitRate@5", "CandidateCatalogueCoverage"]].copy()
            render_table_panel("Recommendation strategy comparison", rec_view.sort_values("NDCG@5", ascending=False))
            left, right = st.columns(2)
            with left:
                fig = px.bar(
                    rec.sort_values("NDCG@5"), x="NDCG@5", y="Model", orientation="h",
                    title="Recommendation ranking quality — NDCG@5",
                    hover_data=["MAP@5", "HitRate@5"],
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                render_plotly(fig)
            with right:
                coverage_df = rec.sort_values("CandidateCatalogueCoverage")
                fig = px.bar(
                    coverage_df, x="CandidateCatalogueCoverage", y="Model", orientation="h",
                    title="Candidate catalogue coverage",
                    labels={"CandidateCatalogueCoverage": "Share of catalogue that can be scored"},
                    hover_data=["NDCG@5"],
                )
                fig.update_layout(xaxis_tickformat=".0%")
                render_plotly(fig)

            with st.container(border=True):
                st.markdown("#### Recommendation benchmark interpretation")
                st.caption(
                    "SVD achieved the highest raw NDCG@5 in this offline benchmark, but it can score only "
                    f"{next((x['CandidateCatalogueCoverage'] for x in rec_metrics['comparison'] if x['Model'] == 'SVD'), 0):.1%} "
                    "of the expanded catalogue. Hybrid is selected for deployment because it can score the full catalogue. "
                    "These results apply to sampled returning users with a relevant held-out interaction, not all first-time visitors."
                )

            fold_path = reports_dir / "recommendation_fold_metrics.csv"
            if fold_path.exists():
                fold_df = pd.read_csv(fold_path)
                hybrid_folds = fold_df[fold_df["Model"] == rec_winner]
                if not hybrid_folds.empty:
                    fig = px.bar(
                        hybrid_folds, x="Fold", y="NDCG@5",
                        title=f"{rec_winner} — recommendation NDCG@5 by fold",
                    )
                    render_plotly(fig)

        with tab_data:
            cat_audit = audit.get("catalogue", {})
            render_kpi_panel(
                "Data quality · dataset coverage",
                [
                    ("Source rows", f"{sum(audit.get('source_rows', {}).values()):,}" if isinstance(audit.get("source_rows"), dict) else "See audit"),
                    ("Clean transactions", f"{audit.get('transactions_after_cleaning', len(enriched)):,}"),
                    ("Observed attraction IDs", f"{audit.get('transaction_attraction_ids', 0):,}"),
                    ("Expanded catalogue", f"{cat_audit.get('final_catalogue_rows', len(catalogue)):,}"),
                ],
                columns=4,
            )

            audit_summary = pd.DataFrame([
                {"Audit check": "Exact duplicate transaction rows removed", "Result": audit.get("exact_duplicate_rows", {}).get("Transaction", 0)},
                {"Audit check": "Transactions removed during cleaning", "Result": audit.get("transaction_rows_removed", 0)},
                {"Audit check": "User/city/country key mismatches", "Result": audit.get("user_city_country_key_mismatches", 0)},
                {"Audit check": "User region/continent key mismatches", "Result": audit.get("user_region_continent_key_mismatches", 0)},
                {"Audit check": "Users with missing city ID", "Result": audit.get("users_with_missing_city_id", 0)},
                {"Audit check": "Transaction rows missing user geography", "Result": audit.get("transaction_rows_missing_user_geo", 0)},
                {"Audit check": "Transaction rows missing attraction details", "Result": audit.get("transaction_rows_missing_attraction", 0)},
            ])
            render_table_panel("Data-quality audit summary", audit_summary)
            with st.container(border=True):
                st.markdown("#### Coverage limitation")
                st.warning(
                    "Only 30 attraction IDs have historical transaction ratings, while the expanded "
                    "catalogue contains 1,698 attractions. The remaining items can be recommended using "
                    "their catalogue text/category, but historical rating evidence is unavailable."
                )

        st.markdown("### Saved model artifacts")
        artifact_names = [
            "rating_regressor.joblib",
            "visit_mode_classifier.joblib",
            "attraction_tfidf_vectorizer.joblib",
            "attraction_content_matrix.npz",
            "item_similarity.npy",
            "svd_item_factors.npy",
            "nmf_item_factors.npy",
            "recommendation_selection.json",
        ]
        artifact_status = pd.DataFrame([
            {"Artifact": name, "Available": (ROOT / "artifacts" / name).exists()}
            for name in artifact_names
        ])
        render_table_panel("Saved model artifacts", artifact_status)

if __name__ == "__main__":
    main()
