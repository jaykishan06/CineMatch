"""CineMatch — Smart Movie Recommendation System for 1 to 4 People."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_loader import (
    GENRE_OPTIONS,
    INDUSTRY_OPTIONS,
    LANGUAGE_OPTIONS,
    LOGO_PATH,
    PRIMARY_LANGUAGES,
    RELEASE_PERIOD_OPTIONS,
    extract_top_people,
    get_dataset_summary,
    load_movies_dataset,
)
from src.group_recommendation import GroupRecommendationResult, recommend_for_group
from src.preprocessing import build_tfidf_model, prepare_movie_features
from src.recommendation_engine import search_movies_by_title
from src.ui_components import (
    display_movie_poster,
    render_group_compatibility_chart,
    render_movie_card,
    resolve_api_key,
    show_movie_details_dialog,
)

# Page config must be the first Streamlit command
st.set_page_config(
    page_title="CineMatch — Find movies everyone will love",
    page_icon=":material/movie_filter:",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROUP_SIZE_LABELS: dict[int, str] = {
    1: "1 Person",
    2: "2 People",
    3: "3 People",
    4: "4 People",
}
LABEL_TO_SIZE: dict[str, int] = {v: k for k, v in GROUP_SIZE_LABELS.items()}

NAV_OPTIONS: list[str] = ["Home", "Discover", "Search", "Watchlist"]


@st.cache_data(show_spinner=False)
def load_prepared_movies() -> pd.DataFrame:
    """Load, validate, and preprocess the real movie dataset once per session/cache."""
    raw_df = load_movies_dataset()
    return prepare_movie_features(raw_df)


@st.cache_resource(show_spinner=False)
def load_tfidf_resources(_df: pd.DataFrame) -> tuple[TfidfVectorizer, spmatrix]:
    """Fit and cache the TF-IDF vectorizer and document matrix."""
    return build_tfidf_model(_df)


@st.cache_data(show_spinner=False)
def load_autocomplete_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Precompute top real actors and directors for preference autocomplete."""
    return (
        extract_top_people(df, "cast", limit=250),
        extract_top_people(df, "director", limit=200),
    )


def _blank_person_prefs() -> dict[str, Any]:
    return {
        "genres": [],
        "language": "No Preference",
        "industry": "No Preference",
        "min_rating": 6.5,
        "release_period": "Any Year",
        "actors": [],
        "directors": [],
    }


def init_session_state() -> None:
    """Initialize all CineMatch session state keys in one clear place."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"
    if "group_size" not in st.session_state:
        st.session_state["group_size"] = 2
    if "person_prefs" not in st.session_state:
        st.session_state["person_prefs"] = [_blank_person_prefs() for _ in range(4)]
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "batch_offset" not in st.session_state:
        st.session_state["batch_offset"] = 0
    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = []
    if "sort_by" not in st.session_state:
        st.session_state["sort_by"] = "Highest compatibility"


def _sync_widget_keys_from_prefs() -> None:
    """Push stored preference dicts into individual widget keys (safe inside callbacks)."""
    st.session_state["group_size_selector"] = GROUP_SIZE_LABELS[st.session_state["group_size"]]
    for i in range(4):
        p = st.session_state["person_prefs"][i]
        idx = i + 1
        st.session_state[f"p{idx}_genres"] = list(p.get("genres", []))
        st.session_state[f"p{idx}_lang"] = p.get("language", "No Preference")
        st.session_state[f"p{idx}_ind"] = p.get("industry", "No Preference")
        st.session_state[f"p{idx}_rating"] = float(p.get("min_rating", 6.5))
        st.session_state[f"p{idx}_period"] = p.get("release_period", "Any Year")
        st.session_state[f"p{idx}_actors"] = list(p.get("actors", []))
        st.session_state[f"p{idx}_directors"] = list(p.get("directors", []))


def reset_all_preferences() -> None:
    """Reset every person's preferences and clear displayed recommendation results."""
    st.session_state["person_prefs"] = [_blank_person_prefs() for _ in range(4)]
    st.session_state["last_result"] = None
    st.session_state["batch_offset"] = 0
    _sync_widget_keys_from_prefs()


def navigate_to(page: str) -> None:
    """Switch active view via callback."""
    st.session_state["active_page"] = page


def apply_sample_preset(preset_name: str) -> None:
    """Populate realistic 1–4 person preference profiles for quick exploration."""
    presets: dict[str, tuple[int, list[dict[str, Any]]]] = {
        "Solo thriller fan": (
            1,
            [
                {
                    "genres": ["Thriller", "Mystery", "Crime"],
                    "language": "English",
                    "industry": "Hollywood",
                    "min_rating": 7.5,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": ["Christopher Nolan"],
                }
            ],
        ),
        "Bollywood + Sci-Fi duo": (
            2,
            [
                {
                    "genres": ["Drama", "Romance", "Comedy"],
                    "language": "Hindi",
                    "industry": "Bollywood",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Sci-Fi", "Action", "Thriller"],
                    "language": "English",
                    "industry": "Hollywood",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
            ],
        ),
        "Trio action & drama": (
            3,
            [
                {
                    "genres": ["Action", "Thriller"],
                    "language": "Tamil",
                    "industry": "South Indian Cinema",
                    "min_rating": 7.0,
                    "release_period": "2010–2014",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Action", "Crime", "Drama"],
                    "language": "Telugu",
                    "industry": "South Indian Cinema",
                    "min_rating": 7.0,
                    "release_period": "2015–2019",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Drama", "Thriller", "Mystery"],
                    "language": "Malayalam",
                    "industry": "South Indian Cinema",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
            ],
        ),
        "Movie night for 4": (
            4,
            [
                {
                    "genres": ["Action", "Adventure"],
                    "language": "No Preference",
                    "industry": "No Preference",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Comedy", "Adventure", "Animation"],
                    "language": "No Preference",
                    "industry": "No Preference",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Sci-Fi", "Fantasy", "Adventure"],
                    "language": "No Preference",
                    "industry": "No Preference",
                    "min_rating": 7.0,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
                {
                    "genres": ["Drama", "Comedy", "Romance"],
                    "language": "No Preference",
                    "industry": "No Preference",
                    "min_rating": 6.5,
                    "release_period": "Any Year",
                    "actors": [],
                    "directors": [],
                },
            ],
        ),
    }
    if preset_name not in presets:
        return
    size, profiles = presets[preset_name]
    st.session_state["group_size"] = size
    for i in range(4):
        st.session_state["person_prefs"][i] = (
            dict(profiles[i]) if i < len(profiles) else _blank_person_prefs()
        )
    st.session_state["last_result"] = None
    st.session_state["batch_offset"] = 0
    _sync_widget_keys_from_prefs()


def _sort_recommendations(recs: pd.DataFrame, sort_choice: str) -> pd.DataFrame:
    if recs.empty:
        return recs
    if sort_choice == "Highest rating":
        return recs.sort_values(["rating", "compatibility", "vote_count"], ascending=[False, False, False]).reset_index(drop=True)
    if sort_choice == "Latest release":
        return recs.sort_values(["release_year", "compatibility", "rating"], ascending=[False, False, False]).reset_index(drop=True)
    return recs.sort_values(["compatibility", "rating", "vote_count"], ascending=[False, False, False]).reset_index(drop=True)


def _run_recommendations(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: spmatrix,
    offset: int = 0,
) -> None:
    """Execute the 1–4 person recommendation engine and save results to session state."""
    group_size = int(st.session_state["group_size"])
    active_prefs = st.session_state["person_prefs"][:group_size]
    fetch_count = max(10 + offset, 10)
    with st.spinner("Analyzing individual tastes and computing balanced group matches..."):
        result = recommend_for_group(
            df=df,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            preferences_list=active_prefs,
            top_n=fetch_count,
        )
    if offset > 0 and len(result.recommendations) > 10:
        sliced = result.recommendations.iloc[offset : offset + 10].reset_index(drop=True)
        if len(sliced) < 10:
            # Wrap cleanly back to top so user always gets up to 10 strong options
            sliced = result.recommendations.iloc[-10:].reset_index(drop=True)
        result.recommendations = sliced
        result.overall_compatibility = round(float(sliced["compatibility"].mean()), 1)
        result.per_person_avg_satisfaction = {
            f"Person {i + 1}": round(
                float(sum(d[f"Person {i + 1}"] for d in sliced["person_scores"]) / len(sliced)), 1
            )
            for i in range(group_size)
        }
    else:
        result.recommendations = result.recommendations.head(10).reset_index(drop=True)
    st.session_state["last_result"] = result


# Initialize state and load cached dataset/model
init_session_state()

try:
    movies_df = load_prepared_movies()
    tfidf_vectorizer, tfidf_matrix = load_tfidf_resources(movies_df)
    top_actors, top_directors = load_autocomplete_lists(movies_df)
    summary = get_dataset_summary(movies_df)
except Exception as exc:
    st.error(f"Failed to load CineMatch dataset or model: {exc}", title="Startup error", icon=":material/error:")
    st.stop()

# Sidebar branding and clean navigation
if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH))

with st.sidebar:
    st.markdown("### CineMatch")
    st.caption("Smart movie matching for 1–4 viewers")

    watchlist_count = len(st.session_state["watchlist"])
    nav_labels = {
        "Home": "Home",
        "Discover": "Discover & match",
        "Search": "Search movies",
        "Watchlist": f"Watchlist ({watchlist_count})",
    }
    nav_icons = {
        "Home": ":material/home:",
        "Discover": ":material/auto_awesome:",
        "Search": ":material/search:",
        "Watchlist": ":material/bookmarks:",
    }
    for page_key in NAV_OPTIONS:
        is_current = st.session_state["active_page"] == page_key
        st.button(
            nav_labels[page_key],
            icon=nav_icons[page_key],
            type="primary" if is_current else "tertiary",
            width="stretch",
            key=f"nav_{page_key}",
            on_click=navigate_to,
            args=(page_key,),
        )

    st.space("small")
    st.caption("Dataset overview")
    sc1, sc2 = st.columns(2)
    sc1.metric("Movies", f"{summary['total_movies']:,}")
    sc2.metric("Languages", f"{summary['total_languages']}")

    api_configured = bool(resolve_api_key())
    if api_configured:
        st.badge("TMDB API connected", icon=":material/cloud_done:", color="green")
    else:
        st.badge("Local CSV mode", icon=":material/database:", color="violet")
        st.caption(
            "Running offline-ready with real IMDb & TMDB metadata. "
            "Set `TMDB_API_KEY` for live trailers & extra posters."
        )

    st.space("small")
    st.caption("Appearance")
    try:
        active_theme = st.context.theme.type or "dark"
    except Exception:
        active_theme = "dark"
    if active_theme == "light":
        st.badge("Light mode", icon=":material/light_mode:", color="orange")
    else:
        st.badge("Dark mode", icon=":material/dark_mode:", color="violet")
    st.caption("Switch Dark, Light, or System in the **⋮** menu → **Settings** → **Theme**.")


# ==============================================================================
# PAGE 1: HOME
# ==============================================================================
if st.session_state["active_page"] == "Home":
    hero_col, logo_col = st.columns([2.3, 1], vertical_alignment="center", gap="large")
    with hero_col:
        st.badge("Group-aware movie discovery", icon=":material/movie_filter:", color="red")
        st.title("Find Movies Everyone Will Love.")
        st.markdown(
            "Stop debating what to watch. **CineMatch** analyzes individual genres, languages, "
            "film industries, ratings, release eras, actors, and directors for **1 to 4 people** "
            "using **TF-IDF vectorization**, **cosine similarity**, and a **fairness-balanced "
            "group scoring algorithm** — so everyone leaves happy."
        )
        with st.container(horizontal=True, gap="small"):
            st.button(
                "Start discovering",
                icon=":material/play_arrow:",
                type="primary",
                key="hero_start",
                on_click=navigate_to,
                args=("Discover",),
            )
            st.button(
                "Search catalog",
                icon=":material/search:",
                type="secondary",
                key="hero_search",
                on_click=navigate_to,
                args=("Search",),
            )
    with logo_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=230, alt="CineMatch cinema ticket emblem logo")

    # Live dataset KPI row
    with st.grid(4, gap="small"):
        st.metric(
            "Real movies indexed",
            f"{summary['total_movies']:,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Languages covered",
            f"{summary['total_languages']}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Film industries",
            f"{summary['total_industries']}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Release span",
            f"{summary['min_year']}–{summary['max_year']}",
            border=True,
            height="stretch",
        )

    st.subheader("How CineMatch works", icon=":material/route:")
    step_cols = st.columns(3, gap="medium")
    steps_info = [
        (
            ":material/group:",
            "1. Pick your watch group",
            "Choose 1, 2, 3, or 4 people. CineMatch dynamically opens a dedicated preference form for each viewer.",
        ),
        (
            ":material/tune:",
            "2. Capture every taste",
            "Select genres, language, industry, minimum rating, release era, and optional favourite actors or directors.",
        ),
        (
            ":material/balance:",
            "3. Balanced matching",
            "Our TF-IDF + cosine similarity engine scores every film per person, then balances average and lowest satisfaction.",
        ),
    ]
    for col, (icon_tag, heading, desc) in zip(step_cols, steps_info):
        with col:
            with st.container(border=True, height="stretch"):
                st.markdown(f"#### {icon_tag} {heading}")
                st.markdown(desc)

    st.subheader("Feature highlights", icon=":material/stars:")
    feat_grid = st.grid(4, gap="small")
    highlights = [
        (":material/psychology:", "TF-IDF & cosine similarity", "Content-based matching across genres, overviews, cast, directors, and cinema metadata."),
        (":material/diversity_3:", "Fairness group scoring", "Combines mean satisfaction with least-misery scoring so one taste never dominates."),
        (":material/analytics:", "Common vs. unique tastes", "Instant breakdown of shared genres, differing picks, and per-person match scores."),
        (":material/bookmarks:", "Zero-login watchlist", "Save favourite picks for movie night, inspect full details, and export your list anytime."),
    ]
    for icon_tag, title_h, copy_h in highlights:
        with feat_grid.cell():
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{icon_tag} {title_h}**")
                st.caption(copy_h)

    st.subheader("Featured across industries", icon=":material/local_movies:")
    st.caption("Top-rated films from our real IMDb and TMDB catalog — click any card for details.")
    featured_picks = pd.concat(
        [
            movies_df[(movies_df["industry"] == "Hollywood") & (movies_df["poster_path"].str.len() > 0)]
            .sort_values(["vote_count", "rating"], ascending=False)
            .head(2),
            movies_df[movies_df["industry"] == "Bollywood"]
            .sort_values(["vote_count", "rating"], ascending=False)
            .head(1),
            movies_df[movies_df["industry"] == "South Indian Cinema"]
            .sort_values(["vote_count", "rating"], ascending=False)
            .head(1),
        ],
        ignore_index=True,
    )
    f_cols = st.columns(4, gap="small")
    for col, f_row in zip(f_cols, featured_picks.to_dict("records")):
        with col:
            with st.container(border=True, height="stretch"):
                display_movie_poster(f_row, width="stretch")
                st.markdown(f"**{f_row['title']}**")
                st.caption(f"{f_row['release_year']} · {f_row['rating']:.1f}/10 · {f_row['industry']}")
                st.space("stretch")
                if st.button("Details", icon=":material/info:", key=f"home_feat_{f_row['movie_id']}", width="stretch"):
                    show_movie_details_dialog(f_row, movies_df, tfidf_matrix)


# ==============================================================================
# PAGE 2: DISCOVER & GROUP MATCHING
# ==============================================================================
elif st.session_state["active_page"] == "Discover":
    st.title("How many people are watching?", icon=":material/group:")
    st.caption("Pick a group size from 1 to 4. Preference forms update dynamically for each viewer.")

    sel_col, preset_col = st.columns([2, 1.5], vertical_alignment="bottom", gap="medium")
    with sel_col:
        default_label = GROUP_SIZE_LABELS[st.session_state["group_size"]]
        chosen_label = st.segmented_control(
            "Group size",
            options=list(GROUP_SIZE_LABELS.values()),
            default=default_label,
            key="group_size_selector",
            label_visibility="collapsed",
        )
        new_size = LABEL_TO_SIZE.get(chosen_label or default_label, st.session_state["group_size"])
        if new_size != st.session_state["group_size"]:
            st.session_state["group_size"] = new_size
            st.session_state["last_result"] = None
            st.session_state["batch_offset"] = 0

    with preset_col:
        st.caption("Quick demo profiles")
        with st.container(horizontal=True, gap="xsmall"):
            for preset in ["Solo thriller fan", "Bollywood + Sci-Fi duo", "Trio action & drama", "Movie night for 4"]:
                st.button(
                    preset.split(" ", 1)[0] if preset.startswith("Solo") or preset.startswith("Trio") else (
                        "Duo" if "duo" in preset else "Group of 4"
                    ),
                    help=f"Fill sample preferences: {preset}",
                    key=f"preset_{preset}",
                    on_click=apply_sample_preset,
                    args=(preset,),
                )

    group_size = int(st.session_state["group_size"])
    person_badges = ["red", "violet", "blue", "green"]

    # Dynamic preference forms — strictly ONLY for 1..group_size people
    cols_per_row = 1 if group_size == 1 else 2
    for row_start in range(0, group_size, cols_per_row):
        row_indices = list(range(row_start, min(row_start + cols_per_row, group_size)))
        row_cols = st.columns(len(row_indices), gap="medium")
        for col, i in zip(row_cols, row_indices):
            p_num = i + 1
            stored = st.session_state["person_prefs"][i]
            with col:
                with st.container(border=True, height="stretch"):
                    st.markdown(f"#### :material/person: Person {p_num} Preferences")
                    st.badge(f"Viewer {p_num} profile", color=person_badges[i])

                    sel_genres = st.pills(
                        f"Favourite genres (Person {p_num})",
                        options=GENRE_OPTIONS,
                        selection_mode="multi",
                        default=stored.get("genres", []),
                        key=f"p{p_num}_genres",
                    )

                    meta_a, meta_b = st.columns(2, gap="small")
                    with meta_a:
                        cur_lang = stored.get("language", "No Preference")
                        lang_idx = LANGUAGE_OPTIONS.index(cur_lang) if cur_lang in LANGUAGE_OPTIONS else 0
                        sel_lang = st.selectbox(
                            f"Preferred language (Person {p_num})",
                            options=LANGUAGE_OPTIONS,
                            index=lang_idx,
                            key=f"p{p_num}_lang",
                        )
                    with meta_b:
                        cur_ind = stored.get("industry", "No Preference")
                        ind_idx = INDUSTRY_OPTIONS.index(cur_ind) if cur_ind in INDUSTRY_OPTIONS else 0
                        sel_ind = st.selectbox(
                            f"Preferred industry (Person {p_num})",
                            options=INDUSTRY_OPTIONS,
                            index=ind_idx,
                            key=f"p{p_num}_ind",
                        )

                    meta_c, meta_d = st.columns(2, gap="small")
                    with meta_c:
                        sel_rating = st.slider(
                            f"Minimum IMDb/TMDB rating (Person {p_num})",
                            min_value=1.0,
                            max_value=10.0,
                            value=float(stored.get("min_rating", 6.5)),
                            step=0.5,
                            key=f"p{p_num}_rating",
                        )
                    with meta_d:
                        cur_period = stored.get("release_period", "Any Year")
                        per_idx = RELEASE_PERIOD_OPTIONS.index(cur_period) if cur_period in RELEASE_PERIOD_OPTIONS else 0
                        sel_period = st.selectbox(
                            f"Preferred release period (Person {p_num})",
                            options=RELEASE_PERIOD_OPTIONS,
                            index=per_idx,
                            key=f"p{p_num}_period",
                        )

                    cred_a, cred_b = st.columns(2, gap="small")
                    with cred_a:
                        sel_actors = st.multiselect(
                            f"Favourite actors (optional, Person {p_num})",
                            options=top_actors,
                            default=stored.get("actors", []),
                            accept_new_options=True,
                            placeholder="Type or pick actors...",
                            key=f"p{p_num}_actors",
                        )
                    with cred_b:
                        sel_directors = st.multiselect(
                            f"Favourite directors (optional, Person {p_num})",
                            options=top_directors,
                            default=stored.get("directors", []),
                            accept_new_options=True,
                            placeholder="Type or pick directors...",
                            key=f"p{p_num}_directors",
                        )

                    st.session_state["person_prefs"][i] = {
                        "genres": list(sel_genres or []),
                        "language": sel_lang,
                        "industry": sel_ind,
                        "min_rating": float(sel_rating),
                        "release_period": sel_period,
                        "actors": list(sel_actors or []),
                        "directors": list(sel_directors or []),
                    }

    # Action bar
    st.space("small")
    act_c1, act_c2, act_spacer = st.columns([1.4, 1, 2.6], gap="small")
    with act_c1:
        find_clicked = st.button(
            "Find My Movies",
            icon=":material/movie_filter:",
            type="primary",
            width="stretch",
            key="btn_find_movies",
        )
    with act_c2:
        st.button(
            "Reset preferences",
            icon=":material/restart_alt:",
            type="secondary",
            width="stretch",
            key="btn_reset_prefs",
            on_click=reset_all_preferences,
        )

    if find_clicked:
        # Friendly note if no genres were chosen
        any_genres = any(p.get("genres") for p in st.session_state["person_prefs"][:group_size])
        if not any_genres:
            st.info(
                "No genres selected — matching will rely on language, industry, rating, release era, "
                "credits, and overall popularity. Pick genres above for sharper matches.",
                icon=":material/lightbulb:",
            )
        st.session_state["batch_offset"] = 0
        _run_recommendations(movies_df, tfidf_vectorizer, tfidf_matrix, offset=0)

    # Render recommendation results when available
    result: GroupRecommendationResult | None = st.session_state.get("last_result")
    if result is not None:
        st.space("medium")
        if result.recommendations.empty:
            st.warning(
                result.empty_reason
                or "No movies matched those exact preferences. Try lowering the minimum rating or choosing 'Any Year'.",
                title="No matching movies found",
                icon=":material/search_off:",
            )
        else:
            st.header(
                "Your personalized picks" if result.group_size == 1 else f"Top 10 balanced picks for {result.group_size} people",
                icon=":material/local_movies:",
            )

            if result.used_balanced_pool and result.group_size > 1:
                st.info(
                    "Your group has distinct language, industry, or era preferences. "
                    "CineMatch expanded the candidate pool to the union of each person's filters and "
                    "applied a fairness-balanced hybrid score (55% mean + 45% lowest individual score − spread penalty) "
                    "so no one is left out.",
                    title="Balanced compromise mode active",
                    icon=":material/balance:",
                )

            # Group Insights / Analysis Panel
            if result.group_size > 1:
                with st.container(border=True):
                    st.subheader("Group interest & compatibility analysis", icon=":material/analytics:")
                    m_cols = st.columns(result.group_size + 1, gap="small")
                    m_cols[0].metric(
                        "Overall group match",
                        f"{result.overall_compatibility:.1f}%",
                        border=True,
                        height="stretch",
                    )
                    for idx, (p_label, p_avg) in enumerate(result.per_person_avg_satisfaction.items(), start=1):
                        m_cols[idx].metric(
                            f"{p_label} avg match",
                            f"{p_avg:.1f}%",
                            border=True,
                            height="stretch",
                        )

                    ins_a, ins_b = st.columns(2, gap="medium")
                    with ins_a:
                        st.markdown("**Common interests (shared by everyone)**")
                        if result.common_genres:
                            st.markdown(" ".join(f":green-badge[{g}]" for g in result.common_genres))
                        else:
                            st.caption("No single genre was picked by everyone — using balanced compromise scoring.")
                    with ins_b:
                        st.markdown("**Different interests (unique or partial picks)**")
                        if result.different_genres:
                            lines = [
                                f":violet-badge[{g}] — {', '.join(who)}"
                                for g, who in result.different_genres.items()
                            ]
                            st.markdown("  \n".join(lines[:8]))
                            if len(lines) > 8:
                                st.caption(f"+ {len(lines) - 8} more unique genres")
                        else:
                            st.caption("Everyone shares the exact same genre selections.")

                    with st.expander("Compatibility chart across top 10 recommendations", icon=":material/bar_chart:"):
                        render_group_compatibility_chart(result.recommendations, result.group_size)
            else:
                # Single-person summary strip
                k1, k2, k3 = st.columns(3, gap="small")
                k1.metric("Avg compatibility", f"{result.overall_compatibility:.1f}%", border=True, height="stretch")
                k2.metric("Highest match", f"{result.recommendations['compatibility'].max():.1f}%", border=True, height="stretch")
                k3.metric("Avg rating", f"{result.recommendations['rating'].mean():.1f}/10", border=True, height="stretch")

            # Sort + Generate new recommendations toolbar
            tb_sort, tb_spacer, tb_new = st.columns([2.2, 1.3, 1.5], vertical_alignment="bottom", gap="small")
            with tb_sort:
                sort_choice = st.segmented_control(
                    "Sort results by",
                    options=["Highest compatibility", "Highest rating", "Latest release"],
                    default=st.session_state["sort_by"],
                    key="results_sort_control",
                )
                if sort_choice:
                    st.session_state["sort_by"] = sort_choice
            with tb_new:
                if st.button(
                    "Generate new recommendations",
                    icon=":material/refresh:",
                    width="stretch",
                    key="btn_generate_new",
                ):
                    next_offset = (int(st.session_state["batch_offset"]) + 10) % 40
                    st.session_state["batch_offset"] = next_offset
                    _run_recommendations(movies_df, tfidf_vectorizer, tfidf_matrix, offset=next_offset)
                    st.rerun()

            sorted_recs = _sort_recommendations(result.recommendations, st.session_state["sort_by"])

            # Render Top 10 cards in a crisp 2-column grid
            records = sorted_recs.to_dict("records")
            for row_start in range(0, len(records), 2):
                pair = records[row_start : row_start + 2]
                card_cols = st.columns(2, gap="medium")
                for col, movie_dict, offset_i in zip(card_cols, pair, range(len(pair))):
                    with col:
                        render_movie_card(
                            movie=movie_dict,
                            key_prefix=f"rec_{row_start + offset_i}",
                            df=movies_df,
                            tfidf_matrix=tfidf_matrix,
                            rank=row_start + offset_i + 1,
                            show_match_details=True,
                        )

            st.caption(
                "Scoring transparency: Individual match percentages combine TF-IDF cosine similarity (30%), "
                "genre overlap (30%), language match (15%), industry match (10%), rating & vote confidence (10%), "
                "and release period match (5%), plus an optional actor/director bonus. These are content-based "
                "similarity scores, not predictive user-rating AI models."
            )


# ==============================================================================
# PAGE 3: SEARCH MOVIES BY TITLE
# ==============================================================================
elif st.session_state["active_page"] == "Search":
    st.title("Search movies", icon=":material/search:")
    st.caption(f"Browse and inspect any of the {len(movies_df):,} real IMDb & TMDB movies in CineMatch.")

    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        query = st.text_input(
            "Search by movie title",
            placeholder="Try 'Inception', '3 Idiots', 'Baahubali', 'Parasite'...",
            type="search",
            key="search_query_input",
        )
        lang_filter = st.selectbox(
            "Filter language",
            options=["All", *LANGUAGE_OPTIONS[1:]],
            key="search_lang_filter",
        )
        ind_filter = st.selectbox(
            "Filter industry",
            options=["All", *INDUSTRY_OPTIONS[1:]],
            key="search_ind_filter",
        )
        min_r_filter = st.slider(
            "Min rating",
            min_value=1.0,
            max_value=10.0,
            value=1.0,
            step=0.5,
            key="search_rating_filter",
        )

    filtered = movies_df.copy()
    if lang_filter == "Other":
        filtered = filtered[~filtered["language"].isin(PRIMARY_LANGUAGES)]
    elif lang_filter != "All":
        filtered = filtered[filtered["language"] == lang_filter]

    if ind_filter != "All":
        filtered = filtered[filtered["industry"] == ind_filter]

    filtered = filtered[filtered["rating"] >= min_r_filter]
    matches = search_movies_by_title(filtered, query, limit=18)

    if matches.empty:
        st.warning(
            f"No movies matched '{query}' with the active filters. Try clearing a filter or broadening your title search.",
            title="No search results",
            icon=":material/search_off:",
        )
    else:
        heading_label = f"Top matches for '{query}'" if query.strip() else "Most popular movies matching filters"
        st.caption(f"{heading_label} — showing {len(matches)} title(s)")
        s_records = matches.to_dict("records")
        for row_start in range(0, len(s_records), 2):
            pair = s_records[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for col, m_dict, j in zip(cols, pair, range(len(pair))):
                with col:
                    render_movie_card(
                        movie=m_dict,
                        key_prefix=f"srch_{row_start + j}",
                        df=movies_df,
                        tfidf_matrix=tfidf_matrix,
                        rank=None,
                        show_match_details=False,
                    )


# ==============================================================================
# PAGE 4: WATCHLIST
# ==============================================================================
elif st.session_state["active_page"] == "Watchlist":
    st.title("Your watchlist", icon=":material/bookmarks:")
    watchlist: list[dict[str, Any]] = st.session_state.get("watchlist", [])

    if not watchlist:
        st.info(
            "Your watchlist is empty. Save movies from **Discover & match** or **Search** — no login required.",
            icon=":material/bookmark_border:",
        )
        st.button(
            "Discover movies now",
            icon=":material/auto_awesome:",
            type="primary",
            on_click=navigate_to,
            args=("Discover",),
        )
    else:
        wl_df = pd.DataFrame(watchlist)
        export_cols = [c for c in ["title", "release_year", "genres", "language", "industry", "rating", "director", "cast"] if c in wl_df.columns]
        csv_bytes = wl_df[export_cols].to_csv(index=False).encode("utf-8")

        top_a, top_b, top_c = st.columns([2.5, 1, 1], vertical_alignment="center", gap="small")
        with top_a:
            st.caption(f"{len(watchlist)} movie(s) saved for this session (no login required).")
        with top_b:
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name="cinematch_watchlist.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with top_c:
            if st.button("Clear watchlist", icon=":material/delete_sweep:", width="stretch", key="clear_wl"):
                st.session_state["watchlist"] = []
                st.toast("Watchlist cleared", icon=":material/delete:")
                st.rerun()

        for row_start in range(0, len(watchlist), 2):
            pair = watchlist[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for col, m_dict, j in zip(cols, pair, range(len(pair))):
                with col:
                    render_movie_card(
                        movie=m_dict,
                        key_prefix=f"wl_{row_start + j}",
                        df=movies_df,
                        tfidf_matrix=tfidf_matrix,
                        rank=None,
                        show_match_details=False,
                    )
