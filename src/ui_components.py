"""Reusable Streamlit UI components for CineMatch movie cards, charts, and detail dialogs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from scipy.sparse import spmatrix

from src.movie_details import (
    build_poster_url,
    fetch_tmdb_movie_details,
    get_tmdb_api_key,
    render_fallback_poster,
)
from src.recommendation_engine import find_similar_movies


@st.cache_data(show_spinner=False, max_entries=512)
def get_cached_fallback_poster(
    title: str,
    release_year: int | str,
    language: str,
    genre_label: str,
) -> bytes:
    """Cache generated poster placeholder PNG bytes so reruns stay instant."""
    return render_fallback_poster(title, release_year, language, genre_label)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=200)
def get_cached_tmdb_details(
    title: str,
    release_year: int | None,
    tmdb_id: str,
    api_key: str,
) -> dict[str, Any] | None:
    """Cache optional TMDB API lookups for 1 hour."""
    if not api_key:
        return None
    return fetch_tmdb_movie_details(
        title=title,
        release_year=release_year,
        tmdb_id=tmdb_id or None,
        api_key=api_key,
    )


def resolve_api_key() -> str:
    """Safely read optional TMDB API key from env vars or st.secrets."""
    secrets_obj = None
    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None
    return get_tmdb_api_key(secrets_obj)


def display_movie_poster(movie: dict[str, Any], width: str | int = "stretch") -> None:
    """Render a movie's poster using its real URL or a sleek generated dark placeholder."""
    title = str(movie.get("title", "Movie"))
    year = movie.get("release_year", "")
    lang = str(movie.get("language", ""))
    genres = str(movie.get("genres", ""))
    poster_url = build_poster_url(movie.get("poster_path", ""))
    alt_text = f"Poster for {title} ({year})" if year else f"Poster for {title}"

    if poster_url:
        try:
            st.image(poster_url, width=width, alt=alt_text)
            return
        except Exception:
            pass

    fallback_bytes = get_cached_fallback_poster(title, year, lang, genres)
    st.image(fallback_bytes, width=width, alt=alt_text)


def is_in_watchlist(movie_id: str) -> bool:
    """Check whether a movie is currently saved in the session watchlist."""
    watchlist: list[dict[str, Any]] = st.session_state.get("watchlist", [])
    return any(str(item.get("movie_id")) == str(movie_id) for item in watchlist)


def toggle_watchlist(movie: dict[str, Any]) -> bool:
    """Add or remove a movie from the session watchlist. Returns True if now saved."""
    watchlist: list[dict[str, Any]] = st.session_state.setdefault("watchlist", [])
    mid = str(movie.get("movie_id", ""))
    for idx, item in enumerate(watchlist):
        if str(item.get("movie_id")) == mid:
            watchlist.pop(idx)
            st.toast(f"Removed '{movie.get('title', 'Movie')}' from watchlist", icon=":material/bookmark_remove:")
            return False

    saved_copy = {
        "movie_id": mid,
        "tmdb_id": str(movie.get("tmdb_id", "")),
        "title": str(movie.get("title", "")),
        "genres": str(movie.get("genres", "")),
        "overview": str(movie.get("overview", "")),
        "language": str(movie.get("language", "")),
        "industry": str(movie.get("industry", "")),
        "release_date": str(movie.get("release_date", "")),
        "release_year": int(movie.get("release_year", 0) or 0),
        "rating": float(movie.get("rating", 0.0) or 0.0),
        "vote_count": int(movie.get("vote_count", 0) or 0),
        "cast": str(movie.get("cast", "")),
        "director": str(movie.get("director", "")),
        "poster_path": str(movie.get("poster_path", "")),
        "runtime": int(movie.get("runtime", 0) or 0),
        "source": str(movie.get("source", "")),
    }
    watchlist.append(saved_copy)
    st.toast(f"Saved '{saved_copy['title']}' to your watchlist", icon=":material/bookmark_added:")
    return True


def _truncate(text: str, max_chars: int = 165) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "..."


def _compatibility_color(score: float) -> str:
    if score >= 80:
        return "green"
    if score >= 60:
        return "violet"
    if score >= 45:
        return "orange"
    return "red"


@st.dialog("Movie details", width="large")
def show_movie_details_dialog(
    movie: dict[str, Any],
    df: pd.DataFrame,
    tfidf_matrix: spmatrix,
) -> None:
    """Modal dialog showing full movie details, optional live TMDB metadata, and similar films."""
    api_key = resolve_api_key()
    title = str(movie.get("title", "Unknown title"))
    year = int(movie.get("release_year", 0) or 0)
    tmdb_id = str(movie.get("tmdb_id", ""))

    tmdb_extra: dict[str, Any] | None = None
    if api_key:
        with st.spinner("Checking TMDB for extra details..."):
            tmdb_extra = get_cached_tmdb_details(title, year or None, tmdb_id, api_key)

    poster_col, info_col = st.columns([1, 2], gap="medium")
    with poster_col:
        display_movie = dict(movie)
        if tmdb_extra and tmdb_extra.get("poster_url") and not display_movie.get("poster_path"):
            display_movie["poster_path"] = tmdb_extra["poster_url"]
        display_movie_poster(display_movie, width="stretch")

        saved = is_in_watchlist(str(movie.get("movie_id", "")))
        btn_label = "Remove from watchlist" if saved else "Add to watchlist"
        btn_icon = ":material/bookmark_remove:" if saved else ":material/bookmark_add:"
        if st.button(
            btn_label,
            icon=btn_icon,
            type="secondary" if saved else "primary",
            width="stretch",
            key=f"dlg_wl_{movie.get('movie_id')}",
        ):
            toggle_watchlist(display_movie)
            st.rerun()

        if tmdb_extra and tmdb_extra.get("trailer_url"):
            st.link_button(
                "Watch trailer",
                url=tmdb_extra["trailer_url"],
                icon=":material/play_circle:",
                width="stretch",
            )

    with info_col:
        st.subheader(f"{title} ({year})" if year else title)
        if tmdb_extra and tmdb_extra.get("tagline"):
            st.caption(f"*{tmdb_extra['tagline']}*")

        # Metadata badges
        with st.container(horizontal=True, gap="xsmall"):
            st.badge(f"{float(movie.get('rating', 0.0)):.1f} / 10", icon=":material/star:", color="yellow")
            st.badge(str(movie.get("language", "Unknown")), icon=":material/language:", color="blue")
            st.badge(str(movie.get("industry", "Cinema")), icon=":material/movie:", color="violet")
            runtime = int((tmdb_extra or {}).get("runtime") or movie.get("runtime") or 0)
            if runtime > 0:
                st.badge(f"{runtime} min", icon=":material/schedule:", color="gray")
            source = str(movie.get("source", ""))
            if source:
                st.badge(source, color="red")

        genres = [g.strip() for g in str(movie.get("genres", "")).split(",") if g.strip()]
        if genres:
            st.markdown(" ".join(f":violet-badge[{g}]" for g in genres))

        overview = (tmdb_extra or {}).get("overview") or str(movie.get("overview", ""))
        st.markdown(overview or "No overview available in the dataset.")

        director = str(movie.get("director", "")) or (tmdb_extra or {}).get("director", "")
        cast = str(movie.get("cast", "")) or (tmdb_extra or {}).get("cast", "")
        votes = int(movie.get("vote_count", 0) or 0)

        meta_c1, meta_c2 = st.columns(2)
        with meta_c1:
            st.caption("Director")
            st.markdown(director or "Not listed")
        with meta_c2:
            st.caption("Votes")
            st.markdown(f"{votes:,}" if votes else "Not listed")

        st.caption("Cast")
        st.markdown(cast or "Not listed")

        if movie.get("why_recommended"):
            st.info(str(movie["why_recommended"]), icon=":material/auto_awesome:")

        if isinstance(movie.get("person_scores"), dict) and len(movie["person_scores"]) > 1:
            st.caption("Individual match breakdown")
            for p_name, p_val in movie["person_scores"].items():
                st.progress(max(0.0, min(1.0, float(p_val) / 100.0)), text=f"{p_name}: {float(p_val):.1f}%")

        if not api_key:
            st.caption(
                "Showing local CSV dataset metadata. Add `TMDB_API_KEY` in `.streamlit/secrets.toml` "
                "or environment variables to fetch live TMDB posters, taglines, and trailers."
            )

    # Content-based similar movies powered by TF-IDF Cosine Similarity
    similar = find_similar_movies(df, tfidf_matrix, str(movie.get("movie_id", "")), top_n=4)
    if not similar.empty:
        st.markdown("#### Similar movies (TF-IDF cosine similarity)")
        sim_cols = st.columns(4, gap="small")
        for col, sim_row in zip(sim_cols, similar.itertuples(index=False)):
            with col:
                with st.container(border=True, height="stretch"):
                    display_movie_poster(sim_row._asdict(), width="stretch")
                    st.markdown(f"**{sim_row.title}**")
                    st.caption(f"{sim_row.release_year} · {sim_row.rating:.1f}/10 · {sim_row.similarity_pct:.0f}% sim")


def render_movie_card(
    movie: dict[str, Any],
    key_prefix: str,
    df: pd.DataFrame,
    tfidf_matrix: spmatrix,
    rank: int | None = None,
    show_match_details: bool = True,
) -> None:
    """Render a polished cinematic dark-themed movie card with equal-height alignment."""
    mid = str(movie.get("movie_id", ""))
    title = str(movie.get("title", "Untitled"))
    year = int(movie.get("release_year", 0) or 0)
    rating = float(movie.get("rating", 0.0) or 0.0)
    lang = str(movie.get("language", ""))
    industry = str(movie.get("industry", ""))
    genres_list = [g.strip() for g in str(movie.get("genres", "")).split(",") if g.strip()]
    overview = _truncate(str(movie.get("overview", "")), 145)
    compatibility = movie.get("compatibility")
    person_scores = movie.get("person_scores") if isinstance(movie.get("person_scores"), dict) else {}
    why_text = str(movie.get("why_recommended", ""))

    with st.container(border=True, height="stretch"):
        img_col, body_col = st.columns([1, 2.2], gap="medium")
        with img_col:
            display_movie_poster(movie, width="stretch")
            if compatibility is not None and show_match_details:
                c_val = float(compatibility)
                badge_col = _compatibility_color(c_val)
                st.badge(f"{c_val:.0f}% match", icon=":material/favorite:", color=badge_col)

        with body_col:
            heading = f"**#{rank} {title}**" if rank is not None else f"**{title}**"
            st.markdown(f"{heading} `({year})`" if year else heading)

            with st.container(horizontal=True, gap="xsmall"):
                st.badge(f"{rating:.1f}/10", icon=":material/star:", color="yellow")
                if lang:
                    st.badge(lang, color="blue")
                if industry:
                    st.badge(industry, color="gray")

            if genres_list:
                st.caption(" · ".join(genres_list[:4]))

            st.markdown(overview)

            if show_match_details and compatibility is not None:
                c_val = float(compatibility)
                st.progress(max(0.0, min(1.0, c_val / 100.0)), text=f"Compatibility: {c_val:.1f}%")

                if len(person_scores) > 1:
                    breakdown_parts = [f"{p}: **{float(v):.0f}%**" for p, v in person_scores.items()]
                    st.caption(" | ".join(breakdown_parts))

                if why_text:
                    st.caption(f":material/auto_awesome: {why_text}")

        st.space("stretch")
        btn_c1, btn_c2 = st.columns(2, gap="small")
        with btn_c1:
            if st.button(
                "View details",
                icon=":material/info:",
                key=f"{key_prefix}_det_{mid}",
                width="stretch",
            ):
                show_movie_details_dialog(movie, df, tfidf_matrix)
        with btn_c2:
            saved = is_in_watchlist(mid)
            if st.button(
                "Saved" if saved else "Watchlist",
                icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                type="secondary" if saved else "primary",
                key=f"{key_prefix}_wl_{mid}",
                width="stretch",
            ):
                toggle_watchlist(movie)
                st.rerun()


def render_group_compatibility_chart(recs: pd.DataFrame, group_size: int) -> None:
    """Render an interactive Apache ECharts chart comparing compatibility across recommendations."""
    if recs.empty:
        return

    rows: list[dict[str, Any]] = []
    for _, r in recs.iterrows():
        short_title = str(r["title"])
        if len(short_title) > 20:
            short_title = short_title[:18] + "…"
        entry: dict[str, Any] = {
            "Movie": short_title,
            "Group match": float(r["compatibility"]),
        }
        p_scores = r.get("person_scores") if isinstance(r.get("person_scores"), dict) else {}
        if group_size > 1:
            for i in range(1, group_size + 1):
                label = f"Person {i}"
                entry[label] = float(p_scores.get(label, 0.0))
        rows.append(entry)

    chart_df = pd.DataFrame(rows)
    series: list[dict[str, Any]] = [
        {
            "type": "bar",
            "name": "Group match",
            "encode": {"x": "Movie", "y": "Group match"},
        }
    ]
    if group_size > 1:
        for i in range(1, group_size + 1):
            label = f"Person {i}"
            series.append(
                {
                    "type": "line",
                    "name": label,
                    "smooth": True,
                    "encode": {"x": "Movie", "y": label},
                }
            )

    option: dict[str, Any] = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 45, "right": 20, "top": 40, "bottom": 70},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
        "yAxis": {"type": "value", "min": 0, "max": 100, "name": "Match %"},
        "series": series,
    }
    st.echarts_chart(
        option,
        height=340,
        alt="Compatibility percentage for the top recommended movies across the group",
    )
