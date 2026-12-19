"""Content-based recommendation engine using TF-IDF, Cosine Similarity, and structured matching."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import PRIMARY_LANGUAGES, RELEASE_PERIOD_BOUNDS
from src.preprocessing import build_preference_query_text, parse_csv_tokens

DEFAULT_PREFERENCES: dict[str, Any] = {
    "genres": [],
    "language": "No Preference",
    "industry": "No Preference",
    "min_rating": 6.0,
    "release_period": "Any Year",
    "actors": [],
    "directors": [],
}


def sanitize_preferences(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a person's preference dictionary."""
    prefs = dict(DEFAULT_PREFERENCES)
    if not raw:
        return prefs

    genres = raw.get("genres") or []
    prefs["genres"] = [str(g).strip() for g in genres if str(g).strip()]

    lang = str(raw.get("language") or "No Preference").strip()
    prefs["language"] = lang if lang else "No Preference"

    ind = str(raw.get("industry") or "No Preference").strip()
    prefs["industry"] = ind if ind else "No Preference"

    try:
        rating = float(raw.get("min_rating", 6.0))
    except (TypeError, ValueError):
        rating = 6.0
    prefs["min_rating"] = max(1.0, min(10.0, rating))

    period = str(raw.get("release_period") or "Any Year").strip()
    prefs["release_period"] = period if period in RELEASE_PERIOD_BOUNDS else "Any Year"

    actors = raw.get("actors") or []
    if isinstance(actors, str):
        actors = parse_csv_tokens(actors)
    prefs["actors"] = [str(a).strip() for a in actors if str(a).strip()]

    directors = raw.get("directors") or []
    if isinstance(directors, str):
        directors = parse_csv_tokens(directors)
    prefs["directors"] = [str(d).strip() for d in directors if str(d).strip()]

    return prefs


def compute_strict_mask(df: pd.DataFrame, preferences: dict[str, Any]) -> np.ndarray:
    """Boolean mask of movies strictly matching rating, release period, language, and industry."""
    prefs = sanitize_preferences(preferences)
    mask = (df["rating"] >= prefs["min_rating"]).to_numpy(dtype=bool, copy=True)

    lo, hi = RELEASE_PERIOD_BOUNDS.get(prefs["release_period"], (1900, 2026))
    mask = mask & ((df["release_year"] >= lo) & (df["release_year"] <= hi)).to_numpy(dtype=bool)

    lang = prefs["language"]
    if lang == "Other":
        mask = mask & (~df["language"].isin(PRIMARY_LANGUAGES)).to_numpy(dtype=bool)
    elif lang != "No Preference":
        mask = mask & (df["language"].str.lower() == lang.lower()).to_numpy(dtype=bool)

    ind = prefs["industry"]
    if ind != "No Preference":
        mask = mask & (df["industry"].str.lower() == ind.lower()).to_numpy(dtype=bool)

    return mask


def compute_person_scores(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: spmatrix,
    preferences: dict[str, Any],
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Compute transparent 0–100 compatibility scores for every movie for one person.

    Component weights (before optional actor/director bonus):
      - TF-IDF Cosine Similarity : 30%
      - Genre overlap score      : 30%
      - Language match           : 15%
      - Industry match           : 10%
      - Rating & vote confidence : 10%
      - Release period match     :  5%
    Direct actor/director matches add a bonus (up to +12 pts, capped at 100).
    """
    prefs = sanitize_preferences(preferences)
    n = len(df)
    if n == 0:
        return np.array([], dtype=float), {"matched_genres": [], "actors": [], "directors": []}

    # 1. TF-IDF Cosine Similarity (30%)
    query_text = build_preference_query_text(prefs)
    if query_text:
        query_vec = vectorizer.transform([query_text])
        raw_sim = cosine_similarity(query_vec, tfidf_matrix).ravel()
        # Normalize relative to the strongest matches so scores use a meaningful 0–1 scale
        high_ref = float(np.percentile(raw_sim, 99.8)) if n >= 50 else float(raw_sim.max())
        denom = max(high_ref, 0.15)
        tfidf_score = np.clip(raw_sim / denom, 0.0, 1.0)
    else:
        tfidf_score = np.full(n, 0.5, dtype=float)

    # 2. Genre Matching (30%) — recall-weighted F-style score over user's selected genres
    user_genres = {g.lower() for g in prefs["genres"]}
    if user_genres:
        genre_scores = np.zeros(n, dtype=float)
        user_len = len(user_genres)
        for i, movie_genres in enumerate(df["genre_set"]):
            if not movie_genres:
                continue
            inter = len(user_genres & movie_genres)
            if inter == 0:
                continue
            recall = inter / user_len
            union = len(user_genres | movie_genres)
            jaccard = inter / union if union else 0.0
            genre_scores[i] = 0.65 * recall + 0.35 * jaccard
    else:
        genre_scores = np.full(n, 0.5, dtype=float)

    # 3. Language Matching (15%)
    lang = prefs["language"]
    if lang == "No Preference":
        lang_score = np.ones(n, dtype=float)
    elif lang == "Other":
        lang_score = (~df["language"].isin(PRIMARY_LANGUAGES)).astype(float).to_numpy()
    else:
        lang_score = (df["language"].str.lower() == lang.lower()).astype(float).to_numpy()

    # 4. Industry Matching (10%)
    ind = prefs["industry"]
    if ind == "No Preference":
        ind_score = np.ones(n, dtype=float)
    else:
        ind_score = (df["industry"].str.lower() == ind.lower()).astype(float).to_numpy()

    # 5. Rating & Vote-Count Confidence (10%)
    rating_norm = (df["rating"].to_numpy(dtype=float) / 10.0).clip(0.0, 1.0)
    log_votes = np.log1p(df["vote_count"].to_numpy(dtype=float))
    max_log_votes = max(float(log_votes.max()), 1.0)
    vote_conf = np.clip(log_votes / max_log_votes, 0.0, 1.0)
    quality_score = 0.75 * rating_norm + 0.25 * vote_conf

    # 6. Release Period Match (5%)
    lo, hi = RELEASE_PERIOD_BOUNDS.get(prefs["release_period"], (1900, 2026))
    year_match = ((df["release_year"] >= lo) & (df["release_year"] <= hi)).astype(float).to_numpy()

    total = (
        0.30 * tfidf_score
        + 0.30 * genre_scores
        + 0.15 * lang_score
        + 0.10 * ind_score
        + 0.10 * quality_score
        + 0.05 * year_match
    ) * 100.0

    # Optional rating shortfall penalty when scoring a union pool for groups
    rating_gap = np.maximum(0.0, prefs["min_rating"] - df["rating"].to_numpy(dtype=float))
    total -= rating_gap * 8.0

    # Optional actor / director direct match bonus
    bonus = np.zeros(n, dtype=float)
    cast_series = df["cast_lower"]
    dir_series = df["director_lower"]
    for actor in prefs["actors"]:
        a_low = actor.lower()
        if len(a_low) >= 2:
            matched = cast_series.str.contains(a_low, regex=False, na=False).to_numpy()
            bonus += matched.astype(float) * 8.0
    for director in prefs["directors"]:
        d_low = director.lower()
        if len(d_low) >= 2:
            matched = dir_series.str.contains(d_low, regex=False, na=False).to_numpy()
            bonus += matched.astype(float) * 10.0

    total = np.clip(total + np.minimum(bonus, 12.0), 0.0, 100.0)
    return total, {"actors": prefs["actors"], "directors": prefs["directors"], "genres": prefs["genres"]}


def build_single_explanation(row: pd.Series, preferences: dict[str, Any]) -> str:
    """Create a clear, honest explanation of why a movie matched a single user's preferences."""
    prefs = sanitize_preferences(preferences)
    reasons: list[str] = []

    user_genres = {g.lower(): g for g in prefs["genres"]}
    movie_genres = row["genre_set"] if isinstance(row.get("genre_set"), (set, frozenset)) else frozenset()
    matched_genres = [user_genres[g] for g in movie_genres if g in user_genres]
    if matched_genres:
        reasons.append(f"matches {', '.join(sorted(matched_genres))}")

    lang = prefs["language"]
    if lang != "No Preference":
        if (lang == "Other" and row["language"] not in PRIMARY_LANGUAGES) or (
            row["language"].lower() == lang.lower()
        ):
            reasons.append(f"{row['language']} language match")

    ind = prefs["industry"]
    if ind != "No Preference" and row["industry"].lower() == ind.lower():
        reasons.append(f"{row['industry']}")

    cast_low = str(row.get("cast", "")).lower()
    matched_actors = [a for a in prefs["actors"] if a.lower() in cast_low and len(a) >= 2]
    if matched_actors:
        reasons.append(f"stars {', '.join(matched_actors)}")

    dir_low = str(row.get("director", "")).lower()
    matched_dirs = [d for d in prefs["directors"] if d.lower() in dir_low and len(d) >= 2]
    if matched_dirs:
        reasons.append(f"directed by {', '.join(matched_dirs)}")

    if row["rating"] >= 8.0:
        reasons.append(f"critically acclaimed ({row['rating']:.1f}/10)")
    elif row["rating"] >= prefs["min_rating"]:
        reasons.append(f"strong rating ({row['rating']:.1f}/10)")

    if not reasons:
        return (
            f"Ranked by TF-IDF content similarity and {row['rating']:.1f}/10 rating "
            f"across {row['vote_count']:,} votes."
        )
    return "Recommended because it " + "; ".join(reasons) + "."


def recommend_for_person(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: spmatrix,
    preferences: dict[str, Any],
    top_n: int = 10,
) -> pd.DataFrame:
    """Return top-N movie recommendations for a single user using strict filtering + scoring."""
    prefs = sanitize_preferences(preferences)
    scores, _ = compute_person_scores(df, vectorizer, tfidf_matrix, prefs)
    strict_mask = compute_strict_mask(df, prefs)

    if not strict_mask.any():
        return pd.DataFrame(columns=[*df.columns, "compatibility", "person_scores", "why_recommended"])

    result = df.loc[strict_mask].copy()
    result["compatibility"] = np.round(scores[strict_mask], 1)
    result = result.sort_values(["compatibility", "rating", "vote_count"], ascending=[False, False, False])
    result = result.drop_duplicates(subset=["title_norm"]).head(top_n).copy()
    result["person_scores"] = result["compatibility"].map(lambda s: {"Person 1": float(s)})
    result["why_recommended"] = result.apply(lambda r: build_single_explanation(r, prefs), axis=1)
    return result.reset_index(drop=True)


def search_movies_by_title(df: pd.DataFrame, query: str, limit: int = 24) -> pd.DataFrame:
    """Case-insensitive movie title search prioritizing exact/prefix matches."""
    q = (query or "").strip().lower()
    if not q:
        return df.head(limit).copy()

    title_lower = df["title"].str.lower()
    contains_mask = title_lower.str.contains(q, regex=False, na=False)
    matches = df.loc[contains_mask].copy()
    if matches.empty:
        return matches

    matches["_exact"] = (matches["title"].str.lower() == q).astype(int)
    matches["_prefix"] = matches["title"].str.lower().str.startswith(q).astype(int)
    matches = matches.sort_values(
        ["_exact", "_prefix", "vote_count", "rating"],
        ascending=[False, False, False, False],
    )
    return matches.drop(columns=["_exact", "_prefix"]).head(limit).reset_index(drop=True)


def find_similar_movies(
    df: pd.DataFrame,
    tfidf_matrix: spmatrix,
    movie_id: str,
    top_n: int = 6,
) -> pd.DataFrame:
    """Return top-N movies most similar in TF-IDF content space to the given movie."""
    hits = df.index[df["movie_id"] == movie_id].tolist()
    if not hits:
        return pd.DataFrame()
    idx = hits[0]
    sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    sim[idx] = -1.0  # Exclude the movie itself
    top_indices = np.argsort(sim)[::-1][:top_n]
    out = df.iloc[top_indices].copy()
    out["similarity_pct"] = np.round(np.clip(sim[top_indices], 0.0, 1.0) * 100.0, 1)
    return out.reset_index(drop=True)
