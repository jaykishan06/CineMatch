"""Feature preprocessing and TF-IDF vectorization for CineMatch."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text: Any) -> str:
    """Lowercase and strip non-alphanumeric noise from free text."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = str(text).lower()
    value = re.sub(r"[^a-z0-9\s\-]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def entity_token(name: str) -> str:
    """Turn a multi-word name ('Christopher Nolan') into a single searchable token."""
    cleaned = re.sub(r"[^a-z0-9]", "", name.lower())
    return cleaned


def parse_csv_tokens(raw: Any) -> list[str]:
    """Split a comma-separated string into stripped non-empty tokens."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def parse_genre_set(raw: Any) -> frozenset[str]:
    """Parse genres string into a lowercase hashable frozenset for fast matching."""
    return frozenset(g.lower() for g in parse_csv_tokens(raw))


def build_movie_soup(row: pd.Series | Any) -> str:
    """Build a weighted text representation combining genres, overview, credits, and metadata."""
    genres_list = parse_csv_tokens(row.get("genres", ""))
    genre_tokens = " ".join(entity_token(g) for g in genres_list)

    cast_list = parse_csv_tokens(row.get("cast", ""))[:6]
    cast_tokens = " ".join(entity_token(c) for c in cast_list)

    dir_list = parse_csv_tokens(row.get("director", ""))[:3]
    dir_tokens = " ".join(entity_token(d) for d in dir_list)

    lang_token = entity_token(str(row.get("language", "")))
    ind_token = entity_token(str(row.get("industry", "")))
    overview_clean = clean_text(row.get("overview", ""))

    # Repeat high-signal categorical fields to weight them appropriately in TF-IDF space
    parts = [
        " ".join([genre_tokens] * 3),
        " ".join([dir_tokens] * 2),
        cast_tokens,
        " ".join([lang_token] * 2),
        " ".join([ind_token] * 2),
        overview_clean,
    ]
    return " ".join(p for p in parts if p).strip()


def prepare_movie_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach preprocessed helper columns used by the recommendation engine."""
    enriched = df.copy()
    enriched["genre_set"] = enriched["genres"].map(parse_genre_set)
    enriched["cast_lower"] = enriched["cast"].str.lower()
    enriched["director_lower"] = enriched["director"].str.lower()
    enriched["title_norm"] = enriched["title"].map(lambda t: re.sub(r"[^a-z0-9]+", "", str(t).lower()))
    enriched["content_soup"] = enriched.apply(build_movie_soup, axis=1)
    return enriched


def build_tfidf_model(df: pd.DataFrame) -> tuple[TfidfVectorizer, spmatrix]:
    """Fit a TF-IDF vectorizer over the prepared movie corpus.

    Returns the fitted vectorizer and sparse TF-IDF document matrix.
    """
    if "content_soup" not in df.columns:
        df = prepare_movie_features(df)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(df["content_soup"].fillna(""))
    return vectorizer, tfidf_matrix


def build_preference_query_text(preferences: dict[str, Any]) -> str:
    """Convert one person's preference dictionary into a TF-IDF query string."""
    parts: list[str] = []

    genres = preferences.get("genres") or []
    if genres:
        genre_tokens = " ".join(entity_token(g) for g in genres)
        parts.extend([genre_tokens] * 4)

    language = str(preferences.get("language", "No Preference")).strip()
    if language and language not in {"No Preference", "Other"}:
        tok = entity_token(language)
        parts.extend([tok] * 2)

    industry = str(preferences.get("industry", "No Preference")).strip()
    if industry and industry != "No Preference":
        tok = entity_token(industry)
        parts.extend([tok] * 2)

    actors = preferences.get("actors") or []
    if isinstance(actors, str):
        actors = parse_csv_tokens(actors)
    if actors:
        actor_tokens = " ".join(entity_token(a) for a in actors if a.strip())
        if actor_tokens:
            parts.extend([actor_tokens] * 3)

    directors = preferences.get("directors") or []
    if isinstance(directors, str):
        directors = parse_csv_tokens(directors)
    if directors:
        dir_tokens = " ".join(entity_token(d) for d in directors if d.strip())
        if dir_tokens:
            parts.extend([dir_tokens] * 4)

    return " ".join(parts).strip()
