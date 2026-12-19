"""Balanced group movie recommendation algorithm for 1 to 4 viewers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_loader import PRIMARY_LANGUAGES, RELEASE_PERIOD_BOUNDS
from src.recommendation_engine import (
    build_single_explanation,
    compute_person_scores,
    compute_strict_mask,
    sanitize_preferences,
)


@dataclass
class GroupRecommendationResult:
    """Structured output of a 1–4 person CineMatch recommendation run."""

    recommendations: pd.DataFrame
    common_genres: list[str]
    different_genres: dict[str, list[str]]  # genre -> list of person labels who picked it
    overall_compatibility: float
    per_person_avg_satisfaction: dict[str, float]
    group_size: int
    used_balanced_pool: bool = False
    empty_reason: str = ""
    preferences_list: list[dict[str, Any]] = field(default_factory=list)


def analyze_group_interests(
    preferences_list: list[dict[str, Any]],
) -> tuple[list[str], dict[str, list[str]]]:
    """Identify genres shared by all people vs genres preferred by only some people."""
    k = len(preferences_list)
    if k == 0:
        return [], {}

    genre_to_people: dict[str, list[str]] = {}
    for idx, raw in enumerate(preferences_list, start=1):
        prefs = sanitize_preferences(raw)
        label = f"Person {idx}"
        for g in prefs["genres"]:
            genre_to_people.setdefault(g, [])
            if label not in genre_to_people[g]:
                genre_to_people[g].append(label)

    common = sorted(g for g, people in genre_to_people.items() if len(people) == k)
    different = {
        g: people
        for g, people in sorted(genre_to_people.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        if 0 < len(people) < k
    }
    return common, different


def _build_group_explanation(
    row: pd.Series,
    preferences_list: list[dict[str, Any]],
    person_scores: dict[str, float],
    common_genres: list[str],
) -> str:
    """Generate an honest, per-movie explanation tailored to a group of 2–4 people."""
    movie_genres = row["genre_set"] if isinstance(row.get("genre_set"), (set, frozenset)) else frozenset()
    matched_common = [g for g in common_genres if g.lower() in movie_genres]

    who_matched_genre: list[str] = []
    matched_credits: list[str] = []
    for idx, raw in enumerate(preferences_list, start=1):
        prefs = sanitize_preferences(raw)
        p_label = f"Person {idx}"
        p_genres = [g for g in prefs["genres"] if g.lower() in movie_genres]
        if p_genres:
            who_matched_genre.append(f"{p_label} ({', '.join(p_genres[:2])})")

        cast_low = str(row.get("cast", "")).lower()
        dir_low = str(row.get("director", "")).lower()
        for a in prefs["actors"]:
            if len(a) >= 2 and a.lower() in cast_low:
                matched_credits.append(f"{a} for {p_label}")
        for d in prefs["directors"]:
            if len(d) >= 2 and d.lower() in dir_low:
                matched_credits.append(f"dir. {d} for {p_label}")

    parts: list[str] = []
    if matched_common:
        parts.append(f"hits shared genre(s) {', '.join(matched_common)}")
    elif who_matched_genre:
        parts.append(f"bridges tastes for {'; '.join(who_matched_genre[:4])}")

    if matched_credits:
        parts.append(f"features {', '.join(matched_credits[:2])}")

    vals = list(person_scores.values())
    if vals:
        spread = max(vals) - min(vals)
        if spread <= 12:
            parts.append("balanced satisfaction across everyone")
        else:
            best_p = max(person_scores, key=lambda k: person_scores[k])
            parts.append(f"strongest fit for {best_p} while keeping group score balanced")

    parts.append(f"rated {row['rating']:.1f}/10 ({row['language']})")
    return "Recommended because it " + "; ".join(parts) + "."


def _build_empty_reason(df: pd.DataFrame, preferences_list: list[dict[str, Any]]) -> str:
    """Explain which filter combination yielded zero matching movies."""
    if df.empty:
        return "The movie dataset is currently empty."

    hints: list[str] = []
    for idx, raw in enumerate(preferences_list, start=1):
        prefs = sanitize_preferences(raw)
        label = f"Person {idx}"
        lo, hi = RELEASE_PERIOD_BOUNDS.get(prefs["release_period"], (1900, 2026))
        sub = df[(df["release_year"] >= lo) & (df["release_year"] <= hi)]
        if sub.empty:
            hints.append(f"{label}'s release period ({prefs['release_period']}) has no movies.")
            continue
        sub_r = sub[sub["rating"] >= prefs["min_rating"]]
        if sub_r.empty:
            hints.append(
                f"No movies in {prefs['release_period']} meet {label}'s minimum rating of {prefs['min_rating']:.1f}."
            )
            continue
        lang = prefs["language"]
        if lang == "Other":
            sub_l = sub_r[~sub_r["language"].isin(PRIMARY_LANGUAGES)]
        elif lang != "No Preference":
            sub_l = sub_r[sub_r["language"].str.lower() == lang.lower()]
        else:
            sub_l = sub_r
        if sub_l.empty:
            hints.append(
                f"No {lang} movies in {prefs['release_period']} have rating ≥ {prefs['min_rating']:.1f}."
            )
            continue
        ind = prefs["industry"]
        if ind != "No Preference":
            sub_i = sub_l[sub_l["industry"].str.lower() == ind.lower()]
            if sub_i.empty:
                hints.append(
                    f"No {lang} / {ind} movies match {label}'s filters (rating ≥ {prefs['min_rating']:.1f}, {prefs['release_period']})."
                )
    if hints:
        return " ".join(hints)
    return "No movies matched all selected filters. Try lowering the minimum rating or broadening language/year filters."


def recommend_for_group(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: spmatrix,
    preferences_list: list[dict[str, Any]],
    top_n: int = 10,
) -> GroupRecommendationResult:
    """Compute balanced recommendations for 1 to 4 people.

    Algorithm:
      1. Compute individual 0–100 preference scores for each person separately.
      2. For 1 person, filter strictly by that person's constraints.
      3. For 2–4 people:
         - First look for movies strictly satisfying ALL members.
         - If too few (< 3) strictly satisfy everyone (because tastes/languages differ),
           expand the candidate pool to the union of each person's strict matches so
           the algorithm can propose genuinely balanced compromise films instead of
           failing or ignoring one person.
         - Combine individual scores via a fairness-aware Average + Least-Misery hybrid:
               group_score = 0.55 * mean(s) + 0.45 * min(s) - 0.08 * (max(s) - min(s))
           clamped to [0, 100].
      4. Deduplicate strictly by normalized title so no movie appears twice.
    """
    if not preferences_list or len(preferences_list) > 4:
        raise ValueError("CineMatch supports between 1 and 4 people.")

    clean_prefs = [sanitize_preferences(p) for p in preferences_list]
    k = len(clean_prefs)
    common_genres, different_genres = analyze_group_interests(clean_prefs)

    if df.empty:
        return GroupRecommendationResult(
            recommendations=pd.DataFrame(),
            common_genres=common_genres,
            different_genres=different_genres,
            overall_compatibility=0.0,
            per_person_avg_satisfaction={},
            group_size=k,
            empty_reason="Movie dataset is empty.",
            preferences_list=clean_prefs,
        )

    # Step 1: Score every movie independently for each person
    all_scores: list[np.ndarray] = []
    strict_masks: list[np.ndarray] = []
    for prefs in clean_prefs:
        scores, _ = compute_person_scores(df, vectorizer, tfidf_matrix, prefs)
        mask = compute_strict_mask(df, prefs)
        all_scores.append(scores)
        strict_masks.append(mask)

    score_matrix = np.vstack(all_scores)  # shape: (k, n_movies)

    # Step 2: Candidate pool selection
    used_balanced_pool = False
    intersection_mask = np.logical_and.reduce(strict_masks)
    if k == 1:
        candidate_mask = strict_masks[0]
    elif int(intersection_mask.sum()) >= top_n:
        candidate_mask = intersection_mask
    else:
        union_mask = np.logical_or.reduce(strict_masks)
        candidate_mask = union_mask
        used_balanced_pool = True

    if not candidate_mask.any():
        return GroupRecommendationResult(
            recommendations=pd.DataFrame(),
            common_genres=common_genres,
            different_genres=different_genres,
            overall_compatibility=0.0,
            per_person_avg_satisfaction={f"Person {i}": 0.0 for i in range(1, k + 1)},
            group_size=k,
            used_balanced_pool=used_balanced_pool,
            empty_reason=_build_empty_reason(df, clean_prefs),
            preferences_list=clean_prefs,
        )

    # Step 3: Balanced Group Compatibility Score
    if k == 1:
        group_scores = score_matrix[0]
    else:
        mean_s = score_matrix.mean(axis=0)
        min_s = score_matrix.min(axis=0)
        max_s = score_matrix.max(axis=0)
        spread = max_s - min_s
        group_scores = np.clip(0.55 * mean_s + 0.45 * min_s - 0.08 * spread, 0.0, 100.0)

    # Step 4: Rank and deduplicate
    indices = np.where(candidate_mask)[0]
    candidates = df.iloc[indices].copy()
    candidates["compatibility"] = np.round(group_scores[indices], 1)

    for i in range(k):
        candidates[f"_p{i + 1}"] = np.round(score_matrix[i, indices], 1)

    candidates = candidates.sort_values(
        ["compatibility", "rating", "vote_count"],
        ascending=[False, False, False],
    )
    candidates = candidates.drop_duplicates(subset=["title_norm"], keep="first").head(top_n).copy()

    # Pack per-person score dictionary & explanation
    person_score_dicts: list[dict[str, float]] = []
    explanations: list[str] = []
    for _, row in candidates.iterrows():
        p_dict = {f"Person {i + 1}": float(row[f"_p{i + 1}"]) for i in range(k)}
        person_score_dicts.append(p_dict)
        if k == 1:
            explanations.append(build_single_explanation(row, clean_prefs[0]))
        else:
            explanations.append(_build_group_explanation(row, clean_prefs, p_dict, common_genres))

    candidates["person_scores"] = person_score_dicts
    candidates["why_recommended"] = explanations
    candidates = candidates.drop(columns=[f"_p{i + 1}" for i in range(k)]).reset_index(drop=True)

    overall_compat = round(float(candidates["compatibility"].mean()), 1) if len(candidates) else 0.0
    per_person_avg = {
        f"Person {i + 1}": round(
            float(np.mean([d[f"Person {i + 1}"] for d in person_score_dicts])), 1
        )
        for i in range(k)
    }

    return GroupRecommendationResult(
        recommendations=candidates,
        common_genres=common_genres,
        different_genres=different_genres,
        overall_compatibility=overall_compat,
        per_person_avg_satisfaction=per_person_avg,
        group_size=k,
        used_balanced_pool=used_balanced_pool,
        preferences_list=clean_prefs,
    )
