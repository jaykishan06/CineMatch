"""Build the unified real movie dataset (data/movies.csv) for CineMatch.

Combines real, publicly accessible IMDb and TMDB CSV datasets without
fabricating any ratings, descriptions, cast, or release information:
  - imdb_ind.csv       (IMDb Indian cinema: Hindi, Tamil, Telugu, Malayalam, Kannada, Marathi, Bengali, etc.)
  - imdb_top_1000.csv  (IMDb Top 1000 with posters, directors, cast, ratings)
  - weaviate.csv       (Recent TMDB movies up to 2024 with poster_path and genre_ids)
  - tmdb_yinghao.csv   (TMDB movies with cast, director, overview, ratings)
  - tmdb_5000_movies.csv (TMDB original_language & production_countries enrichment)
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

TMDB_GENRE_MAP: dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Sci-Fi",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}

ISO_LANG_MAP: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "bn": "Bengali",
    "pa": "Punjabi",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "cn": "Chinese",
    "ru": "Russian",
    "pt": "Portuguese",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "th": "Thai",
    "id": "Indonesian",
    "ar": "Arabic",
    "fa": "Persian",
    "he": "Hebrew",
    "hu": "Hungarian",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
}

CANONICAL_USER_LANGS = {
    "Hindi",
    "English",
    "Tamil",
    "Telugu",
    "Malayalam",
    "Kannada",
    "Marathi",
    "Bengali",
}

SOUTH_INDIAN_LANGS = {"Tamil", "Telugu", "Malayalam", "Kannada"}
HOLLYWOOD_COUNTRIES = {
    "United States of America",
    "USA",
    "US",
    "United Kingdom",
    "UK",
    "GB",
    "Canada",
    "Australia",
    "New Zealand",
    "Ireland",
}

GENRE_ALIASES = {
    "Science Fiction": "Sci-Fi",
    "Sci Fi": "Sci-Fi",
    "Film-Noir": "Crime",
    "Musical": "Music",
}


def normalize_title(title: Any) -> str:
    """Create a lowercase alphanumeric key for deduplication and matching."""
    if pd.isna(title):
        return ""
    text = str(title).lower().strip()
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def normalize_genres(raw: Any) -> str:
    """Normalize pipe- or comma-separated genre strings."""
    if pd.isna(raw):
        return ""
    text = str(raw).replace("|", ",")
    seen: list[str] = []
    for part in text.split(","):
        g = part.strip()
        if not g:
            continue
        g = GENRE_ALIASES.get(g, g)
        if g not in seen:
            seen.append(g)
    return ", ".join(seen)


def parse_year(value: Any) -> int | None:
    """Extract a 4-digit year safely."""
    if pd.isna(value):
        return None
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(value))
    if m:
        yr = int(m.group(1))
        if 1920 <= yr <= 2026:
            return yr
    return None


def parse_runtime(value: Any) -> int | None:
    """Extract integer runtime in minutes safely."""
    if pd.isna(value):
        return None
    m = re.search(r"(\d+)", str(value))
    if m:
        val = int(m.group(1))
        if 10 <= val <= 400:
            return val
    return None


def classify_language(raw_lang: Any) -> tuple[str, str]:
    """Return (primary_language, all_languages_display)."""
    if pd.isna(raw_lang):
        return "Other", ""
    text = str(raw_lang).strip()
    if not text:
        return "Other", ""
    # Handle ISO 2-letter code
    if len(text) == 2 and text.lower() in ISO_LANG_MAP:
        mapped = ISO_LANG_MAP[text.lower()]
        return mapped, mapped
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return "Other", ""
    # Prefer one of the core Indian/English languages if listed first or exclusively
    primary = parts[0]
    if primary not in CANONICAL_USER_LANGS:
        # Check if secondary is one of the requested languages? Keep honest primary!
        return primary, ", ".join(parts[:3])
    return primary, ", ".join(parts[:3])


def classify_industry(language: str, country: str = "", source: str = "") -> str:
    """Classify movie into Bollywood, Hollywood, South Indian Cinema, or International Cinema."""
    c_lower = (country or "").lower()
    if language == "Hindi" and ("india" in c_lower or source == "IMDb India" or not c_lower):
        return "Bollywood"
    if language in SOUTH_INDIAN_LANGS:
        return "South Indian Cinema"
    if language in {"Marathi", "Bengali"}:
        # Regional Indian cinema falls under International Cinema in the 4-bucket selector
        return "International Cinema"
    if language == "English":
        if "india" in c_lower and not any(hc.lower() in c_lower for hc in HOLLYWOOD_COUNTRIES):
            return "International Cinema"
        if any(hc.lower() in c_lower for hc in HOLLYWOOD_COUNTRIES) or not c_lower:
            return "Hollywood"
    return "International Cinema"


def parse_tmdb_genre_ids(raw: Any) -> str:
    """Convert stringified list of TMDB genre IDs to genre string."""
    if pd.isna(raw):
        return ""
    try:
        ids = ast.literal_eval(str(raw))
        if isinstance(ids, list):
            names = [TMDB_GENRE_MAP[i] for i in ids if i in TMDB_GENRE_MAP]
            return ", ".join(names)
    except (ValueError, SyntaxError):
        pass
    return ""


def parse_tmdb_json_names(raw: Any) -> str:
    """Extract 'name' fields from TMDB JSON list strings."""
    if pd.isna(raw):
        return ""
    try:
        items = json.loads(str(raw))
        if isinstance(items, list):
            return ", ".join(str(x.get("name", "")).strip() for x in items if x.get("name"))
    except (ValueError, TypeError):
        pass
    return ""


def clean_pipe_list(raw: Any, limit: int = 6) -> str:
    """Convert pipe-separated cast/director lists into comma-separated strings."""
    if pd.isna(raw):
        return ""
    parts = [p.strip() for p in str(raw).split("|") if p.strip()]
    return ", ".join(parts[:limit])


def build_unified_dataset(raw_dir: Path, out_path: Path) -> pd.DataFrame:
    """Load, clean, merge, enrich, and deduplicate all real source CSVs."""
    records: list[dict[str, Any]] = []

    # 1. Load TMDB 5000 metadata for language & country lookup by TMDB id
    tmdb5000_path = raw_dir / "tmdb_5000_movies.csv"
    tmdb_meta_by_id: dict[int, dict[str, str]] = {}
    tmdb_meta_by_title_year: dict[tuple[str, int], dict[str, str]] = {}
    if tmdb5000_path.exists():
        t5 = pd.read_csv(tmdb5000_path, low_memory=False)
        for row in t5.itertuples(index=False):
            tid = int(row.id) if pd.notna(row.id) else None
            lang_code = str(row.original_language).strip().lower() if pd.notna(row.original_language) else "en"
            lang_name = ISO_LANG_MAP.get(lang_code, lang_code.upper())
            countries = parse_tmdb_json_names(row.production_countries)
            yr = parse_year(row.release_date)
            meta = {"language": lang_name, "countries": countries, "tmdb_id": str(tid) if tid else ""}
            if tid is not None:
                tmdb_meta_by_id[tid] = meta
            if yr and pd.notna(row.title):
                tmdb_meta_by_title_year[(normalize_title(row.title), yr)] = meta

    # 2. Load IMDb Top 1000 (rich posters, ratings, directors, stars)
    imdb1000_path = raw_dir / "imdb_top_1000.csv"
    imdb1000_lookup: dict[tuple[str, int], dict[str, str]] = {}
    if imdb1000_path.exists():
        it = pd.read_csv(imdb1000_path, low_memory=False)
        for idx, row in it.iterrows():
            title = str(row["Series_Title"]).strip() if pd.notna(row["Series_Title"]) else ""
            yr = parse_year(row["Released_Year"])
            if not title or not yr:
                continue
            stars = [str(row[c]).strip() for c in ["Star1", "Star2", "Star3", "Star4"] if pd.notna(row[c])]
            cast = ", ".join(stars)
            director = str(row["Director"]).strip() if pd.notna(row["Director"]) else ""
            poster = str(row["Poster_Link"]).strip() if pd.notna(row["Poster_Link"]) else ""
            # Store higher-res IMDb/Amazon image variant? Keep exact verified base pattern when safe
            if "._V1_" in poster:
                poster = poster.split("._V1_")[0] + "._V1_SX300.jpg"
            overview = str(row["Overview"]).strip() if pd.notna(row["Overview"]) else ""
            genres = normalize_genres(row["Genre"])
            rating = float(row["IMDB_Rating"]) if pd.notna(row["IMDB_Rating"]) else None
            votes = int(row["No_of_Votes"]) if pd.notna(row["No_of_Votes"]) else 0
            runtime = parse_runtime(row["Runtime"])

            key = (normalize_title(title), yr)
            meta = tmdb_meta_by_title_year.get(key, {})
            lang = meta.get("language", "English")
            countries = meta.get("countries", "")
            tmdb_id = meta.get("tmdb_id", "")

            imdb1000_lookup[key] = {
                "poster_path": poster,
                "cast": cast,
                "director": director,
                "overview": overview,
                "language": lang,
            }

            if rating is None or not overview or not genres:
                continue
            records.append(
                {
                    "movie_id": f"imdb1k_{idx + 1}",
                    "tmdb_id": tmdb_id,
                    "title": title,
                    "genres": genres,
                    "overview": overview,
                    "language": lang,
                    "industry": classify_industry(lang, countries, source="IMDb Top 1000"),
                    "release_date": str(yr),
                    "release_year": yr,
                    "rating": round(rating, 1),
                    "vote_count": votes,
                    "cast": cast,
                    "director": director,
                    "poster_path": poster,
                    "runtime": runtime or 0,
                    "source": "IMDb",
                }
            )

    # 3. Load IMDb Indian Movies (Hindi, Tamil, Telugu, Malayalam, Kannada, Marathi, Bengali, etc.)
    imdb_ind_path = raw_dir / "imdb_ind.csv"
    indian_title_year_lookup: dict[tuple[str, int], dict[str, str]] = {}
    if imdb_ind_path.exists():
        ind = pd.read_csv(imdb_ind_path, low_memory=False)
        for row in ind.itertuples(index=False):
            title = str(row.title).strip() if pd.notna(row.title) else ""
            yr = parse_year(row.year)
            overview = str(row.description).strip() if pd.notna(row.description) else ""
            genres = normalize_genres(row.genre)
            rating = float(row.avg_vote) if pd.notna(row.avg_vote) else None
            votes = int(row.votes) if pd.notna(row.votes) else 0
            if not title or not yr or not overview or not genres or rating is None:
                continue
            # Keep solid quality entries to avoid ultra-obscure 5-vote rows
            if votes < 50:
                continue
            lang, _all_langs = classify_language(row.language)
            if lang == "Other":
                continue
            countries = str(row.country).strip() if pd.notna(row.country) else "India"
            actors_raw = str(row.actors).strip() if pd.notna(row.actors) else ""
            cast = ", ".join(p.strip() for p in actors_raw.split(",")[:6] if p.strip())
            director = str(row.director).strip() if pd.notna(row.director) else ""
            release_date = str(row.date_published).strip() if pd.notna(row.date_published) else str(yr)
            runtime = parse_runtime(row.duration)
            mid = str(row.imdb_title_id).strip() if pd.notna(row.imdb_title_id) else f"ind_{normalize_title(title)}_{yr}"

            key = (normalize_title(title), yr)
            poster = imdb1000_lookup.get(key, {}).get("poster_path", "")
            indian_title_year_lookup[key] = {"language": lang, "cast": cast, "director": director}

            records.append(
                {
                    "movie_id": mid,
                    "tmdb_id": "",
                    "title": title,
                    "genres": genres,
                    "overview": overview,
                    "language": lang,
                    "industry": classify_industry(lang, countries, source="IMDb India"),
                    "release_date": release_date,
                    "release_year": yr,
                    "rating": round(rating, 1),
                    "vote_count": votes,
                    "cast": cast,
                    "director": director,
                    "poster_path": poster,
                    "runtime": runtime or 0,
                    "source": "IMDb",
                }
            )

    # 4. Load TMDB Yinghao (rich cast + director + overview up to 2015) for lookup & records
    tmdb_y_path = raw_dir / "tmdb_yinghao.csv"
    tmdb_cast_by_id: dict[int, dict[str, str]] = {}
    tmdb_cast_by_ty: dict[tuple[str, int], dict[str, str]] = {}
    if tmdb_y_path.exists():
        ty = pd.read_csv(tmdb_y_path, low_memory=False)
        for row in ty.itertuples(index=False):
            tid = int(row.id) if pd.notna(row.id) else None
            title = str(row.original_title).strip() if pd.notna(row.original_title) else ""
            yr = parse_year(row.release_year)
            cast = clean_pipe_list(row.cast, limit=6)
            director = clean_pipe_list(row.director, limit=3)
            overview = str(row.overview).strip() if pd.notna(row.overview) else ""
            genres = normalize_genres(row.genres)
            rating = float(row.vote_average) if pd.notna(row.vote_average) else None
            votes = int(row.vote_count) if pd.notna(row.vote_count) else 0
            runtime = parse_runtime(row.runtime)
            if tid is not None:
                tmdb_cast_by_id[tid] = {"cast": cast, "director": director}
            if yr and title:
                tmdb_cast_by_ty[(normalize_title(title), yr)] = {"cast": cast, "director": director}

            if not title or not yr or not overview or not genres or rating is None:
                continue
            if votes < 150:
                continue
            meta = tmdb_meta_by_id.get(tid, {}) if tid is not None else {}
            key = (normalize_title(title), yr)
            if not meta:
                meta = tmdb_meta_by_title_year.get(key, {})
            lang = meta.get("language") or indian_title_year_lookup.get(key, {}).get("language", "English")
            countries = meta.get("countries", "")
            poster = imdb1000_lookup.get(key, {}).get("poster_path", "")

            records.append(
                {
                    "movie_id": f"tmdb_{tid}" if tid is not None else f"tmdby_{normalize_title(title)}_{yr}",
                    "tmdb_id": str(tid) if tid is not None else "",
                    "title": title,
                    "genres": genres,
                    "overview": overview,
                    "language": lang,
                    "industry": classify_industry(lang, countries, source="TMDB"),
                    "release_date": str(row.release_date).strip() if pd.notna(row.release_date) else str(yr),
                    "release_year": yr,
                    "rating": round(rating, 1),
                    "vote_count": votes,
                    "cast": cast,
                    "director": director,
                    "poster_path": poster,
                    "runtime": runtime or 0,
                    "source": "TMDB",
                }
            )

    # 5. Load Weaviate TMDB movies (recent up to 2024 WITH real poster_path!)
    weav_path = raw_dir / "weaviate.csv"
    if weav_path.exists():
        wv = pd.read_csv(weav_path, low_memory=False)
        for row in wv.itertuples(index=False):
            tid = int(row.id) if pd.notna(row.id) else None
            title = str(row.title).strip() if pd.notna(row.title) else ""
            yr = parse_year(row.year) or parse_year(row.release_date)
            overview = str(row.overview).strip() if pd.notna(row.overview) else ""
            genres = normalize_genres(parse_tmdb_genre_ids(row.genre_ids))
            rating = float(row.vote_average) if pd.notna(row.vote_average) else None
            votes = int(row.vote_count) if pd.notna(row.vote_count) else 0
            if not title or not yr or not overview or not genres or rating is None or votes < 20:
                continue
            lang_code = str(row.original_language).strip().lower() if pd.notna(row.original_language) else "en"
            lang = ISO_LANG_MAP.get(lang_code, lang_code.upper())
            poster = str(row.poster_path).strip() if pd.notna(row.poster_path) else ""
            key = (normalize_title(title), yr)
            meta = tmdb_meta_by_id.get(tid, {}) if tid is not None else tmdb_meta_by_title_year.get(key, {})
            countries = meta.get("countries", "")

            credits_info = (
                tmdb_cast_by_id.get(tid) if tid is not None else None
            ) or tmdb_cast_by_ty.get(key) or imdb1000_lookup.get(key) or indian_title_year_lookup.get(key) or {}
            cast = credits_info.get("cast", "")
            director = credits_info.get("director", "")

            records.append(
                {
                    "movie_id": f"tmdb_{tid}" if tid is not None else f"wv_{normalize_title(title)}_{yr}",
                    "tmdb_id": str(tid) if tid is not None else "",
                    "title": title,
                    "genres": genres,
                    "overview": overview,
                    "language": lang,
                    "industry": classify_industry(lang, countries, source="TMDB"),
                    "release_date": str(row.release_date).strip() if pd.notna(row.release_date) else str(yr),
                    "release_year": yr,
                    "rating": round(rating, 1),
                    "vote_count": votes,
                    "cast": cast,
                    "director": director,
                    "poster_path": poster,
                    "runtime": 0,
                    "source": "TMDB",
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No records loaded from raw CSV files.")

    # Compute completeness score to keep best record per (normalized_title, release_year)
    df["_norm_key"] = df["title"].map(normalize_title) + "_" + df["release_year"].astype(str)
    df["_has_poster"] = (df["poster_path"].fillna("").str.len() > 0).astype(int)
    df["_has_cast"] = (df["cast"].fillna("").str.len() > 0).astype(int)
    df["_has_dir"] = (df["director"].fillna("").str.len() > 0).astype(int)
    df["_is_tmdb_poster"] = df["poster_path"].fillna("").str.startswith("/").astype(int)
    df["_score"] = (
        df["_is_tmdb_poster"] * 3
        + df["_has_poster"] * 4
        + df["_has_cast"] * 3
        + df["_has_dir"] * 2
        + (df["runtime"] > 0).astype(int)
        + (df["vote_count"].clip(upper=500000) / 500000.0)
    )

    # Backfill missing fields across duplicates before dropping duplicates
    df = df.sort_values("_score", ascending=False).reset_index(drop=True)
    for col in ["poster_path", "cast", "director", "tmdb_id"]:
        non_empty = df[df[col].fillna("").astype(str).str.len() > 0].drop_duplicates("_norm_key").set_index("_norm_key")[col]
        mask = df[col].fillna("").astype(str).str.len() == 0
        df.loc[mask, col] = df.loc[mask, "_norm_key"].map(non_empty).fillna("")

    runtime_map = df[df["runtime"] > 0].drop_duplicates("_norm_key").set_index("_norm_key")["runtime"]
    df.loc[df["runtime"] == 0, "runtime"] = df.loc[df["runtime"] == 0, "_norm_key"].map(runtime_map).fillna(0).astype(int)

    df = df.drop_duplicates(subset=["_norm_key"], keep="first").copy()

    # Clean duplicate movie_ids just in case
    df = df.drop_duplicates(subset=["movie_id"], keep="first").copy()

    # Drop temporary helper columns
    df = df.drop(columns=["_norm_key", "_has_poster", "_has_cast", "_has_dir", "_is_tmdb_poster", "_score"])

    # Clean language & rating bounds
    df["rating"] = df["rating"].clip(1.0, 10.0).round(1)
    df["release_year"] = df["release_year"].astype(int)
    df["vote_count"] = df["vote_count"].astype(int)
    df["runtime"] = df["runtime"].astype(int)

    # Sort by popularity/votes descending
    df = df.sort_values(["vote_count", "rating"], ascending=[False, False]).reset_index(drop=True)

    # Enforce clean column order
    cols = [
        "movie_id",
        "tmdb_id",
        "title",
        "genres",
        "overview",
        "language",
        "industry",
        "release_date",
        "release_year",
        "rating",
        "vote_count",
        "cast",
        "director",
        "poster_path",
        "runtime",
        "source",
    ]
    df = df[cols]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("raw_data")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/movies.csv")
    dataset = build_unified_dataset(raw, out)
    print(f"Saved {len(dataset):,} real movies to {out}")
    print("\nLanguages:\n", dataset["language"].value_counts().head(12).to_string())
    print("\nIndustries:\n", dataset["industry"].value_counts().to_string())
    print("\nYear ranges:")
    print("  2020-2026:", int((dataset["release_year"] >= 2020).sum()))
    print("  2015-2019:", int(((dataset["release_year"] >= 2015) & (dataset["release_year"] <= 2019)).sum()))
    print("  2010-2014:", int(((dataset["release_year"] >= 2010) & (dataset["release_year"] <= 2014)).sum()))
    print("  Before 2010:", int((dataset["release_year"] < 2010).sum()))
    print("\nPosters available:", int((dataset["poster_path"].fillna("").str.len() > 0).sum()))
    print("Cast available:", int((dataset["cast"].fillna("").str.len() > 0).sum()))
    print("Director available:", int((dataset["director"].fillna("").str.len() > 0).sum()))
