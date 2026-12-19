"""Data loading, schema validation, and domain constants for CineMatch."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_PATH: Final[Path] = PROJECT_ROOT / "data" / "movies.csv"
LOGO_PATH: Final[Path] = PROJECT_ROOT / "assets" / "logo.png"

GENRE_OPTIONS: Final[list[str]] = [
    "Action",
    "Comedy",
    "Thriller",
    "Romance",
    "Drama",
    "Horror",
    "Sci-Fi",
    "Adventure",
    "Mystery",
    "Animation",
    "Crime",
    "Fantasy",
]

PRIMARY_LANGUAGES: Final[list[str]] = [
    "Hindi",
    "English",
    "Tamil",
    "Telugu",
    "Malayalam",
    "Kannada",
    "Marathi",
    "Bengali",
]

LANGUAGE_OPTIONS: Final[list[str]] = [
    "No Preference",
    *PRIMARY_LANGUAGES,
    "Other",
]

INDUSTRY_OPTIONS: Final[list[str]] = [
    "No Preference",
    "Bollywood",
    "Hollywood",
    "South Indian Cinema",
    "International Cinema",
]

RELEASE_PERIOD_OPTIONS: Final[list[str]] = [
    "Any Year",
    "2020–2026",
    "2015–2019",
    "2010–2014",
    "Before 2010",
]

RELEASE_PERIOD_BOUNDS: Final[dict[str, tuple[int, int]]] = {
    "Any Year": (1900, 2026),
    "2020–2026": (2020, 2026),
    "2015–2019": (2015, 2019),
    "2010–2014": (2010, 2014),
    "Before 2010": (1900, 2009),
}

REQUIRED_COLUMNS: Final[set[str]] = {
    "movie_id",
    "title",
    "genres",
    "overview",
    "language",
    "industry",
    "release_year",
    "rating",
    "vote_count",
}


def load_movies_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the local CSV movie dataset.

    Missing optional fields are cleanly filled so downstream preprocessing
    and UI rendering never crash on NaN values.
    """
    path = Path(csv_path) if csv_path else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Movie dataset not found at '{path}'. "
            "Run scripts/build_dataset.py to generate data/movies.csv."
        )

    df = pd.read_csv(path, low_memory=False)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Ensure optional columns exist
    for col in ("tmdb_id", "release_date", "cast", "director", "poster_path", "source"):
        if col not in df.columns:
            df[col] = ""
    if "runtime" not in df.columns:
        df["runtime"] = 0

    # Clean text columns safely
    text_cols = [
        "movie_id",
        "tmdb_id",
        "title",
        "genres",
        "overview",
        "language",
        "industry",
        "release_date",
        "cast",
        "director",
        "poster_path",
        "source",
    ]
    for col in text_cols:
        series = df[col]
        df[col] = series.where(series.notna(), "").astype(str).str.strip()

    # Clean numeric columns
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0).clip(0.0, 10.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce").fillna(0).astype(int)

    # Filter out unusable rows without title/genres/overview/valid year
    valid_mask = (
        (df["title"].str.len() > 0)
        & (df["genres"].str.len() > 0)
        & (df["release_year"] >= 1900)
        & (df["rating"] > 0)
    )
    df = df.loc[valid_mask].drop_duplicates(subset=["movie_id"]).reset_index(drop=True)
    return df


def extract_top_people(df: pd.DataFrame, column: str, limit: int = 300) -> list[str]:
    """Return top actors or directors by movie appearance count for autocomplete."""
    if column not in df.columns:
        return []
    counts: dict[str, int] = {}
    for raw in df[column].dropna().astype(str):
        for name in raw.split(","):
            cleaned = name.strip()
            if len(cleaned) >= 2:
                counts[cleaned] = counts.get(cleaned, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [name for name, _ in ranked[:limit]]


def get_dataset_summary(df: pd.DataFrame) -> dict[str, int]:
    """Compute lightweight summary stats for homepage/sidebar display."""
    return {
        "total_movies": int(len(df)),
        "total_languages": int(df["language"].nunique()),
        "total_industries": int(df["industry"].nunique()),
        "with_posters": int((df["poster_path"].str.len() > 0).sum()),
        "min_year": int(df["release_year"].min()) if len(df) else 0,
        "max_year": int(df["release_year"].max()) if len(df) else 0,
    }
