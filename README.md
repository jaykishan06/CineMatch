# CineMatch — Smart Group Movie Recommendation System

**CineMatch** is a full-stack Python & Streamlit movie recommendation platform designed to help **1 to 4 people** agree on what to watch. Powered by **TF-IDF vectorization**, **cosine similarity**, structured multi-factor scoring, and a **fairness-balanced group compatibility algorithm**, it recommends real movies from a unified IMDb & TMDB dataset of **9,733 movies** across Hollywood, Bollywood, South Indian Cinema, and International Cinema.

---

## Key Features

- **1 to 4 Person Dynamic Matching** — Select 1, 2, 3, or 4 viewers and configure completely separate preference profiles for each person (no unnecessary forms shown).
- **Rich Individual Preferences** — Favourite genres (12 categories, multi-select), preferred language (Hindi, English, Tamil, Telugu, Malayalam, Kannada, Marathi, Bengali, Other, No Preference), movie industry, minimum IMDb/TMDB rating (1–10 slider), release period (`Any Year`, `2020–2026`, `2015–2019`, `2010–2014`, `Before 2010`), plus optional favourite actors & directors with autocomplete.
- **Real Content-Based Recommendation Engine** — Combines Scikit-learn `TfidfVectorizer` + cosine similarity with genre overlap, language matching, industry matching, rating & vote-count confidence, release-period matching, and optional cast/director bonuses.
- **Fairness-Balanced Group Algorithm** — Uses an Average + Least-Misery hybrid scoring formula (`0.55 × mean + 0.45 × min − 0.08 × spread`) so no single person's taste dominates when preferences diverge.
- **Special Group Insights**
  - **Common Interest Analysis** (genres shared by everyone)
  - **Different Interests** (genres unique to specific viewers)
  - **Overall Group Compatibility** & per-person average satisfaction
  - **Individual Match Breakdown** on every recommended movie card
  - **Interactive Apache ECharts Compatibility Chart** comparing top 10 films
- **Movie Discovery & Details** — High-quality posters (real TMDB/IMDb URLs with sleek dark gradient fallback posters), **View details** modal with full metadata, TF-IDF **Similar Movies**, optional live TMDB API trailer & tagline fetch, and sorting by **Highest compatibility**, **Highest rating**, or **Latest release**.
- **Search Movies by Title** — Instant case-insensitive title search with language, industry, and rating filters.
- **Zero-Login Watchlist** — Save, manage, and export your session watchlist as CSV using Streamlit session state.
- **Quick Demo Presets** — One-click sample profiles for solo, duo, trio, and group-of-4 sessions.
- **Dark & Light Mode** — Dual custom themes configured in `.streamlit/config.toml` (crimson & violet palettes for both dark and light modes). Switch anytime via the top-right **⋮** menu → **Settings** → **Theme** (Dark, Light, or Use system setting).
- **Offline-Ready Fallback** — Works completely out of the box without a TMDB API key.

---

## Technologies Used

- **Python 3**
- **Streamlit** (UI, layout, native dark theming, ECharts, dialogs, session state, caching)
- **Pandas & NumPy** (data preprocessing, filtering, vector math)
- **Scikit-learn** (`TfidfVectorizer`, `cosine_similarity`)
- **Pillow** (logo assets & programmatic dark poster fallbacks)
- **Requests** (optional TMDB API client with graceful error handling)

---

## Folder Structure

```text
cinematch/
│
├── app.py                        # Main Streamlit application entrypoint
├── requirements.txt              # Project dependencies
├── README.md                     # Documentation
├── .gitignore                    # Git ignore rules (excludes secrets & venv)
│
├── .streamlit/
│   ├── config.toml               # Cinematic dark theme (crimson & violet)
│   └── secrets.toml.example      # Optional TMDB API key template
│
├── assets/
│   └── logo.png                  # CineMatch brand emblem
│
├── data/
│   └── movies.csv                # Unified real dataset (9,733 IMDb & TMDB movies)
│
├── scripts/
│   └── build_dataset.py          # Reproducible script used to build data/movies.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Cached CSV loading, validation & constants
│   ├── preprocessing.py          # Text cleaning, feature soup & TF-IDF model
│   ├── recommendation_engine.py  # Content-based scorer, title search & similar movies
│   ├── group_recommendation.py   # 1–4 person balanced group scorer & interest analysis
│   ├── movie_details.py          # Optional TMDB API integration & fallback posters
│   └── ui_components.py          # Movie cards, detail dialog & ECharts visualizations
│
└── tests/
    └── test_cinematch.py         # Automated test suite for all required scenarios
```

---

## Installation & How to Run (VS Code Terminal)

### Windows (PowerShell)

```powershell
cd c:\Users\SIZUKA\Desktop\cinematch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
cd cinematch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

After running `streamlit run app.py`, Streamlit opens automatically at `http://localhost:8501`.

---

## Dataset Information

`data/movies.csv` contains **9,733 real, deduplicated movies** merged from publicly accessible IMDb and TMDB datasets (no fabricated ratings, synopses, cast, or release dates):

| Industry | Movies |
| --- | ---: |
| Hollywood | 3,559 |
| South Indian Cinema | 2,771 |
| Bollywood | 2,511 |
| International Cinema | 892 |

Major languages covered: **English (3,661)**, **Hindi (2,511)**, **Tamil (972)**, **Malayalam (849)**, **Telugu (736)**, **Bengali (370)**, **Kannada (214)**, **Marathi (136)**, **Punjabi (130)**, plus Japanese, Korean, French, Spanish, German, and more.

Columns: `movie_id`, `tmdb_id`, `title`, `genres`, `overview`, `language`, `industry`, `release_date`, `release_year`, `rating`, `vote_count`, `cast`, `director`, `poster_path`, `runtime`, `source`.

To verify dataset integrity or rebuild from raw CSV sources, inspect [`scripts/build_dataset.py`](scripts/build_dataset.py).

---

## Optional TMDB API Configuration

CineMatch works **100% locally without any API key**. Adding a free TMDB API key enables live posters for additional movies, taglines, extended credits, and YouTube trailer links inside the **Movie details** dialog.

1. Get a free API key from [TMDB API Settings](https://www.themoviedb.org/settings/api).
2. Configure it using **either** method below (never commit secrets!):

**Option A — Streamlit Secrets (recommended)**
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`:
```toml
TMDB_API_KEY = "your_actual_tmdb_api_key"
```

**Option B — Environment Variable**
```powershell
# PowerShell
$env:TMDB_API_KEY="your_actual_tmdb_api_key"
streamlit run app.py
```

If the API key is missing, invalid, or TMDB is unreachable, CineMatch gracefully falls back to local CSV metadata and generated cinematic poster artwork.

---

## Recommendation Algorithm Explained

### 1. Individual Content-Based Score (0–100)
Each movie is represented as a weighted text soup (genres repeated 3×, director 2×, cast, language 2×, industry 2×, and plot overview) and transformed with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)`.

For each viewer, every movie receives a transparent weighted score:

- **30% — TF-IDF Cosine Similarity** between the viewer's preference vector and each movie's TF-IDF vector
- **30% — Genre Overlap** (`0.65 × user_genre_recall + 0.35 × jaccard`)
- **15% — Language Match**
- **10% — Industry Match**
- **10% — Rating & Vote Confidence** (combines rating with log-scaled vote count)
- **5% — Release Period Match**
- **Bonus (up to +12 pts, capped at 100)** for direct favourite actor or director matches

*Note: These are transparent content-based similarity scores — not black-box predictive AI ratings.*

### 2. Group Compatibility Score (2–4 People)
When multiple viewers are selected:
1. Each person's score $s_i(m)$ is computed independently.
2. If enough movies satisfy everyone's strict filters, we rank within that intersection. Otherwise, the candidate pool expands to the union of each person's strict matches (**balanced compromise mode**).
3. Final group score combines average satisfaction with least-misery fairness:
   $$\text{Score}_{\text{group}}(m) = \text{clip}\!\left(0.55 \cdot \overline{s}(m) + 0.45 \cdot \min_i s_i(m) - 0.08 \cdot \bigl(\max_i s_i(m) - \min_i s_i(m)\bigr),\; 0,\; 100\right)$$
4. Results are strictly deduplicated so no movie appears twice.

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Screenshots

*Add screenshots of your running app here after launch (Home page, 1–4 person preference builder, balanced group results, compatibility chart, movie details dialog, and watchlist).*
