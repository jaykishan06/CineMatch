"""Comprehensive tests for CineMatch covering all 10 required scenarios."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.data_loader import load_movies_dataset
from src.group_recommendation import analyze_group_interests, recommend_for_group
from src.movie_details import (
    build_poster_url,
    fetch_tmdb_movie_details,
    render_fallback_poster,
)
from src.preprocessing import build_tfidf_model, prepare_movie_features
from src.recommendation_engine import find_similar_movies, search_movies_by_title

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestCineMatchEngine(unittest.TestCase):
    """Backend tests for data loading, TF-IDF engine, group scoring, and TMDB fallbacks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_movies_dataset()
        cls.df = prepare_movie_features(cls.raw_df)
        cls.vectorizer, cls.tfidf_matrix = build_tfidf_model(cls.df)

    def test_01_single_person_recommendations(self) -> None:
        prefs = [
            {
                "genres": ["Sci-Fi", "Thriller"],
                "language": "English",
                "industry": "Hollywood",
                "min_rating": 7.5,
                "release_period": "Any Year",
                "actors": ["Leonardo DiCaprio"],
                "directors": ["Christopher Nolan"],
            }
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertEqual(res.group_size, 1)
        self.assertEqual(len(res.recommendations), 10)
        # No duplicates
        self.assertEqual(res.recommendations["title_norm"].nunique(), 10)
        # Compatibility strictly 0–100 and sorted descending
        scores = res.recommendations["compatibility"].tolist()
        self.assertTrue(all(0 <= s <= 100 for s in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))
        # Language & rating constraints honored
        self.assertTrue((res.recommendations["language"] == "English").all())
        self.assertTrue((res.recommendations["rating"] >= 7.5).all())
        # Inception or Interstellar should rank near the very top for Nolan Sci-Fi/Thriller
        top_titles = set(res.recommendations["title"].head(5))
        self.assertTrue(
            any(t in top_titles for t in ("Inception", "Interstellar", "The Prestige", "Memento")),
            f"Expected Nolan sci-fi/thriller near top, got: {top_titles}",
        )

    def test_02_two_people_similar_preferences(self) -> None:
        prefs = [
            {"genres": ["Comedy", "Drama", "Romance"], "language": "Hindi", "industry": "Bollywood", "min_rating": 7.0},
            {"genres": ["Comedy", "Drama"], "language": "Hindi", "industry": "Bollywood", "min_rating": 7.0},
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertEqual(len(res.recommendations), 10)
        self.assertEqual(set(res.common_genres), {"Comedy", "Drama"})
        self.assertIn("Romance", res.different_genres)
        self.assertTrue((res.recommendations["language"] == "Hindi").all())
        self.assertGreater(res.overall_compatibility, 65.0)
        for d in res.recommendations["person_scores"]:
            self.assertEqual(set(d.keys()), {"Person 1", "Person 2"})

    def test_03_two_people_different_preferences_balanced(self) -> None:
        prefs = [
            {"genres": ["Romance", "Drama"], "language": "Hindi", "industry": "Bollywood", "min_rating": 7.0},
            {"genres": ["Sci-Fi", "Action"], "language": "English", "industry": "Hollywood", "min_rating": 7.0},
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertEqual(len(res.recommendations), 10)
        self.assertTrue(res.used_balanced_pool)
        self.assertEqual(res.common_genres, [])
        self.assertEqual(len(res.different_genres), 4)
        self.assertEqual(res.recommendations["movie_id"].nunique(), 10)
        # Every explanation should be populated and honest
        self.assertTrue(res.recommendations["why_recommended"].str.len().min() > 15)

    def test_04_three_people_group_recommendations(self) -> None:
        prefs = [
            {"genres": ["Action", "Thriller"], "language": "Tamil", "industry": "South Indian Cinema", "min_rating": 6.5},
            {"genres": ["Action", "Drama"], "language": "Telugu", "industry": "South Indian Cinema", "min_rating": 6.5},
            {"genres": ["Thriller", "Drama"], "language": "Malayalam", "industry": "South Indian Cinema", "min_rating": 6.5},
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertEqual(res.group_size, 3)
        self.assertEqual(len(res.recommendations), 10)
        self.assertEqual(set(res.per_person_avg_satisfaction.keys()), {"Person 1", "Person 2", "Person 3"})
        for d in res.recommendations["person_scores"]:
            self.assertEqual(set(d.keys()), {"Person 1", "Person 2", "Person 3"})

    def test_05_four_people_group_recommendations(self) -> None:
        prefs = [
            {"genres": ["Action", "Adventure"], "language": "No Preference", "min_rating": 6.5},
            {"genres": ["Comedy", "Adventure"], "language": "No Preference", "min_rating": 6.5},
            {"genres": ["Sci-Fi", "Adventure"], "language": "No Preference", "min_rating": 6.5},
            {"genres": ["Drama", "Adventure"], "language": "No Preference", "min_rating": 6.5},
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertEqual(res.group_size, 4)
        self.assertEqual(len(res.recommendations), 10)
        self.assertEqual(res.common_genres, ["Adventure"])
        self.assertEqual(set(res.per_person_avg_satisfaction.keys()), {"Person 1", "Person 2", "Person 3", "Person 4"})
        for d in res.recommendations["person_scores"]:
            self.assertEqual(len(d), 4)

    def test_06_missing_preferences_handled(self) -> None:
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, [{}, {"genres": None}], top_n=10)
        self.assertEqual(len(res.recommendations), 10)
        self.assertGreater(res.overall_compatibility, 0.0)

    def test_07_no_matching_movies_found(self) -> None:
        prefs = [
            {
                "genres": ["Horror"],
                "language": "Kannada",
                "industry": "South Indian Cinema",
                "min_rating": 9.8,
                "release_period": "2020–2026",
            }
        ]
        res = recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, prefs, top_n=10)
        self.assertTrue(res.recommendations.empty)
        self.assertTrue(len(res.empty_reason) > 10)

    def test_08_tmdb_api_unavailable_and_fallback_poster(self) -> None:
        # Missing API key returns None immediately
        self.assertIsNone(fetch_tmdb_movie_details("Inception", 2010, api_key=""))
        # Invalid key / unreachable gracefully returns None without raising
        self.assertIsNone(fetch_tmdb_movie_details("Inception", 2010, api_key="invalid_test_key_12345"))
        # Poster URL builder handles relative, full, and empty
        self.assertEqual(build_poster_url("/abc.jpg"), "https://image.tmdb.org/t/p/w500/abc.jpg")
        self.assertEqual(build_poster_url("https://example.com/p.jpg"), "https://example.com/p.jpg")
        self.assertEqual(build_poster_url(""), "")
        # Fallback poster returns valid PNG bytes
        png_bytes = render_fallback_poster("Inception", 2010, "English", "Sci-Fi, Action")
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))

    def test_09_search_and_similar_movies(self) -> None:
        matches = search_movies_by_title(self.df, "Inception")
        self.assertFalse(matches.empty)
        self.assertEqual(matches.iloc[0]["title"], "Inception")
        mid = str(matches.iloc[0]["movie_id"])
        sim = find_similar_movies(self.df, self.tfidf_matrix, mid, top_n=5)
        self.assertEqual(len(sim), 5)
        self.assertNotIn(mid, sim["movie_id"].tolist())

    def test_10_interest_analysis_and_group_bounds(self) -> None:
        common, diff = analyze_group_interests(
            [
                {"genres": ["Action", "Drama"]},
                {"genres": ["Action", "Comedy"]},
                {"genres": ["Action", "Thriller"]},
            ]
        )
        self.assertEqual(common, ["Action"])
        self.assertEqual(set(diff.keys()), {"Drama", "Comedy", "Thriller"})
        with self.assertRaises(ValueError):
            recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, [], top_n=10)
        with self.assertRaises(ValueError):
            recommend_for_group(self.df, self.vectorizer, self.tfidf_matrix, [{} for _ in range(5)], top_n=10)


class TestCineMatchAppUI(unittest.TestCase):
    """End-to-end headless Streamlit AppTest checks across pages, group modes, and watchlist."""

    def test_app_navigation_discover_search_watchlist(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Home page exception: {at.exception}")
        self.assertTrue(any("Find Movies Everyone Will Love" in t.value for t in at.title))

        # Navigate to Discover via Start discovering button
        at.button(key="hero_start").click().run()
        self.assertFalse(at.exception, f"Discover page exception: {at.exception}")
        self.assertTrue(any("How many people are watching?" in t.value for t in at.title))

        # Apply preset for 3-person group and click Find My Movies
        at.button(key="preset_Trio action & drama").click().run()
        self.assertFalse(at.exception)
        at.button(key="btn_find_movies").click().run()
        self.assertFalse(at.exception, f"Find My Movies exception: {at.exception}")
        self.assertTrue(any("balanced picks for 3 people" in h.value for h in at.header))

        # Toggle first movie's Watchlist button
        wl_buttons = [b for b in at.button if b.key and b.key.startswith("rec_0_wl_")]
        self.assertTrue(len(wl_buttons) >= 1)
        wl_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["watchlist"]), 1)

        # Navigate to Watchlist and confirm movie appears
        at.button(key="nav_Watchlist").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Your watchlist" in t.value for t in at.title))
        self.assertEqual(len(at.session_state["watchlist"]), 1)

        # Navigate to Search and search for '3 Idiots'
        at.button(key="nav_Search").click().run()
        self.assertFalse(at.exception)
        at.text_input(key="search_query_input").input("3 Idiots").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("3 Idiots" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
