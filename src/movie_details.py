"""Optional TMDB API integration with graceful local fallbacks for posters and movie details."""

from __future__ import annotations

import os
from io import BytesIO
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageFont

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_TIMEOUT_SECONDS = 5


def get_tmdb_api_key(secrets_mapping: Any = None) -> str:
    """Resolve optional TMDB API key from environment variables or Streamlit secrets.

    Never hardcodes credentials. Returns an empty string when unconfigured.
    """
    env_key = os.getenv("TMDB_API_KEY", "").strip()
    if env_key:
        return env_key
    if secrets_mapping is not None:
        try:
            secret_val = secrets_mapping.get("TMDB_API_KEY", "")
            if secret_val:
                return str(secret_val).strip()
        except Exception:
            pass
    return ""


def build_poster_url(poster_path: str | None) -> str:
    """Convert a CSV poster_path (TMDB relative path or full URL) into a displayable URL."""
    if not poster_path:
        return ""
    cleaned = str(poster_path).strip()
    if not cleaned:
        return ""
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        return cleaned
    if cleaned.startswith("/"):
        return f"{TMDB_IMAGE_BASE}{cleaned}"
    return ""


def fetch_tmdb_movie_details(
    title: str,
    release_year: int | None = None,
    tmdb_id: str | int | None = None,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Fetch extended movie details & poster from TMDB API when an API key is available.

    Fails gracefully and returns None on missing key, network errors, timeouts, or 4xx/5xx.
    """
    key = (api_key or "").strip()
    if not key:
        return None

    try:
        resolved_id: str | None = None
        if tmdb_id is not None and str(tmdb_id).strip().isdigit():
            resolved_id = str(tmdb_id).strip()
        else:
            params: dict[str, Any] = {"api_key": key, "query": title}
            if release_year:
                params["year"] = int(release_year)
            resp = requests.get(
                f"{TMDB_API_BASE}/search/movie",
                params=params,
                timeout=TMDB_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                return None
            results = resp.json().get("results") or []
            if not results:
                return None
            resolved_id = str(results[0].get("id"))

        detail_resp = requests.get(
            f"{TMDB_API_BASE}/movie/{resolved_id}",
            params={"api_key": key, "append_to_response": "credits,videos"},
            timeout=TMDB_TIMEOUT_SECONDS,
        )
        if detail_resp.status_code != 200:
            return None
        data = detail_resp.json()

        credits = data.get("credits") or {}
        cast = [c.get("name", "") for c in (credits.get("cast") or [])[:8] if c.get("name")]
        directors = [
            c.get("name", "")
            for c in (credits.get("crew") or [])
            if c.get("job") == "Director" and c.get("name")
        ]
        trailer_url = ""
        for vid in (data.get("videos") or {}).get("results") or []:
            if vid.get("site") == "YouTube" and vid.get("type") == "Trailer" and vid.get("key"):
                trailer_url = f"https://www.youtube.com/watch?v={vid['key']}"
                break

        return {
            "tmdb_id": str(data.get("id", resolved_id)),
            "poster_url": build_poster_url(data.get("poster_path")),
            "backdrop_url": build_poster_url(data.get("backdrop_path")),
            "tagline": str(data.get("tagline") or "").strip(),
            "overview": str(data.get("overview") or "").strip(),
            "runtime": int(data.get("runtime") or 0),
            "vote_average": float(data.get("vote_average") or 0.0),
            "vote_count": int(data.get("vote_count") or 0),
            "cast": ", ".join(cast),
            "director": ", ".join(directors[:3]),
            "trailer_url": trailer_url,
            "homepage": str(data.get("homepage") or "").strip(),
        }
    except Exception:
        return None


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:4]


def render_fallback_poster(
    title: str,
    release_year: int | str = "",
    language: str = "",
    genre_label: str = "",
    width: int = 300,
    height: int = 450,
) -> bytes:
    """Generate a sleek, cinematic dark gradient poster placeholder when no image URL exists."""
    # Deterministic accent pairing based on title hash for visual variety
    palettes = [
        ((38, 12, 24), (124, 58, 237), (229, 9, 20)),
        ((18, 16, 42), (147, 51, 234), (225, 29, 72)),
        ((28, 14, 34), (190, 24, 93), (124, 58, 237)),
        ((16, 20, 38), (229, 9, 20), (168, 85, 247)),
    ]
    h_idx = sum(ord(ch) for ch in title) % len(palettes)
    c_top, c_mid, c_accent = palettes[h_idx]

    img = Image.new("RGB", (width, height), c_top)
    draw = ImageDraw.Draw(img)

    # Smooth vertical gradient with subtle crimson/violet glow
    for y in range(height):
        t = y / max(height - 1, 1)
        r = int(c_top[0] * (1 - t) + 12 * t + (c_mid[0] * 0.22 * (1 - abs(t - 0.35) * 1.4)))
        g = int(c_top[1] * (1 - t) + 13 * t + (c_mid[1] * 0.16 * (1 - abs(t - 0.35) * 1.4)))
        b = int(c_top[2] * (1 - t) + 19 * t + (c_mid[2] * 0.26 * (1 - abs(t - 0.35) * 1.4)))
        draw.line([(0, y), (width, y)], fill=(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))

    # Subtle accent frame
    draw.rectangle([0, 0, width, 6], fill=c_accent)
    draw.rounded_rectangle([14, 18, width - 14, height - 18], radius=12, outline=(95, 85, 130), width=1)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 24)
        font_sub = ImageFont.truetype("arial.ttf", 14)
        font_badge = ImageFont.truetype("arialbd.ttf", 12)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_badge = ImageFont.load_default()

    # Top brand tag
    draw.text((28, 36), "CINEMATCH", fill=c_accent, font=font_badge)
    if language:
        draw.text((28, 56), str(language).upper()[:18], fill=(190, 195, 220), font=font_badge)

    # Decorative film perforation dots along bottom edge
    for x in range(28, width - 24, 24):
        draw.rounded_rectangle([x, height - 38, x + 12, height - 28], radius=2, fill=(48, 42, 68))

    # Centered title block
    lines = _wrap_text(draw, str(title), font_title, width - 56)
    y_cursor = height // 2 - len(lines) * 16
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_title)
        lw = bbox[2] - bbox[0]
        draw.text(((width - lw) // 2, y_cursor), line, fill=(246, 247, 252), font=font_title)
        y_cursor += 32

    meta = " • ".join(p for p in [str(release_year) if release_year else "", genre_label.split(",")[0].strip()] if p)
    if meta:
        bbox = draw.textbbox((0, 0), meta, font=font_sub)
        mw = bbox[2] - bbox[0]
        draw.text(((width - mw) // 2, y_cursor + 12), meta, fill=(195, 190, 225), font=font_sub)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
