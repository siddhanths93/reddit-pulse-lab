
"""
reddit_fetcher.py

Live Reddit data ingestion for Reddit Pulse Lab Pro.

Uses Reddit's public JSON listing endpoint for a lightweight portfolio MVP:
  https://www.reddit.com/r/{subreddit}/{listing}.json

It paginates using Reddit's `after` cursor and falls back to demo data if
Reddit blocks/rate-limits the request or if the network is unavailable.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

HEADERS = {"User-Agent": "reddit-pulse-lab-pro/1.0 portfolio-demo"}
MAX_PER_PAGE = 100


def _normalize_post(child_or_data: dict[str, Any], subreddit: str = "unknown") -> dict[str, Any]:
    """Accept either a raw Reddit child object or the child['data'] object."""
    data = child_or_data.get("data", child_or_data) or {}
    permalink = data.get("permalink") or ""
    if permalink.startswith("/"):
        permalink = f"https://www.reddit.com{permalink}"

    return {
        "id": str(data.get("id", "")),
        "title": data.get("title") or "",
        "selftext": data.get("selftext") or "",
        "subreddit": data.get("subreddit") or subreddit,
        "author": data.get("author") or "[unknown]",
        "score": int(data.get("score") or 0),
        "num_comments": int(data.get("num_comments") or 0),
        "created_utc": int(data.get("created_utc") or 0),
        "permalink": permalink or data.get("url") or "",
        "url": data.get("url") or permalink or "",
        "upvote_ratio": data.get("upvote_ratio"),
    }


def _fetch_page(subreddit: str, listing: str, time_filter: str, after: str = "", limit: int = 100) -> dict:
    subreddit = subreddit.strip().strip("/").replace("r/", "")
    listing = listing if listing in {"top", "hot", "new"} else "top"

    params = {"limit": limit, "raw_json": 1}
    if listing == "top":
        params["t"] = time_filter
    if after:
        params["after"] = after

    url = f"https://www.reddit.com/r/{urllib.parse.quote(subreddit)}/{listing}.json?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_posts(subreddit: str, max_posts: int = 200, listing: str = "top", time_filter: str = "month") -> list[dict]:
    """Returns a flat list of normalized post dicts from a subreddit."""
    posts: list[dict] = []
    after = ""

    while len(posts) < max_posts:
        try:
            limit = min(MAX_PER_PAGE, max_posts - len(posts))
            page = _fetch_page(subreddit, listing, time_filter, after, limit)
            children = page.get("data", {}).get("children", []) or []
            if not children:
                break

            for child in children:
                post = _normalize_post(child, subreddit)
                if post["id"] and post["title"]:
                    posts.append(post)

            after = page.get("data", {}).get("after") or ""
            if not after:
                break

            time.sleep(0.7)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError):
            break

    return posts


def load_demo_data(path: str | Path | None = None) -> list[dict]:
    """Returns bundled demo data so the app can always run."""
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "sample_posts.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_posts(path: str | Path) -> list[dict]:
    """Load normalized posts, raw Reddit Listing, or a list of paginated Listings."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict) and "title" in payload[0]:
            return [_normalize_post(p) for p in payload]
        posts = []
        for page in payload:
            children = page.get("data", {}).get("children", []) if isinstance(page, dict) else []
            posts.extend(_normalize_post(child) for child in children)
        return [p for p in posts if p.get("id")]

    if isinstance(payload, dict):
        children = payload.get("data", {}).get("children", [])
        return [_normalize_post(child) for child in children]

    return []
