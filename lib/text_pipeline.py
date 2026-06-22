
"""
text_pipeline.py

The combined NLP engine for Reddit Pulse Lab Pro.

Borrowed strengths:
- From the CSE-style version: explicit pipeline walkthrough, keyword usage,
  vectorization, normalization, cosine similarity, and top-N similar posts.
- From the productized version: pain-point labels, TF-IDF, discussion summaries,
  engagement scoring, and export-ready outputs.
"""

from __future__ import annotations

import re
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone


# ---------------- cleaning ----------------

def clean_unicode(text: str) -> str:
    text = re.sub(r"&.*?;", "", str(text or ""))
    encoded = text.encode("unicode_escape")
    return re.sub(rb"\\u....|\\U........|\\x..", b"", encoded).decode("unicode-escape")


def clean_text_phase_0(text: str) -> str:
    """Exercise-style phase 0 cleaning."""
    text = str(text or "").lower()
    text = clean_unicode(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[\s\-\+=]", " ", text)
    text = re.sub(r"'s", "", text)
    text = re.sub(r'[*_:#.,~?!$%;()\[\]\'/{}\\<>&`"]', "", text)
    return " ".join(text.split())


def clean_text_phase_1(text: str, stopwords: set[str]) -> str:
    """Exercise-style phase 1 cleaning."""
    words = [
        w for w in str(text or "").split()
        if not re.search(r"\d", w) and w not in stopwords
    ]
    return " ".join(words).strip()


def clean_post_text(post: dict, stopwords: set[str]) -> str:
    raw = (post.get("title", "") + " " + post.get("selftext", "")).strip()
    return clean_text_phase_1(clean_text_phase_0(raw), stopwords)


# ---------------- vector math ----------------

def vectorize_text(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for word in str(text or "").split():
        counts[word] = counts.get(word, 0) + 1
    return counts


def normalize_vector(vector: dict[str, float]) -> dict[str, float]:
    ss = sum(v ** 2 for v in vector.values())
    if ss == 0:
        return {k: 0.0 for k in vector}
    magnitude = math.sqrt(ss)
    return {k: v / magnitude for k, v in vector.items()}


def calc_similarity(vector_0: dict[str, float], vector_1: dict[str, float]) -> float:
    if len(vector_0) > len(vector_1):
        vector_0, vector_1 = vector_1, vector_0
    return round(sum(vector_0[k] * vector_1.get(k, 0.0) for k in vector_0), 5)


def build_similarity_matrix(normalized: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    ids = list(normalized.keys())
    matrix = {}
    for a in ids:
        matrix[a] = {}
        for b in ids:
            matrix[a][b] = calc_similarity(normalized[a], normalized[b])
    return matrix


def n_most_similar(sim_matrix: dict, post_id: str, n: int) -> list[tuple[str, float]]:
    ranked = sorted(sim_matrix[post_id].items(), key=lambda x: (-x[1], x[0]))
    return ranked[: n + 1]


# ---------------- corpus ----------------

def build_corpus(posts: list[dict], stopwords: set[str]) -> dict:
    cleaned = {}
    vectors = {}
    normalized = {}
    posts_by_id = {}

    for post in posts:
        pid = str(post.get("id", "") or f"post_{len(posts_by_id)}")
        post = {**post, "id": pid}
        posts_by_id[pid] = post
        text = clean_post_text(post, stopwords)
        cleaned[pid] = text
        vec = vectorize_text(text)
        vectors[pid] = vec
        normalized[pid] = normalize_vector(vec)

    return {
        "posts": posts_by_id,
        "cleaned": cleaned,
        "vectors": vectors,
        "normalised": normalized,
        "normalized": normalized,
    }


# ---------------- analytics ----------------

def engagement_score(post: dict) -> float:
    return float(post.get("score") or 0) + 3.0 * float(post.get("num_comments") or 0)


def question_rate(posts: list[dict]) -> float:
    if not posts:
        return 0.0
    return sum(1 for p in posts if "?" in str(p.get("title", ""))) / len(posts)


def label_post(post: dict) -> str:
    text = f"{post.get('title','')} {post.get('selftext','')}".lower()
    if any(x in text for x in ["install", "pip", "venv", "conda", "environment", "path", "terminal"]):
        return "Setup Pain"
    if any(x in text for x in ["pandas", "csv", "dataframe", "numpy", "groupby", "polars", "analysis"]):
        return "Data Analysis"
    if any(x in text for x in ["api", "json", "scrap", "request", "beautifulsoup", "pagination"]):
        return "Data/API Project"
    if any(x in text for x in ["fastapi", "flask", "django", "streamlit", "dashboard", "web app"]):
        return "App Building"
    if any(x in text for x in ["job", "career", "interview", "leetcode", "portfolio", "roadmap", "resume"]):
        return "Career Learning"
    if any(x in text for x in ["class", "object", "recursion", "function", "loop", "dictionary", "list", "decorator"]):
        return "Core Concept"
    if any(x in text for x in ["debug", "jupyter", "vscode", "project structure", "testing", "modules"]):
        return "Workflow"
    return "General Learning"


def summarize_dataset(posts: list[dict], vectors: dict[str, dict[str, int]]) -> dict:
    n = len(posts)
    total_words = sum(sum(v.values()) for v in vectors.values())
    unique_words = len({word for vec in vectors.values() for word in vec})
    total_score = sum(int(p.get("score") or 0) for p in posts)
    total_comments = sum(int(p.get("num_comments") or 0) for p in posts)
    return {
        "posts": n,
        "total_words": total_words,
        "unique_words": unique_words,
        "avg_words": round(total_words / n, 1) if n else 0,
        "avg_score": round(total_score / n, 1) if n else 0,
        "avg_comments": round(total_comments / n, 1) if n else 0,
        "question_rate": round(question_rate(posts) * 100, 1),
        "total_comments": total_comments,
    }


def get_top_words(vectors: dict, top_n: int = 30) -> list[tuple[str, int]]:
    totals: Counter = Counter()
    for vec in vectors.values():
        totals.update(vec)
    return totals.most_common(top_n)


def keyword_usage(vectors: dict, keyword: str) -> str:
    n_posts = len(vectors)
    if n_posts == 0:
        return f'The keyword "{keyword}" occurs in 0.00% of posts in the sample.'
    keyword = str(keyword or "").lower().strip()
    containing = sum(1 for v in vectors.values() if keyword in v)
    pct = containing / n_posts * 100
    return f'The keyword "{keyword}" occurs in {pct:.2f}% of posts in the sample.'


def keyword_pct(vectors: dict, keyword: str) -> float:
    n_posts = len(vectors)
    if n_posts == 0:
        return 0.0
    keyword = str(keyword or "").lower().strip()
    return sum(1 for v in vectors.values() if keyword in v) / n_posts * 100


def keyword_trend(vectors: dict, posts_meta: dict, keyword: str) -> list[dict]:
    keyword = str(keyword or "").lower().strip()
    rows = []
    for pid, vec in vectors.items():
        if keyword in vec:
            meta = posts_meta.get(pid, {})
            rows.append({
                "id": pid,
                "title": meta.get("title", pid),
                "count": vec[keyword],
                "score": meta.get("score", 0),
                "num_comments": meta.get("num_comments", 0),
                "theme": label_post(meta),
                "permalink": meta.get("permalink", ""),
            })
    return sorted(rows, key=lambda r: (-r["score"], -r["num_comments"]))


def tfidf_scores(vectors: dict, top_n: int = 30) -> list[tuple[str, float]]:
    n_docs = len(vectors)
    if n_docs == 0:
        return []

    df: Counter = Counter()
    for vec in vectors.values():
        df.update(vec.keys())

    tfidf_totals: dict[str, float] = defaultdict(float)
    for vec in vectors.values():
        doc_len = sum(vec.values()) or 1
        for word, count in vec.items():
            tf = count / doc_len
            idf = math.log((n_docs + 1) / (df[word] + 1)) + 1
            tfidf_totals[word] += tf * idf

    return sorted(tfidf_totals.items(), key=lambda x: -x[1])[:top_n]


def pain_point_table(posts: list[dict]) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for post in posts:
        buckets[label_post(post)].append(post)

    rows = []
    for theme, bucket in buckets.items():
        leader = sorted(bucket, key=engagement_score, reverse=True)[0]
        rows.append({
            "theme": theme,
            "posts": len(bucket),
            "avg_score": round(sum(p.get("score", 0) for p in bucket) / len(bucket), 1),
            "avg_comments": round(sum(p.get("num_comments", 0) for p in bucket) / len(bucket), 1),
            "question_rate": round(sum(1 for p in bucket if "?" in p.get("title", "")) / len(bucket) * 100, 1),
            "top_thread": leader.get("title", ""),
        })
    return sorted(rows, key=lambda r: (r["posts"], r["avg_comments"]), reverse=True)


def top_posts(posts: list[dict], n: int = 10) -> list[dict]:
    return sorted(posts, key=engagement_score, reverse=True)[:n]


def three_things(posts: list[dict], vectors: dict) -> list[dict]:
    themes = pain_point_table(posts)
    top_terms = get_top_words(vectors, top_n=8)
    loudest = top_posts(posts, n=1)[0] if posts else {}

    insights = []
    if themes:
        t = themes[0]
        insights.append({
            "headline": f"{t['theme']} is driving the conversation.",
            "body": f"{t['posts']} posts fall into this bucket, with {t['avg_comments']} comments on average. Leading thread: “{t['top_thread']}”"
        })
    if top_terms:
        word, count = top_terms[0]
        insights.append({
            "headline": f"“{word}” is the keyword to watch.",
            "body": f"It appears {count} times and shows up in {keyword_pct(vectors, word):.1f}% of analyzed posts."
        })
    if loudest:
        insights.append({
            "headline": "The loudest thread is not always the broadest topic.",
            "body": f"“{loudest.get('title','')}” leads engagement with {loudest.get('score',0)} upvotes and {loudest.get('num_comments',0)} comments."
        })
    return insights[:3]


def export_rows(posts: list[dict]) -> list[dict]:
    rows = []
    for p in posts:
        rows.append({
            "id": p.get("id"),
            "title": p.get("title"),
            "theme": label_post(p),
            "score": p.get("score"),
            "num_comments": p.get("num_comments"),
            "engagement_score": round(engagement_score(p), 2),
            "created_utc": p.get("created_utc"),
            "permalink": p.get("permalink") or p.get("url"),
        })
    return rows
