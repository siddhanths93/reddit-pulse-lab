
"""
app.py — Reddit Pulse Lab Pro

An interactive Reddit discussion-intelligence app that combines:
1. The polished product dashboard from Reddit Pulse Lab
2. The technical NLP walkthrough and similarity tools from Reddit NLP Explorer

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib.reddit_fetcher import fetch_posts, load_demo_data, load_json_posts
from lib.text_pipeline import (
    build_corpus,
    build_similarity_matrix,
    calc_similarity,
    clean_text_phase_0,
    clean_text_phase_1,
    engagement_score,
    export_rows,
    get_top_words,
    keyword_trend,
    keyword_usage,
    label_post,
    n_most_similar,
    pain_point_table,
    summarize_dataset,
    tfidf_scores,
    three_things,
    vectorize_text,
)


APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"
SAMPLE_PATH = DATA_DIR / "sample_posts.json"
STOPWORDS_PATH = DATA_DIR / "stopwords.json"

st.set_page_config(
    page_title="Reddit Pulse Lab",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #f8fafc; }

.rpl-top {
  padding: 18px 0 12px;
  border-bottom: 1px solid rgba(15,23,42,.12);
  margin-bottom: 12px;
}
.rpl-kicker {
  text-transform: uppercase;
  letter-spacing: .18em;
  color: #ef4444;
  font-weight: 900;
  font-size: .75rem;
}
.rpl-title {
  font-size: clamp(2rem, 4vw, 3.5rem);
  font-weight: 1000;
  letter-spacing: -.06em;
  color: #0f172a;
  line-height: .95;
}
.rpl-subtitle {
  max-width: 960px;
  color: #475569;
  font-size: 1rem;
  line-height: 1.55;
  margin-top: 8px;
}
.rpl-ticker {
  display: flex;
  gap: 10px;
  overflow-x: auto;
  padding: 8px 0 15px;
}
.rpl-ticker-card {
  min-width: 205px;
  background: white;
  border: 1px solid rgba(15,23,42,.12);
  border-radius: 14px;
  padding: 11px 13px;
  box-shadow: 0 8px 18px rgba(15,23,42,.05);
}
.rpl-ticker-card span {
  color:#64748b;
  font-size:.68rem;
  text-transform:uppercase;
  letter-spacing:.08em;
  font-weight:900;
}
.rpl-ticker-card strong {
  display:block;
  color:#0f172a;
  margin-top:4px;
  line-height:1.2;
  font-size:1.08rem;
}
.rpl-card {
  background: white;
  border: 1px solid rgba(15,23,42,.12);
  border-radius: 18px;
  padding: 18px;
  box-shadow: 0 10px 24px rgba(15,23,42,.06);
  height: 100%;
}
.rpl-label {
  text-transform: uppercase;
  letter-spacing: .09em;
  font-size: .70rem;
  color: #64748b;
  font-weight: 900;
  margin-bottom: 8px;
}
.rpl-headline {
  color:#0f172a;
  font-weight:950;
  font-size:1.15rem;
  line-height:1.25;
  margin-bottom:8px;
}
.rpl-body { color:#475569; line-height:1.5; font-size:.93rem; }
.rpl-section {
  font-size: 1.2rem;
  font-weight: 900;
  color: #0f172a;
  margin: 24px 0 12px;
  border-bottom: 2px solid #ef4444;
  padding-bottom: 6px;
}
.rpl-post {
  background: white;
  border: 1px solid #e2e8f0;
  border-left: 4px solid #ef4444;
  border-radius: 12px;
  padding: 15px 17px;
  margin-bottom: 10px;
}
.rpl-post-title { font-weight: 800; color:#0f172a; font-size:.95rem; margin-bottom:6px; }
.rpl-meta { font-size:.78rem; color:#64748b; display:flex; gap:14px; flex-wrap:wrap; }
.rpl-score { color:#ef4444; font-weight:900; }
.rpl-pill {
  display:inline-block;
  background:#fee2e2;
  color:#991b1b;
  border-radius:999px;
  padding:4px 10px;
  margin:4px;
  font-size:.78rem;
  font-weight:900;
  font-family:'JetBrains Mono', monospace;
}
.rpl-blue-pill {
  display:inline-block;
  background:#eef2ff;
  color:#3730a3;
  border-radius:999px;
  padding:4px 10px;
  margin:4px;
  font-size:.78rem;
  font-weight:900;
  font-family:'JetBrains Mono', monospace;
}
.pipeline-step {
  background: white;
  border-radius: 12px;
  padding: 13px 16px;
  margin-bottom: 9px;
  border: 1px solid #e2e8f0;
  border-left: 4px solid #ef4444;
}
.pipeline-label {
  font-size: .72rem;
  font-weight: 900;
  color: #ef4444;
  letter-spacing: .08em;
  text-transform: uppercase;
  margin-bottom: 5px;
}
.pipeline-text {
  font-family:'JetBrains Mono', monospace;
  font-size: .82rem;
  color: #334155;
  word-break: break-word;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_stopwords() -> set[str]:
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
        return set(json.load(f))


@st.cache_data(show_spinner=False)
def load_sample_posts() -> list[dict]:
    return load_demo_data(SAMPLE_PATH)


@st.cache_data(show_spinner="Fetching live Reddit posts...")
def get_live_posts(subreddit: str, listing: str, time_filter: str, max_posts: int) -> list[dict]:
    return fetch_posts(subreddit, max_posts=max_posts, listing=listing, time_filter=time_filter)


def get_posts_from_upload(uploaded_file) -> list[dict]:
    payload = json.loads(uploaded_file.read().decode("utf-8"))
    temp_path = DATA_DIR / "_uploaded_tmp.json"
    temp_path.write_text(json.dumps(payload), encoding="utf-8")
    return load_json_posts(temp_path)


@st.cache_data(show_spinner="Running NLP pipeline...")
def get_corpus_cached(posts_json: str, stopwords_json: str):
    posts = json.loads(posts_json)
    stopwords = set(json.loads(stopwords_json))
    return build_corpus(posts, stopwords)


@st.cache_data(show_spinner="Computing similarity matrix...")
def get_similarity_cached(normalized_json: str):
    normalized = json.loads(normalized_json)
    return build_similarity_matrix(normalized)


def render_header(posts, corpus, source_label):
    vectors = corpus["vectors"]
    summary = summarize_dataset(posts, vectors)
    top_terms = get_top_words(vectors, top_n=5)

    st.markdown(f"""
    <div class="rpl-top">
      <div class="rpl-kicker">Discussion intelligence · Reddit API · NLP</div>
      <div class="rpl-title">📡 Reddit Pulse Lab</div>
      <div class="rpl-subtitle">
        Turn messy subreddit posts into pain-point themes, keyword signals, related-thread recommendations,
        and a live NLP pipeline walkthrough. Current source: <strong>{source_label}</strong>.
      </div>
    </div>
    """, unsafe_allow_html=True)

    ticker = [
        ("Posts analyzed", f"{summary['posts']:,}"),
        ("Question rate", f"{summary['question_rate']}%"),
        ("Avg comments", f"{summary['avg_comments']}"),
        ("Unique words", f"{summary['unique_words']:,}"),
        ("Top term", top_terms[0][0] if top_terms else "n/a"),
    ]
    html = '<div class="rpl-ticker">'
    for label, val in ticker:
        html += f'<div class="rpl-ticker-card"><span>{label}</span><strong>{val}</strong></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_three_things(posts, corpus):
    st.markdown('<div class="rpl-section">3 Things We Learned</div>', unsafe_allow_html=True)
    insights = three_things(posts, corpus["vectors"])
    cols = st.columns(3)
    for i, insight in enumerate(insights):
        with cols[i]:
            st.markdown(f"""
            <div class="rpl-card">
              <div class="rpl-label">Thing #{i+1}</div>
              <div class="rpl-headline">{insight['headline']}</div>
              <div class="rpl-body">{insight['body']}</div>
            </div>
            """, unsafe_allow_html=True)


def render_top_threads(posts):
    st.markdown('<div class="rpl-section">Top Discussion Threads</div>', unsafe_allow_html=True)
    rows = []
    for p in sorted(posts, key=engagement_score, reverse=True)[:15]:
        rows.append({
            "theme": label_post(p),
            "title": p.get("title"),
            "score": p.get("score"),
            "comments": p.get("num_comments"),
            "engagement": round(engagement_score(p), 1),
            "link": p.get("permalink") or p.get("url"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_topic_intelligence(posts, corpus):
    vectors = corpus["vectors"]
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="rpl-section">Pain-Point Themes</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(pain_point_table(posts)), use_container_width=True, hide_index=True)

    with right:
        st.markdown('<div class="rpl-section">Distinctive Vocabulary</div>', unsafe_allow_html=True)
        st.caption("TF-IDF: words that help characterize different posts/topics.")
        tfidf = tfidf_scores(vectors, top_n=28)
        pills = "".join(f'<span class="rpl-blue-pill">{w}</span>' for w, _ in tfidf)
        st.markdown(pills, unsafe_allow_html=True)

        st.write("")
        st.markdown("#### Top word frequency")
        top_df = pd.DataFrame(get_top_words(vectors, top_n=20), columns=["word", "count"])
        st.bar_chart(top_df.set_index("word"))


def render_keyword_tracker(posts, corpus):
    vectors = corpus["vectors"]
    posts_meta = corpus["posts"]

    st.markdown('<div class="rpl-section">Keyword Tracker</div>', unsafe_allow_html=True)
    st.caption("Search any word and see how often it appears, which posts use it, and how it compares against related terms.")

    c1, c2 = st.columns([2, 1])
    with c1:
        keyword = st.text_input("Keyword", value="pandas").strip().lower()
    with c2:
        st.write("")
        st.info(keyword_usage(vectors, keyword))

    rows = keyword_trend(vectors, posts_meta, keyword)
    if rows:
        st.markdown(f"#### Posts containing “{keyword}”")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning(f"No cleaned posts contain “{keyword}”.")

    st.markdown("---")
    multi_input = st.text_input("Compare keywords", value="pandas, api, venv, debugging, portfolio")
    kws = [k.strip().lower() for k in multi_input.split(",") if k.strip()]
    if kws:
        counts = [(k, sum(1 for v in vectors.values() if k in v)) for k in kws]
        counts.sort(key=lambda x: -x[1])
        fig = go.Figure(go.Bar(
            x=[c[0] for c in counts],
            y=[c[1] for c in counts],
            marker_color="#ef4444",
            text=[f"{c[1]} posts" for c in counts],
            textposition="auto",
        ))
        fig.update_layout(
            height=340,
            title="Posts containing each keyword",
            xaxis_title="Keyword",
            yaxis_title="Post count",
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(t=50, b=40, l=40, r=20),
        )
        fig.update_xaxes(gridcolor="#f1f5f9")
        fig.update_yaxes(gridcolor="#f1f5f9")
        st.plotly_chart(fig, use_container_width=True)


def render_similarity(posts, corpus):
    posts_meta = corpus["posts"]
    normalized = corpus["normalised"]

    st.markdown('<div class="rpl-section">Similar Threads</div>', unsafe_allow_html=True)
    st.caption("Find repeated questions or related discussions using normalized word vectors and cosine similarity.")

    if len(posts_meta) < 2:
        st.warning("Need at least two posts for similarity.")
        return

    options = sorted(posts_meta.keys(), key=lambda pid: engagement_score(posts_meta[pid]), reverse=True)
    focus_pid = st.selectbox(
        "Select a thread",
        options,
        format_func=lambda pid: posts_meta[pid].get("title", pid)[:100],
    )
    top_n = st.slider("Similar posts to show", 3, min(15, len(options)-1), 6)

    sim_matrix = get_similarity_cached(json.dumps(normalized, sort_keys=True))
    results = n_most_similar(sim_matrix, focus_pid, top_n)

    for i, (pid, score) in enumerate(results):
        p = posts_meta.get(pid, {})
        label = "🎯 Selected thread" if i == 0 else f"#{i} most similar"
        bg = "#fff7ed" if i == 0 else "white"
        st.markdown(f"""
        <div class="rpl-post" style="background:{bg};">
          <div class="rpl-label">{label}</div>
          <div class="rpl-post-title">{p.get("title","")}</div>
          <div class="rpl-meta">
            <span class="rpl-score">▲ {p.get("score",0):,}</span>
            <span>💬 {p.get("num_comments",0)} comments</span>
            <span>Theme: {label_post(p)}</span>
            <span>Similarity: {score:.4f}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Similarity heatmap: highest-engagement posts")
    heat_posts = sorted(posts_meta.values(), key=engagement_score, reverse=True)[:12]
    heat_ids = [p["id"] for p in heat_posts]
    labels = [posts_meta[pid].get("title", pid)[:35] + "…" for pid in heat_ids]
    z = [[sim_matrix[a].get(b, 0) for b in heat_ids] for a in heat_ids]
    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        colorscale=[[0, "#FFFFFF"], [0.5, "#fecaca"], [1, "#ef4444"]],
        zmin=0,
        zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(size=9),
    ))
    fig.update_layout(height=560, margin=dict(l=230, b=220, t=20, r=20))
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)


def render_pipeline_walkthrough(corpus, stopwords):
    posts_meta = corpus["posts"]

    st.markdown('<div class="rpl-section">NLP Pipeline Walkthrough</div>', unsafe_allow_html=True)
    st.caption("This is the technical credibility layer: raw Reddit post → cleaned text → word vector → normalized vector.")

    options = sorted(posts_meta.keys(), key=lambda pid: engagement_score(posts_meta[pid]), reverse=True)
    selected_pid = st.selectbox(
        "Pick a post to trace through the pipeline",
        options,
        format_func=lambda pid: posts_meta[pid].get("title", pid)[:100],
        key="pipeline_post",
    )
    post = posts_meta[selected_pid]
    raw = (post.get("title", "") + " " + post.get("selftext", "")).strip()
    phase0 = clean_text_phase_0(raw)
    phase1 = clean_text_phase_1(phase0, stopwords)
    vec = vectorize_text(phase1)
    top_words = sorted(vec.items(), key=lambda x: -x[1])[:8]
    normalized = corpus["normalised"][selected_pid]
    top_norm = sorted(normalized.items(), key=lambda x: -x[1])[:8]

    steps = [
        ("Raw text", raw[:500] + ("…" if len(raw) > 500 else "")),
        ("Phase 0 cleaning", phase0[:500] + ("…" if len(phase0) > 500 else "")),
        ("Phase 1 cleaning", phase1[:500] + ("…" if len(phase1) > 500 else "")),
        ("Word vector", "  |  ".join(f"{w}: {c}" for w, c in top_words)),
        ("Normalized vector", "  |  ".join(f"{w}: {v:.3f}" for w, v in top_norm)),
    ]

    for label, text in steps:
        st.markdown(f"""
        <div class="pipeline-step">
          <div class="pipeline-label">{label}</div>
          <div class="pipeline-text">{text}</div>
        </div>
        """, unsafe_allow_html=True)


def render_compare_posts(corpus):
    posts_meta = corpus["posts"]
    vectors = corpus["vectors"]
    normalized = corpus["normalised"]
    cleaned = corpus["cleaned"]
    ids = list(posts_meta.keys())

    st.markdown('<div class="rpl-section">Compare Two Posts</div>', unsafe_allow_html=True)
    st.caption("Pick two posts and inspect shared vocabulary, similarity score, and top terms side by side.")

    c1, c2 = st.columns(2)
    with c1:
        pid_a = st.selectbox("Post A", ids, format_func=lambda pid: posts_meta[pid].get("title", pid)[:80], key="cmp_a")
    with c2:
        pid_b = st.selectbox("Post B", ids, index=min(1, len(ids)-1), format_func=lambda pid: posts_meta[pid].get("title", pid)[:80], key="cmp_b")

    sim = calc_similarity(normalized.get(pid_a, {}), normalized.get(pid_b, {}))
    shared = set(vectors.get(pid_a, {})) & set(vectors.get(pid_b, {}))

    gauge_col, desc_col = st.columns([1, 2])
    with gauge_col:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=sim,
            number={"valueformat": ".4f"},
            title={"text": "Cosine Similarity"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "#ef4444"},
                "steps": [
                    {"range": [0, 0.25], "color": "#f8fafc"},
                    {"range": [0.25, 0.55], "color": "#fee2e2"},
                    {"range": [0.55, 1], "color": "#fecaca"},
                ],
            },
        ))
        fig_gauge.update_layout(height=250, margin=dict(t=40, b=0, l=10, r=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with desc_col:
        st.write("")
        if sim > 0.65:
            verdict = "Very similar — likely the same underlying question or topic."
        elif sim > 0.35:
            verdict = "Moderately similar — overlapping topic with some different vocabulary."
        elif sim > 0.12:
            verdict = "Weakly related — a few shared terms, but likely different questions."
        else:
            verdict = "Mostly unrelated — very little vocabulary overlap."
        st.markdown(f"**Similarity verdict:** {verdict}")
        st.markdown(f"**Shared vocabulary:** {len(shared)} words")
        if shared:
            top_shared = sorted(shared, key=lambda w: vectors[pid_a].get(w, 0) + vectors[pid_b].get(w, 0), reverse=True)[:12]
            st.markdown(" ".join(f'<span class="rpl-blue-pill">{w}</span>' for w in top_shared), unsafe_allow_html=True)

    top_a = sorted(vectors.get(pid_a, {}).items(), key=lambda x: -x[1])[:12]
    top_b = sorted(vectors.get(pid_b, {}).items(), key=lambda x: -x[1])[:12]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Post A", x=[w for w, _ in top_a], y=[c for _, c in top_a], marker_color="#ef4444"))
    fig.add_trace(go.Bar(name="Post B", x=[w for w, _ in top_b], y=[c for _, c in top_b], marker_color="#0f172a"))
    fig.update_layout(
        barmode="group",
        height=380,
        title="Top words by selected post",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=50, b=70, l=40, r=20),
    )
    fig.update_xaxes(tickangle=35, gridcolor="#f1f5f9")
    fig.update_yaxes(gridcolor="#f1f5f9")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("See cleaned text side by side"):
        ca, cb = st.columns(2)
        with ca:
            st.caption(posts_meta[pid_a].get("title", pid_a))
            st.text_area("Post A cleaned text", cleaned.get(pid_a, ""), height=220, disabled=True)
        with cb:
            st.caption(posts_meta[pid_b].get("title", pid_b))
            st.text_area("Post B cleaned text", cleaned.get(pid_b, ""), height=220, disabled=True)


# ---------------- sidebar/data ----------------

with st.sidebar:
    st.markdown("## ⚙️ Data Source")
    source = st.radio("Choose source", ["Demo data", "Live Reddit JSON", "Upload JSON"], index=0)

    source_label = "Demo data"
    if source == "Demo data":
        posts = load_sample_posts()
        source_label = "Bundled demo data"
        st.info("Stable portfolio demo using 180 synthetic r/learnpython-style posts.")
    elif source == "Live Reddit JSON":
        subreddit = st.text_input("Subreddit", value="learnpython").strip().lower()
        listing = st.selectbox("Listing", ["top", "hot", "new"], index=0)
        time_filter = st.selectbox("Top time filter", ["day", "week", "month", "year", "all"], index=2)
        max_posts = st.slider("Posts to fetch", 50, 500, 150, 50)
        source_label = f"r/{subreddit} · {listing}"
        if st.button("Fetch live posts", use_container_width=True):
            live_posts = get_live_posts(subreddit, listing, time_filter, max_posts)
            if live_posts:
                st.session_state["live_posts"] = live_posts
                st.success(f"Fetched {len(live_posts)} posts.")
            else:
                st.warning("Live fetch failed or returned no posts. Using demo data.")
                st.session_state["live_posts"] = load_sample_posts()
        posts = st.session_state.get("live_posts", load_sample_posts())
    else:
        uploaded = st.file_uploader("Upload Reddit JSON", type=["json"])
        posts = get_posts_from_upload(uploaded) if uploaded else load_sample_posts()
        source_label = "Uploaded JSON" if uploaded else "Demo data"

    st.markdown("---")
    min_score = st.slider("Minimum score", 0, max([int(p.get("score") or 0) for p in posts] + [100]), 0)
    posts = [p for p in posts if int(p.get("score") or 0) >= min_score]

    st.markdown("---")
    st.markdown("### What this app shows")
    st.markdown("""
- Reddit API ingestion
- Paginated JSON handling
- Text cleaning
- Keyword usage
- TF-IDF vocabulary
- Cosine similarity
- Pain-point themes
- Exportable dataset
""")

stopwords = load_stopwords()
corpus = get_corpus_cached(json.dumps(posts, sort_keys=True), json.dumps(list(stopwords), sort_keys=True))

render_header(posts, corpus, source_label)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📰 Pulse Board",
    "🔍 Keywords",
    "🧠 Similar Threads",
    "🔬 NLP Walkthrough",
    "📦 Dataset",
])

with tab1:
    render_three_things(posts, corpus)
    st.write("")
    render_top_threads(posts)
    st.write("")
    render_topic_intelligence(posts, corpus)

with tab2:
    render_keyword_tracker(posts, corpus)

with tab3:
    render_similarity(posts, corpus)
    st.write("")
    render_compare_posts(corpus)

with tab4:
    render_pipeline_walkthrough(corpus, stopwords)

with tab5:
    st.markdown('<div class="rpl-section">Analyzed Dataset</div>', unsafe_allow_html=True)
    export_df = pd.DataFrame(export_rows(posts))
    st.dataframe(export_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download analyzed posts CSV",
        export_df.to_csv(index=False).encode("utf-8"),
        "reddit_pulse_lab_analyzed_posts.csv",
        "text/csv",
        use_container_width=True,
    )

st.caption(
    "Reddit Pulse Lab · Portfolio project · Uses demo data, uploaded Reddit JSON, or Reddit public JSON endpoints. "
    "Live Reddit requests may be rate-limited, so demo mode remains the stable default."
)
