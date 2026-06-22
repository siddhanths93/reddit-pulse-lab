# Reddit Pulse Lab Pro

A Streamlit portfolio app that turns subreddit posts into discussion intelligence.

This project combines the best features from two directions:

1. **Technical NLP Explorer**
   - two-phase text cleaning
   - word-frequency vectors
   - keyword usage
   - vector normalization
   - cosine similarity
   - most-similar-post ranking
   - pipeline walkthrough

2. **Productized Pulse Dashboard**
   - 3 Things We Learned
   - pain-point themes
   - top discussion threads
   - TF-IDF distinctive vocabulary
   - keyword comparison
   - dataset export
   - polished portfolio UI

## Why this is useful

Reddit is full of repeated questions, learning pain points, product feedback, and community signals. This app converts messy Reddit JSON into:

- topic signals
- keyword trends
- repeated-question detection
- pain-point clusters
- related-thread recommendations
- exportable structured data

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Windows:

```cmd
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Deploy to Streamlit Community Cloud

- Main file path: `app.py`
- Python dependencies: `requirements.txt`
- Secrets: none required

## Data modes

1. **Demo data** — stable bundled dataset with 180 synthetic r/learnpython-style posts
2. **Live Reddit JSON** — public Reddit JSON endpoint
3. **Upload JSON** — upload Reddit API response or normalized post list

Live Reddit requests may be rate-limited, so demo mode is the default for portfolio reliability.
