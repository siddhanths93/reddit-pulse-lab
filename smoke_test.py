
import json
from lib.reddit_fetcher import load_demo_data
from lib.text_pipeline import (
    build_corpus, build_similarity_matrix, n_most_similar, keyword_usage,
    pain_point_table, summarize_dataset, three_things
)

posts = load_demo_data("data/sample_posts.json")
stopwords = set(json.load(open("data/stopwords.json", encoding="utf-8")))
corpus = build_corpus(posts, stopwords)

assert len(posts) == 180
summary = summarize_dataset(posts, corpus["vectors"])
assert summary["posts"] == 180

matrix = build_similarity_matrix(corpus["normalised"])
first = list(corpus["posts"].keys())[0]
similar = n_most_similar(matrix, first, 5)
assert len(similar) == 6
assert similar[0][0] == first

assert "occurs in" in keyword_usage(corpus["vectors"], "pandas")
assert pain_point_table(posts)
assert three_things(posts, corpus["vectors"])

print("✅ Smoke tests passed")
print(summary)
