"""
Comcast Telecom Complaints - Topic Extraction
DLBDSEDA02 - Project: Data Analysis (Task 1, Phase 2)

Pipeline:
1. Load dataset
2. Preprocess complaint text
3. Compare Bag-of-Words and TF-IDF vectorization
4. Extract five topics using LDA and LSA
5. Evaluate models and save plots
"""

import os
import re
import string

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from wordcloud import WordCloud

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

RANDOM_STATE = 42
N_TOPICS = 5
N_TOP_WORDS = 10
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/Comcast.csv")
print(f"Loaded {len(df)} rows, {df.shape[1]} columns")
print(df.columns.tolist())

texts_raw = df["Customer Complaint"].astype(str)

# 2. Text preprocessing
stop_words = set(stopwords.words("english"))
extra_stopwords = {"comcast", "cable", "internet", "service", "get", "would"}
stop_words |= extra_stopwords

lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    # Lemmatize before stopword removal so inflected forms are filtered too
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


df["clean_text"] = texts_raw.apply(clean_text)
df = df[df["clean_text"].str.strip().astype(bool)].reset_index(drop=True)
print(f"\nRemaining non-empty rows after cleaning: {len(df)}")

print("\nSample before/after:")
for i in [0, 3, 6]:
    print(f"  RAW  : {df['Customer Complaint'].iloc[i]}")
    print(f"  CLEAN: {df['clean_text'].iloc[i]}\n")

# 3. Vectorization (Bag-of-Words vs. TF-IDF)
count_vectorizer = CountVectorizer(max_df=0.9, min_df=5, max_features=1000)
bow_matrix = count_vectorizer.fit_transform(df["clean_text"])

tfidf_vectorizer = TfidfVectorizer(max_df=0.9, min_df=5, max_features=1000)
tfidf_matrix = tfidf_vectorizer.fit_transform(df["clean_text"])

bow_terms = count_vectorizer.get_feature_names_out()
tfidf_terms = tfidf_vectorizer.get_feature_names_out()

bow_density = bow_matrix.nnz / (bow_matrix.shape[0] * bow_matrix.shape[1])
tfidf_density = tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])

bow_totals = np.asarray(bow_matrix.sum(axis=0)).ravel()
top_bow = [bow_terms[i] for i in bow_totals.argsort()[-10:][::-1]]

tfidf_means = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
top_tfidf = [tfidf_terms[i] for i in tfidf_means.argsort()[-10:][::-1]]

print("--- Vectorization comparison ---")
print(f"Bag-of-Words : vocab={len(bow_terms)}, shape={bow_matrix.shape}, density={bow_density:.4f}")
print(f"Top BoW terms: {', '.join(top_bow)}")
print(f"TF-IDF       : vocab={len(tfidf_terms)}, shape={tfidf_matrix.shape}, density={tfidf_density:.4f}")
print(f"Top TF-IDF   : {', '.join(top_tfidf)}")


# 4. Topic extraction (LDA on BoW, LSA on TF-IDF)
def get_top_words(model, feature_names, n_top_words=N_TOP_WORDS):
    topics = []
    for topic in model.components_:
        top_indices = topic.argsort()[: -n_top_words - 1 : -1]
        topics.append([feature_names[i] for i in top_indices])
    return topics


lda = LatentDirichletAllocation(
    n_components=N_TOPICS, random_state=RANDOM_STATE, learning_method="batch"
)
lda.fit(bow_matrix)
lda_topics = get_top_words(lda, bow_terms)

lsa = TruncatedSVD(
    n_components=N_TOPICS, random_state=RANDOM_STATE, algorithm="randomized", n_iter=10
)
lsa.fit(tfidf_matrix)
lsa_topics = get_top_words(lsa, tfidf_terms)

print("\n--- LDA topics (BoW) ---")
for i, words in enumerate(lda_topics):
    print(f"Topic {i + 1}: {', '.join(words)}")

print("\n--- LSA topics (TF-IDF) ---")
for i, words in enumerate(lsa_topics):
    print(f"Topic {i + 1}: {', '.join(words)}")

# 5. Model evaluation
lda_perplexity = lda.perplexity(bow_matrix)
lsa_explained_variance = lsa.explained_variance_ratio_.sum()

print("\n--- Evaluation metrics ---")
print(f"LDA perplexity (BoW): {lda_perplexity:.2f}")
print(f"LSA cumulative explained variance (TF-IDF): {lsa_explained_variance:.2%}")


def topic_overlap(topics):
    overlaps = []
    for i in range(len(topics)):
        for j in range(i + 1, len(topics)):
            shared = set(topics[i]) & set(topics[j])
            overlaps.append(len(shared) / N_TOP_WORDS)
    return np.mean(overlaps)


print(f"Average pairwise word overlap - LDA: {topic_overlap(lda_topics):.2%}")
print(f"Average pairwise word overlap - LSA: {topic_overlap(lsa_topics):.2%}")

lda_doc_topic_matrix = lda.transform(bow_matrix)
lda_doc_topics = lda_doc_topic_matrix.argmax(axis=1)

lsa_doc_topic_matrix = lsa.transform(tfidf_matrix)
lsa_doc_topics = lsa_doc_topic_matrix.argmax(axis=1)

print("\nLDA topic sizes:", np.bincount(lda_doc_topics, minlength=N_TOPICS))
print("LSA topic sizes:", np.bincount(lsa_doc_topics, minlength=N_TOPICS))

lda_silhouette = silhouette_score(lda_doc_topic_matrix, lda_doc_topics)
lsa_silhouette = silhouette_score(lsa_doc_topic_matrix, lsa_doc_topics)
print(f"\nSilhouette score - LDA: {lda_silhouette:.3f}")
print(f"Silhouette score - LSA: {lsa_silhouette:.3f}")


# 6. Visualizations
def plot_top_words(topics, model_scores, title, filename):
    n = len(topics)
    n_cols = 3
    n_rows = -(-n // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), sharex=False)
    axes = np.array(axes).flatten()
    for idx, (words, scores) in enumerate(zip(topics, model_scores)):
        top_scores = sorted(scores, reverse=True)[:N_TOP_WORDS]
        ax = axes[idx]
        ax.barh(range(len(words)), top_scores[::-1], color="steelblue")
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words[::-1], fontsize=9)
        ax.set_title(f"Topic {idx + 1}", fontsize=10)
    for idx in range(n, len(axes)):
        axes[idx].axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/{filename}", dpi=150)
    plt.close(fig)


lda_scores = [sorted(c, reverse=True)[:N_TOP_WORDS] for c in lda.components_]
# Use highest positive loadings for LSA topic plots
lsa_scores = [sorted(c, reverse=True)[:N_TOP_WORDS] for c in lsa.components_]

plot_top_words(lda_topics, lda_scores, "LDA - Top words per topic (Comcast complaints)", "lda_top_words.png")
plot_top_words(lsa_topics, lsa_scores, "LSA - Top words per topic (Comcast complaints)", "lsa_top_words.png")

all_text = " ".join(df["clean_text"])
wc = WordCloud(width=1000, height=500, background_color="white", max_words=100).generate(all_text)
plt.figure(figsize=(12, 6))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Most frequent terms across all complaints (cleaned)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/wordcloud_overall.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4))
plt.bar([f"T{i + 1}" for i in range(N_TOPICS)], np.bincount(lda_doc_topics, minlength=N_TOPICS), color="darkorange")
plt.title("Number of complaints assigned to each LDA topic")
plt.ylabel("Number of complaints")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/lda_topic_sizes.png", dpi=150)
plt.close()

print(f"\nSaved figures to '{OUTPUT_DIR}/'.")