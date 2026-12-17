# Comcast Telecom Complaints - Topic Extraction

DLBDSEDA02 - Project: Data Analysis (Task 1)

## Overview

This project applies natural language processing (NLP) in Python to extract prevalent themes from the [Comcast Telecom Complaints dataset](https://www.kaggle.com/datasets/yasserh/comcast-telecom-complaints). The dataset contains 2,224 customer service entries across 11 columns, with unstructured short-form complaint descriptions stored in the `Customer Complaint` column.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is stored in `data/Comcast.csv`.

## Usage

```bash
python topic_analysis.py
```

Running the script executes the following workflow:
1. Loads `data/Comcast.csv` and cleans the `Customer Complaint` text column.
2. Compares Bag-of-Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`) vectorization.
3. Extracts 5 topics using Latent Dirichlet Allocation (LDA) on the Bag-of-Words matrix and Latent Semantic Analysis (LSA via `TruncatedSVD`) on the TF-IDF matrix.
4. Prints evaluation metrics, including perplexity, cumulative explained variance, average pairwise top-word overlap, silhouette score, and topic sizes.
5. Saves figures to `outputs/`:
   - `lda_top_words.png` and `lsa_top_words.png` (top words per topic)
   - `wordcloud_overall.png` (overall cleaned corpus term frequency)
   - `lda_topic_sizes.png` (document distribution across LDA topics)

## Project Structure

```text
.
├── data/
│   └── Comcast.csv
├── outputs/
├── topic_analysis.py
├── requirements.txt
└── README.md
```

## Methodology

- **Preprocessing:** Lowercase normalization, removal of URLs, digits, and punctuation, WordNet lemmatization, and stopword filtering using standard English stopwords plus domain noise terms (`comcast`, `cable`, `internet`, `service`, `get`, `would`). Lemmatization is applied before stopword removal so inflected forms are filtered as well.
- **Vectorization:** `CountVectorizer` for raw term frequencies compared against `TfidfVectorizer` for inverse document frequency weighting.
- **Topic Modeling:** LDA fit on the Bag-of-Words matrix and LSA via `TruncatedSVD` fit on the TF-IDF matrix, each configured to extract 5 topic clusters.
- **Evaluation:** Model fit measured via perplexity for LDA and cumulative explained variance for LSA, alongside average pairwise word overlap, silhouette scores, and per-topic document counts.