# Project 4: NLP & Sentiment Analysis

DecodeLabs Data Science Training 

## Goal

Build a machine learning pipeline that reads unstructured human text (movie
reviews) and predicts whether the sentiment is **Positive** or **Negative**,
using classical NLP techniques and mathematical text vectorization.

## Dataset

**IMDB Dataset of 50K Movie Reviews** (Kaggle)
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

- 50,000 reviews, perfectly balanced: 25,000 positive / 25,000 negative
- Columns: `review` (raw text, includes HTML noise like `<br />`), `sentiment`
  (`positive` / `negative`)

## Pipeline Overview

| Step | Stage | What happens |
|---|---|---|
| 1 | **Ingest** | Load raw CSV into a DataFrame, confirm shape and class balance |
| 2 | **Pre-Process** | Strip HTML/non-letters → lowercase → tokenize → remove stop-words (**keeping negations**) → POS-guided lemmatization |
| 3 | **Vectorize** | Convert cleaned text into TF-IDF vectors (unigrams + bigrams), stored as a sparse matrix |
| 4 | **Model** | Train a Multinomial Naive Bayes classifier with Laplace smoothing |
| 5 | **Evaluate** | Accuracy, precision/recall/F1, confusion matrix |
| 6 | **Try It Yourself** | Run the full pipeline on new, unseen sentences |

## Key Engineering Decisions

**The Stop-Word Trap.** Default NLTK stop-word lists include negations like
`"not"`, `"no"`, and `"never"`. Removing them turns "not happy" into "happy",
flipping the sentiment. This pipeline explicitly excludes negation words from
the stop-word set using a set-based difference.

**POS-Guided Lemmatization.** WordNet's lemmatizer assumes a word is a noun
unless told otherwise, so "went" won't reduce to "go" without a part-of-speech
hint. Every token is POS-tagged first, then lemmatized with that tag, for
correct morphological reduction of verbs and adjectives.

**TF-IDF over raw counts.** Term Frequency-Inverse Document Frequency
down-weights common, low-information words ("the", "movie") and up-weights
rare, sentiment-carrying words ("terrible", "brilliant"), producing a
spatial weight rather than a raw word count.

**Bigrams, bounded.** Using `ngram_range=(1,2)` lets the model capture phrases
like "not good" as a single feature — a unigram model would just see "good"
and misclassify. To prevent vocabulary explosion (the *Curse of
Dimensionality*), `max_features=10000` and `min_df=2` cap the vector space and
drop rare typos.

**Sparse storage.** A 50,000 × 10,000 TF-IDF matrix is >99% zeros. Scikit-learn
stores this as a SciPy CSR sparse matrix by default, so only non-zero values
are kept in memory — this is what makes the pipeline runnable at all on a
single machine.

**Laplace Smoothing.** Naive Bayes multiplies probabilities together, so any
previously-unseen word in the test set (probability = 0) would zero out the
entire prediction. `MultinomialNB(alpha=1.0)` applies Laplace smoothing to
avoid this.



## Actual Results

**Pre-processing time:** 833.1 seconds (~13.9 minutes) for all 50,000 reviews.

**TF-IDF matrix:**
- Train: (40,000, 10,000), Test: (10,000, 10,000)
- 99.01% sparse — confirms the "Memory Crash" problem from the blueprint;
  storing this densely would need ~3.2 GB, but the SciPy CSR sparse format
  keeps only the ~1% non-zero values in memory.

**Model performance (MultinomialNB, alpha=1.0):**

| Metric | Negative | Positive | Overall |
|---|---|---|---|
| Precision | 0.88 | 0.86 | — |
| Recall | 0.85 | 0.88 | — |
| F1-score | 0.87 | 0.87 | — |
| **Accuracy** | | | **86.89%** |

Confusion matrix:
```
                Predicted Neg   Predicted Pos
Actual Neg          4265             735
Actual Pos           576            4424
```

The model is well-balanced — it isn't biased toward either class, and
misclassifications (735 false positives, 576 false negatives) are roughly
symmetric.

**Testing it on a brand new review — real output, including a limitation worth noting:**

```
'This movie was absolutely wonderful, the acting was superb!'
 -> positive (confidence: 0.86)          [correct]

'I did not enjoy this film at all, it was boring and too long.'
 -> positive (confidence: 0.51)          [WRONG — should be negative]

'Not a bad movie, actually pretty good.'
 -> negative (confidence: 0.86)          [WRONG — should be positive]
```

Two of the three hand-written test sentences were misclassified, and both
failures involve negation — the exact challenge the pipeline's stop-word fix
targets. This shows the fix's limits: keeping "not" as a token prevents the
naive failure mode (deleting it entirely), but Naive Bayes still treats each
word/bigram independently ("bag of words"), so it can't fully reason about
double negatives ("not bad" = positive) or negation scope spanning multiple
words ("did not enjoy... at all"). The near-50/50 confidence on the second
example (0.51) reflects that uncertainty — the model is essentially guessing.
This is a natural next-step discussion point: bigrams help ("not good") but
don't fully solve compositional negation; that typically needs sequence
models (RNN/LSTM) or transformer-based embeddings instead of TF-IDF + Naive
Bayes.


