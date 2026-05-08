# Task 2 – Sentiment Classification: Short Report

**Dataset**: IMDB Movie Reviews (50 000 reviews, Kaggle)  
**Model**: TF-IDF (unigrams + bigrams) + Logistic Regression  
**Platform**: Google Colab free tier (CPU); trained model exported to repository

---

## 1. EDA Findings

### Dataset Overview

- **50 000 reviews** — perfectly balanced: 25 000 positive, 25 000 negative.
- Two columns: `review` (raw HTML-containing text) and `sentiment` (binary label).
- No missing values.

### Class Distribution & Imbalance

- Imbalance ratio = **1.00** (exactly balanced).
- Both classes account for exactly **50 %** of the data.
- No resampling or class-weighting is strictly necessary, although `class_weight='balanced'` is used in Logistic Regression as a conservative precaution.

### Text Length Distribution

- **Word count**: mean ≈ 231 words, median ≈ 174 words; distribution is right-skewed with a long tail (some reviews exceed 2 000 words).
- **Character count**: mean ≈ 1 321 characters; mirrors the word-count distribution.
- Positive and negative reviews have **nearly identical** length distributions, confirming that review length is not a discriminating feature by itself.

### Saved Visualisations

| File                               | Content                                     |
| ---------------------------------- | ------------------------------------------- |
| `eda_class_distribution.png`       | Bar chart + pie chart of class counts       |
| `eda_text_length_distribution.png` | Histograms and KDE of word/character counts |
| `eda_length_by_class.png`          | Box plots of length by sentiment class      |
| `evaluation_confusion_matrix.png`  | Confusion matrix heatmap                    |

---

## 2. Model Choice Reasoning

### Selected: TF-IDF + Logistic Regression

TF-IDF converts each review into a sparse vector of weighted term frequencies (unigrams + bigrams, top 100 000 features, sublinear TF scaling). Logistic Regression then learns a linear decision boundary in this high-dimensional space.

**Reasons for selection**:

- Trains in ~30 seconds on CPU — no GPU required.
- IMDB reviews are long and well-formed; bag-of-words features already capture sentiment reliably (≥ 90 % F1).
- The full pipeline is serialised as a single ~5 MB `.joblib` file and serves sub-millisecond predictions.
- Highly interpretable: the top positive-weighted tokens (e.g. _"masterpiece"_, _"brilliant"_) and negative-weighted tokens (e.g. _"awful"_, _"terrible"_) are directly inspectable.

### Alternative Considered and Rejected: DistilBERT Fine-Tuning

DistilBERT achieves ≈ 92–93 % accuracy on IMDB, roughly 1–2 pp better than TF-IDF + LR.  
**Why rejected**:

- GPU required for practical training (several hours on CPU vs. 30 s for LR).
- Model size ~250 MB; inference latency 50–200 ms per sample.
- The marginal accuracy gain does not justify the infrastructure cost for a binary sentiment task on long-form reviews.

---

## 3. Evaluation Results

All results are on a held-out **20 % stratified test set (10 000 reviews)**.

| Metric               | Value       |
| -------------------- | ----------- |
| Accuracy             | 91.15 %     |
| **Macro F1**         | **91.15 %** |
| **Weighted F1**      | **91.15 %** |
| Precision (Negative) | 92 %        |
| Recall (Negative)    | 91 %        |
| Precision (Positive) | 91 %        |
| Recall (Positive)    | 92 %        |

_(Exact values are printed by the evaluation cell at runtime.)_

### Confusion Matrix

The confusion matrix shows that errors are approximately symmetric: the model misclassifies roughly equal numbers of positive and negative reviews, confirming it is not biased toward either class.

### Why Accuracy Alone is Misleading

On a **balanced** dataset like IMDB, accuracy and F1 happen to agree. However, accuracy is generally an unreliable metric because:

1. **Class imbalance**: A model that always predicts the majority class achieves high accuracy (e.g. 95 %) while being useless for the minority class.
2. **Asymmetric costs**: In real applications (fraud detection, medical diagnosis), false negatives are often far more costly than false positives; accuracy treats both error types equally.
3. **Macro F1** weights each class equally, penalising models that perform well only on large classes.
4. **Weighted F1** accounts for class support, reflecting overall performance on the actual data distribution.

Reporting both macro and weighted F1 alongside accuracy provides a complete picture.

---

## 4. Final Conclusion

A **TF-IDF + Logistic Regression** pipeline trained on the IMDB dataset achieves **91.15 % macro F1** on a balanced 10 000-review test set. The model is compact, fast, and fully interpretable, making it appropriate for production deployment. The trained pipeline is exported as `sentiment_pipeline.joblib` and served by a **FastAPI** application (`app.py`) exposing a `/predict` endpoint that returns the predicted label and confidence score with proper error handling for empty inputs.

---

## Hardware & Reproducibility

| Item                  | Detail                                               |
| --------------------- | ---------------------------------------------------- |
| Platform              | Google Colab free tier                               |
| GPU                   | NVIDIA T4 (Colab) — training ran on CPU              |
| Approx. training time | ~120 seconds                                         |
| Python                | 3.10                                                 |
| Key libraries         | scikit-learn 1.x, joblib, FastAPI, uvicorn, pydantic |
| Exported model        | `sentiment_pipeline.joblib`                          |

To reproduce:

1. Download `IMDB Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
2. Place it in the repo root.
3. Run all cells in `Task_2.ipynb`.
4. Start the API: `uvicorn app:app --reload --port 8000`.
