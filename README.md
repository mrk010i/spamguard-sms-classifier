# SpamGuard – SMS/Email Spam Classifier

A machine learning web app that tells you whether a message is spam, and shows
which words influenced the decision.

## How it works
1. **Data:** SMS Spam Collection (5,574 labelled messages; duplicates removed).
2. **Features:** TF-IDF (unigrams + bigrams, English stop words removed).
3. **Models compared:** Naive Bayes, Logistic Regression, Linear SVM.
4. **Best model** (by F1 score) is saved and served through a Streamlit UI.

## Results (20% held-out test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.969 | 1.000 | 0.756 | 0.861 |
| Logistic Regression | 0.974 | 0.906 | 0.886 | 0.896 |
| **Linear SVM** | **0.979** | 0.936 | 0.893 | **0.914** |

## Run it
```bash
pip install -r requirements.txt
python train.py          # trains models, writes model.joblib + metrics.json
streamlit run app.py     # opens http://localhost:8501
```

## Files
- `train.py` – data prep, training, evaluation
- `app.py` – Streamlit interface (check a message, model performance tab)
- `data/sms.tsv` – dataset
