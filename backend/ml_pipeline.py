"""Reproducible StockSense dataset preparation, EDA, and model training."""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tweets.csv"
ARTIFACTS = ROOT / "backend" / "artifacts"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
SEED = 42

def clean_text(value: str, *, remove_stopwords: bool = False, lemmatize: bool = False) -> str:
    """Normalize text while retaining negations, ticker/company tokens, and sentiment words."""
    text = html.unescape(str(value)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@[\w]+", " ", text)
    text = text.replace("#", "")
    text = re.sub(r"[^\w$%.'-]+", " ", text, flags=re.UNICODE)
    tokens = re.sub(r"\s+", " ", text).strip().split()
    if remove_stopwords:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        # Keep negations because they can reverse financial sentiment.
        stops = set(ENGLISH_STOP_WORDS) - {"no", "not", "never", "nor"}
        tokens = [token for token in tokens if token not in stops]
    if lemmatize:
        try:
            from nltk.stem import WordNetLemmatizer
            lemma = WordNetLemmatizer()
            tokens = [lemma.lemmatize(token) for token in tokens]
        except (ImportError, LookupError):
            # WordNet is an optional NLTK resource; preserve the normalized token if absent.
            pass
    return " ".join(tokens)

def run():
    for path in (ARTIFACTS, PROCESSED, FIGURES): path.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    required = {"company", "tweet", "sentiment"}
    if not required.issubset(df.columns): raise ValueError(f"Expected columns {sorted(required)}, got {list(df.columns)}")
    df = df.dropna(subset=["company", "tweet", "sentiment"]).copy()
    df["company"] = df.company.astype(str).str.strip()
    df["tweet"] = df.tweet.astype(str)
    df["sentiment"] = df.sentiment.astype(str).str.strip().str.title()
    df = df[df.sentiment.isin(["Bullish", "Bearish"])].drop_duplicates().copy()
    df["clean_tweet"] = df.tweet.map(clean_text)
    df = df[df.clean_tweet.ne("")].copy()
    df.to_csv(PROCESSED / "tweets_cleaned.csv", index=False)

    # Text/label overlap audit, reported rather than removing meaningful signal.
    leakage = {}
    for token in ("bullish", "bearish"):
        mask = df.clean_tweet.str.contains(rf"\b{token}\b", regex=True)
        leakage[token] = {"rows_containing_token": int(mask.sum()),
                          "label_counts": df.loc[mask, "sentiment"].value_counts().to_dict()}
    counts = df.sentiment.value_counts().to_dict()
    summary = {"source_file":"tweets.csv", "rows_raw":int(pd.read_csv(DATA).shape[0]),
       "rows_after_missing_and_exact_duplicate_removal":len(df), "columns":list(pd.read_csv(DATA).columns),
       "missing_values":pd.read_csv(DATA).isna().sum().to_dict(), "class_distribution":counts,
       "company_count":int(df.company.nunique()), "exact_duplicates_removed":int(pd.read_csv(DATA).duplicated().sum()),
       "leakage_audit":leakage, "split_seed":SEED,
       "note":"Repeated label words are retained because they may reflect authentic dataset content; metrics can therefore be optimistic."}
    (ARTIFACTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reserve the test split before tuning. Use train/validation for all selection.
    X_dev, X_test, y_dev, y_test = train_test_split(df.clean_tweet, df.sentiment,
        test_size=0.2, random_state=SEED, stratify=df.sentiment)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev,
        test_size=0.2, random_state=SEED, stratify=y_dev)
    models = {
      "Naive Bayes · Count BoW": (Pipeline([("tfidf", CountVectorizer(ngram_range=(1,2), min_df=2)), ("clf", MultinomialNB())]),
                                  {"clf__alpha":[0.1,0.5,1.0]}),
      "Multinomial Naive Bayes": (Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2)), ("clf", MultinomialNB())]),
                                  {"clf__alpha":[0.1,0.5,1.0]}),
      "Logistic Regression · TF-IDF unigram": (Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,1), min_df=2)), ("clf", LogisticRegression(class_weight="balanced", max_iter=1500, random_state=SEED))]),
                                  {"clf__C":[0.5,1.0,2.0]}),
      "Logistic Regression": (Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2)), ("clf", LogisticRegression(class_weight="balanced", max_iter=1500, random_state=SEED))]),
                                  {"clf__C":[0.5,1.0,2.0]}),
      "Linear SVM": (Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2)), ("clf", LinearSVC(class_weight="balanced", random_state=SEED))]),
                                  {"clf__C":[0.5,1.0,2.0]}),
    }
    results, fitted = {}, {}
    for name, (pipe, grid) in models.items():
        search = GridSearchCV(pipe, grid, cv=3, scoring="f1_macro", n_jobs=1)
        search.fit(X_train, y_train)
        val_pred = search.predict(X_val)
        results[name] = {"validation_macro_f1":f1_score(y_val,val_pred,average="macro"),
                         "validation_accuracy":accuracy_score(y_val,val_pred), "best_params":search.best_params_}
        fitted[name] = (pipe, search.best_params_)
    # Select on validation only, then refit winner on all development data and test once.
    winner = max(results, key=lambda n: results[n]["validation_macro_f1"])
    winner_pipe, winner_params = fitted[winner]
    final_model = winner_pipe.set_params(**winner_params).fit(X_dev, y_dev)
    pred = final_model.predict(X_test)
    results[winner].update({"accuracy":accuracy_score(y_test,pred), "precision_macro":precision_score(y_test,pred,average="macro",zero_division=0),
      "recall_macro":recall_score(y_test,pred,average="macro",zero_division=0), "macro_f1":f1_score(y_test,pred,average="macro"),
      "weighted_f1":f1_score(y_test,pred,average="weighted"),
      "classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0),
      "confusion_matrix":confusion_matrix(y_test,pred,labels=["Bearish","Bullish"]).tolist()})
    # The selected model is evaluated on test only once; other validation-only metrics
    # remain visible for model comparison.
    for name in results:
        if name != winner:
            results[name].update({"accuracy":None,"precision_macro":None,"recall_macro":None,"macro_f1":None,"weighted_f1":None})
    joblib.dump(final_model, ARTIFACTS / "sentiment_pipeline.joblib")
    perf = {"best_model":winner,"labels":["Bearish","Bullish"],"test_rows":len(y_test),"validation_rows":len(y_val),"results":results,
            "best_metrics":{k:v for k,v in results[winner].items() if k not in ("classification_report","confusion_matrix")}}
    (ARTIFACTS / "model_performance.json").write_text(json.dumps(perf,indent=2),encoding="utf-8")
    (ARTIFACTS / "classification_report.json").write_text(json.dumps(results[winner]["classification_report"],indent=2),encoding="utf-8")
    (ARTIFACTS / "model_metadata.json").write_text(json.dumps({"model":winner,"seed":SEED,"features":"TF-IDF word unigrams and bigrams","cleaning":"clean_text in backend.ml_pipeline","test_size":0.2},indent=2),encoding="utf-8")
    from backend.eda_fallback import evaluation_figures
    evaluation_figures(perf)
    print(json.dumps({"rows":len(df),"winner":winner,"test_rows":len(y_test),"metrics":perf["best_metrics"]},indent=2))

if __name__ == "__main__": run()
