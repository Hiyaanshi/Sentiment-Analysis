"""Retrain the production sentiment classifiers from the user-cleaned CSV.

This script reads data/processed/tweets_cleaned.csv directly and never writes to it.
It stages, reloads, and smoke-checks every model artifact before replacing the current
application pipeline and metrics in backend/artifacts/.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "tweets_cleaned.csv"
ARTIFACTS = ROOT / "backend" / "artifacts"
FIGURES = ROOT / "reports" / "figures"
SEED = 42
TEXT_LABEL_WORD = re.compile(r"\b(?:bullish|bearish)\b", re.IGNORECASE)
LABELS = ["Bearish", "Bullish"]
VECTORIZER_CONFIG = {"ngram_range": [1, 2], "min_df": 2, "lowercase": True}

MODEL_SPECS = {
    "Logistic Regression": (
        "logistic_regression.joblib",
        LogisticRegression(class_weight="balanced", max_iter=1500, random_state=SEED),
        {"clf__C": [0.5, 1.0, 2.0]},
    ),
    "Multinomial Naive Bayes": (
        "multinomial_nb.joblib",
        MultinomialNB(),
        {"clf__alpha": [0.1, 0.5, 1.0]},
    ),
    "Linear SVM": (
        "svm.joblib",
        LinearSVC(class_weight="balanced", random_state=SEED),
        {"clf__C": [0.5, 1.0, 2.0]},
    ),
}


def _validate_dataset() -> tuple[pd.DataFrame, dict]:
    if not DATASET.is_file():
        raise FileNotFoundError(f"Updated cleaned dataset not found: {DATASET}")
    frame = pd.read_csv(DATASET)
    required = {"tweet", "clean_tweet", "sentiment"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    missing_values = frame[list(required)].isna().sum().to_dict()
    if any(missing_values.values()):
        raise ValueError(f"Nulls found in required columns: {missing_values}")
    if not frame["clean_tweet"].map(lambda v: isinstance(v, str)).all():
        raise ValueError("clean_tweet must contain text values")

    label_counts = frame["sentiment"].value_counts().to_dict()
    if set(label_counts) != set(LABELS):
        raise ValueError(f"Expected original labels {LABELS}; found {label_counts}")
    word_rows = {
        column: int(frame[column].map(lambda value: bool(TEXT_LABEL_WORD.search(value))).sum())
        for column in ("tweet", "clean_tweet")
    }
    if any(word_rows.values()):
        raise ValueError(f"Explicit sentiment words remain in training text: {word_rows}")

    info = {
        "dataset_file": str(DATASET.relative_to(ROOT)).replace("\\", "/"),
        "rows_used": int(len(frame)),
        "class_distribution": {label: int(label_counts[label]) for label in LABELS},
        "missing_values": missing_values,
        "exact_duplicate_rows_retained": int(frame.duplicated().sum()),
        "explicit_sentiment_word_rows": word_rows,
        "feature_column": "clean_tweet",
        "target_column": "sentiment",
    }
    return frame, info


def _pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", estimator),
    ])


def _model_metrics(y_true, y_pred) -> dict:
    report = classification_report(y_true, y_pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "bearish": {key: float(report["Bearish"][key]) for key in ("precision", "recall", "f1-score")},
    }


def _load_previous_metrics() -> dict | None:
    path = ARTIFACTS / "model_performance.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _previous_comparison(previous: dict | None, winner: str, new_metrics: dict) -> dict | None:
    if not previous:
        return None
    old_name = previous.get("best_model")
    old = previous.get("results", {}).get(old_name, {})
    old_report = old.get("classification_report", {})
    old_bearish = old_report.get("Bearish", {})
    fields = {
        "accuracy": old.get("accuracy"),
        "precision_macro": old.get("precision_macro"),
        "recall_macro": old.get("recall_macro"),
        "macro_f1": old.get("macro_f1"),
        "weighted_f1": old.get("weighted_f1"),
        "bearish_precision": old_bearish.get("precision"),
        "bearish_recall": old_bearish.get("recall"),
        "bearish_f1": old_bearish.get("f1-score"),
    }
    current = {
        "accuracy": new_metrics["accuracy"],
        "precision_macro": new_metrics["precision_macro"],
        "recall_macro": new_metrics["recall_macro"],
        "macro_f1": new_metrics["macro_f1"],
        "weighted_f1": new_metrics["weighted_f1"],
        "bearish_precision": new_metrics["bearish"]["precision"],
        "bearish_recall": new_metrics["bearish"]["recall"],
        "bearish_f1": new_metrics["bearish"]["f1-score"],
    }
    deltas = {key: current[key] - value if isinstance(value, (int, float)) else None
              for key, value in fields.items()}
    return {"previous_model": old_name, "new_model": winner,
            "previous_metrics": fields, "new_metrics": current, "change": deltas,
            "note": "Previous metrics used the earlier training run and its split; compare as a directional reference."}


def _save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _validate_staged_models(stage: Path, vectorizer, classifiers: dict, app_pipeline: Pipeline) -> None:
    sample_text = [
        "Quarterly revenue beat estimates and management raised its earnings outlook.",
        "The company cut guidance after margins weakened and debt costs increased.",
    ]
    if any(TEXT_LABEL_WORD.search(text) for text in sample_text):
        raise AssertionError("Smoke test text must not contain explicit sentiment labels")
    transformed = vectorizer.transform(sample_text)
    for model_name, (artifact_name, _, _) in MODEL_SPECS.items():
        loaded = joblib.load(stage / artifact_name)
        predictions = loaded.predict(transformed)
        if len(predictions) != len(sample_text) or not set(predictions).issubset(set(LABELS)):
            raise AssertionError(f"Invalid predictions from staged {model_name}")
        classifiers[model_name] = loaded
    loaded_vectorizer = joblib.load(stage / "tfidf_vectorizer.joblib")
    if loaded_vectorizer.transform(sample_text).shape != transformed.shape:
        raise AssertionError("Saved TF-IDF vectorizer does not match the trained models")
    loaded_pipeline = joblib.load(stage / "sentiment_pipeline.joblib")
    if list(loaded_pipeline.predict(sample_text)) != list(app_pipeline.predict(sample_text)):
        raise AssertionError("Staged application pipeline predictions changed after reload")


def _commit_artifacts(stage: Path, names: list[str]) -> None:
    """Replace files only after validation; roll back if a replacement fails."""
    backup = stage / "previous"
    backup.mkdir()
    existing = set()
    for name in names:
        current = ARTIFACTS / name
        if current.exists():
            shutil.copy2(current, backup / name)
            existing.add(name)
    committed = []
    try:
        for name in names:
            os.replace(stage / name, ARTIFACTS / name)
            committed.append(name)
    except Exception:
        for name in reversed(committed):
            current = ARTIFACTS / name
            if name in existing:
                os.replace(backup / name, current)
            elif current.exists():
                current.unlink()
        raise


def run() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    frame, dataset_info = _validate_dataset()
    previous = _load_previous_metrics()
    X_dev, X_test, y_dev, y_test = train_test_split(
        frame["clean_tweet"], frame["sentiment"], test_size=0.2,
        random_state=SEED, stratify=frame["sentiment"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2, random_state=SEED, stratify=y_dev)

    tuned = {}
    results = {}
    for name, (_, estimator, param_grid) in MODEL_SPECS.items():
        search = GridSearchCV(_pipeline(clone(estimator)), param_grid, scoring="f1_macro",
                              cv=3, n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        validation_pred = search.predict(X_val)
        results[name] = {
            "validation_accuracy": float(accuracy_score(y_val, validation_pred)),
            "validation_macro_f1": float(f1_score(y_val, validation_pred, average="macro")),
            "best_params": search.best_params_,
        }
        tuned[name] = search.best_params_

    winner = max(results, key=lambda name: results[name]["validation_macro_f1"])

    # Fit one fresh vectorizer on the complete 80% development/training partition.
    # The held-out test set is never used to fit text features or tune parameters.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_dev_tfidf = vectorizer.fit_transform(X_dev)
    X_test_tfidf = vectorizer.transform(X_test)
    trained = {}
    for name, (filename, estimator, _) in MODEL_SPECS.items():
        model = clone(estimator).set_params(**{key.removeprefix("clf__"): value
                                               for key, value in tuned[name].items()})
        model.fit(X_dev_tfidf, y_dev)
        prediction = model.predict(X_test_tfidf)
        results[name].update(_model_metrics(y_test, prediction))
        trained[name] = model

    app_pipeline = Pipeline([("tfidf", vectorizer), ("clf", trained[winner])])
    comparison = _previous_comparison(previous, winner, results[winner])
    performance = {
        "best_model": winner,
        "selection_metric": "validation_macro_f1",
        "labels": LABELS,
        "dataset": dataset_info["dataset_file"],
        "records_used": dataset_info["rows_used"],
        "class_distribution": dataset_info["class_distribution"],
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "development_rows": int(len(X_dev)),
        "test_rows": int(len(X_test)),
        "seed": SEED,
        "results": results,
        "comparison_to_previous": comparison,
    }
    metadata = {
        "model": winner,
        "source_dataset": dataset_info["dataset_file"],
        "feature_column": "clean_tweet",
        "target_column": "sentiment",
        "seed": SEED,
        "split": "stratified 80/20 development/test, then 80/20 training/validation within development",
        "selection_metric": "validation_macro_f1",
        "vectorizer": VECTORIZER_CONFIG,
        "application_artifact": "sentiment_pipeline.joblib",
        "model_artifacts": {name: spec[0] for name, spec in MODEL_SPECS.items()},
        "vectorizer_artifact": "tfidf_vectorizer.joblib",
    }
    dataset_summary = {
        **dataset_info,
        "columns": list(frame.columns),
        "rows_with_explicit_sentiment_words": {"tweet": 0, "clean_tweet": 0},
        "split_rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "seed": SEED,
    }

    stage_names = [spec[0] for spec in MODEL_SPECS.values()] + [
        "tfidf_vectorizer.joblib", "sentiment_pipeline.joblib", "model_performance.json",
        "classification_report.json", "model_metadata.json", "retraining_summary.json",
    ]
    with tempfile.TemporaryDirectory(prefix=".retrain-cleaned-", dir=ARTIFACTS) as temp_dir:
        stage = Path(temp_dir)
        joblib.dump(vectorizer, stage / "tfidf_vectorizer.joblib")
        for name, (filename, _, _) in MODEL_SPECS.items():
            joblib.dump(trained[name], stage / filename)
        joblib.dump(app_pipeline, stage / "sentiment_pipeline.joblib")
        _save_json(stage / "model_performance.json", performance)
        _save_json(stage / "classification_report.json",
                   results[winner]["classification_report"])
        _save_json(stage / "model_metadata.json", metadata)
        _save_json(stage / "retraining_summary.json", dataset_summary)

        staged_classifier_loads = {}
        _validate_staged_models(stage, vectorizer, staged_classifier_loads, app_pipeline)
        _commit_artifacts(stage, stage_names)

    # Update the saved comparison figures only after the new model artifacts commit.
    from backend.eda_fallback import evaluation_figures
    evaluation_figures(performance)
    print(json.dumps(performance, indent=2, ensure_ascii=False))
    return performance


if __name__ == "__main__":
    run()
