import json
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from backend.ml_pipeline import clean_text, ARTIFACTS, ROOT

MODEL_PATH=ARTIFACTS/"sentiment_pipeline.joblib"
@lru_cache(maxsize=1)
def _load_model_for_artifact_version(_mtime_ns: int):
    return joblib.load(MODEL_PATH)
def load_model():
    if not MODEL_PATH.exists(): return None
    # A long-running API worker should pick up a successfully replaced artifact.
    return _load_model_for_artifact_version(MODEL_PATH.stat().st_mtime_ns)
def predict(text: str):
    if not text or not text.strip(): raise ValueError("Text cannot be empty")
    if len(text)>5000: raise ValueError("Text must be 5,000 characters or fewer")
    model=load_model()
    if model is None: raise RuntimeError("Model is not trained yet. Run: python -m backend.ml_pipeline")
    cleaned=clean_text(text)
    pred=model.predict([cleaned])[0]
    probs=None
    if hasattr(model,"predict_proba"):
        vals=model.predict_proba([cleaned])[0]
        probs={str(c):float(v) for c,v in zip(model.classes_,vals)}
        confidence=max(probs.values())
    elif hasattr(model,"decision_function"):
        import numpy as np
        scores=model.decision_function([cleaned])[0]
        confidence=float(1/(1+np.exp(-abs(float(scores)))))
    else: confidence=None
    return {"sentiment":str(pred),"confidence":confidence,"probabilities":probs,"confidence_note":"Model score, not certainty."}
@lru_cache(maxsize=1)
def _records():
    path=ROOT/"tweets.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["company","tweet","sentiment"])

@lru_cache(maxsize=1)
def _clean_records():
    path=ROOT/"data"/"processed"/"tweets_cleaned.csv"
    columns=["company","tweet","sentiment","clean_tweet"]
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)

def _company_key(symbol: str) -> str:
    value=symbol.strip().upper()
    try:
        from backend.services.stocks import norm_symbol
        value=norm_symbol(value)
    except ValueError:
        pass
    return value.removeprefix("$").replace(".NSE", "").replace(".NS", "").strip()

def _matching_company_rows(frame: pd.DataFrame, symbol: str):
    if frame.empty or "company" not in frame:
        return frame.iloc[0:0]
    companies=(frame.company.astype(str).str.upper().str.strip()
               .str.lstrip("$")
               .str.replace(".NSE", "", regex=False)
               .str.replace(".NS", "", regex=False))
    return frame.loc[companies.eq(_company_key(symbol))]

def _clean_company_summary(symbol: str) -> dict:
    rows=_matching_company_rows(_clean_records(), symbol)
    labels=rows.sentiment.astype(str).str.strip().str.title()
    valid_labels={"Bullish", "Bearish", "Neutral"}
    valid=rows.loc[labels.isin(valid_labels)]
    valid_sentiments=labels.loc[labels.isin(valid_labels)]
    total=int(len(valid))
    counts={label:int((valid_sentiments==label).sum())
            for label in ("Bullish", "Bearish", "Neutral")}
    percentages={label:(counts[label]/total*100 if total else None)
                 for label in ("Bullish", "Bearish", "Neutral")}
    if total:
        highest=max(counts.values())
        leaders=[label for label,count in counts.items() if count==highest]
        dominant=leaders[0] if len(leaders)==1 else "Balanced"
        score=(counts["Bullish"]-counts["Bearish"])/total*100
    else:
        dominant=None
        score=None
    neutral=({"count":counts["Neutral"],"percentage":percentages["Neutral"]}
             if counts["Neutral"] else None)
    sample_text=valid.get("clean_tweet", valid.get("tweet", pd.Series(dtype=str)))
    return {
        "label":"Dataset-Based Company Sentiment",
        "symbol":symbol,
        "dominant_sentiment":dominant,
        "sentiment_score":score,
        "total_valid_tweets":total,
        "matched_records":int(len(rows)),
        "ignored_label_records":int(len(rows)-total),
        "counts":{"Bullish":counts["Bullish"],"Bearish":counts["Bearish"]},
        "percentages":{"Bullish":percentages["Bullish"],"Bearish":percentages["Bearish"]},
        "neutral":neutral,
        "samples":[{"tweet":str(text),"sentiment":str(label)}
                   for text,label in zip(sample_text.head(4),valid.sentiment.head(4))],
        "source":"data/processed/tweets_cleaned.csv",
        "has_timestamps":False,
    }

def company_sentiment(symbol: str):
    s=symbol.strip().upper()
    try:
        from backend.services.stocks import norm_symbol
        s=norm_symbol(s)
    except ValueError:
        pass
    rows=_matching_company_rows(_records(), s)
    counts=rows.sentiment.value_counts().to_dict()
    total=len(rows)
    return {"symbol":s,"source":"Kaggle dataset (historical dataset sentiment)","has_timestamps":False,"records_available":total,
      "counts":{"Bullish":int(counts.get("Bullish",0)),"Bearish":int(counts.get("Bearish",0))},
      "percentages":{"Bullish":(counts.get("Bullish",0)/total*100 if total else None),"Bearish":(counts.get("Bearish",0)/total*100 if total else None)},
      "samples":[{"tweet":r.tweet,"sentiment":r.sentiment} for r in rows.head(8).itertuples()],
      "dataset_based_sentiment":_clean_company_summary(s)}
def overview():
    df=_records(); counts=df.sentiment.value_counts().to_dict(); total=len(df)
    return {"records":total,"company_count":int(df.company.nunique()) if total else 0,"counts":{"Bullish":int(counts.get("Bullish",0)),"Bearish":int(counts.get("Bearish",0))},
      "source":"Kaggle dataset (historical dataset sentiment)","has_timestamps":False}
def performance():
    path=ARTIFACTS/"model_performance.json"
    return json.loads(path.read_text()) if path.exists() else {"available":False,"message":"Train the model to generate performance results."}
