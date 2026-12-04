# StockSense

StockSense combines Yahoo Finance market history with a reproducible classifier for sentiment labels in a supplied Kaggle tweet dataset. Stock prices and tweet sentiment are separate data products; the app does not claim that tweet labels predict future prices.

## Dataset inspection

The supplied `tweets.csv` has 8,379 rows and columns `company`, `tweet`, and `sentiment`; all three are non-null. Labels are Bullish (5,770) and Bearish (2,609). There are 1,654 duplicate rows, so the training pipeline removes exact duplicates without modifying the source CSV. The file has no timestamp column. It contains 269 company values, with the largest groups including `$NIFTY50.NSE`, `$NIFTYBANK.NSE`, `$RELIANCE.NSE`, `$TCS.NSE`, `$ICICIBANK.NSE`, `$INFY.NSE`, and `$WIPRO.NSE`.

## Features

- Search common Indian NSE and US symbols, plus direct Yahoo Finance ticker lookup.
- Latest available close and historical charts for 1D, 1W, 1M, 6M, 1Y, and 5Y.
- Company sentiment counts, percentages, and sample tweets from this dataset, labelled as historical dataset sentiment.
- Bullish/Bearish financial text prediction with model score and (where supported) class probabilities.
- Model comparison, held-out metrics, confusion matrix, and classification report.
- Responsive dark React dashboard.

## Architecture and structure

```text
backend/                 FastAPI routes, data services, ML/EDA pipelines
backend/artifacts/       Production pipeline, individual classifiers, vectorizer, and metrics
data/processed/          Cleaned dataset input used by the current retraining command
frontend/                Vite + React + Tailwind + Recharts dashboard
notebooks/               Dataset EDA notebook
reports/figures/         EDA plots (created by EDA script)
tweets.csv               Original dataset; never modified
```

FastAPI (`backend.main:app`) serves stock endpoints via yfinance and sentiment endpoints via the saved scikit-learn pipeline. Swagger docs are at `http://localhost:8000/docs`.

## Setup

Requires Python 3.10+ and Node.js 18+. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.retrain_cleaned_dataset
python -m backend.eda
```

The current retraining command reads `data/processed/tweets_cleaned.csv` directly and leaves it untouched. It verifies labels and confirms the two label words are absent from `tweet` and `clean_tweet`, then saves individual classifiers, a fresh TF-IDF vectorizer, and the combined application pipeline under `backend/artifacts/`. It uses stratified 80/20 development/test splitting, then a stratified training/validation split inside development. Three-fold hyperparameter tuning runs on training data; all three classifiers are evaluated on the same held-out test set. Model selection uses validation Macro F1. The older `python -m backend.ml_pipeline` command is for rebuilding the cleaned file from raw `tweets.csv`; it overwrites `data/processed/tweets_cleaned.csv` and should not be used to retrain from a manually edited cleaned file.

Updated cleaned dataset run results (seed 42; all values are saved in `backend/artifacts/model_performance.json`):

| Model | Validation Macro F1 | Final test Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.7732 | 0.7702 |
| Multinomial Naive Bayes | 0.7413 | 0.7386 |
| Linear SVM | 0.7771 | 0.7654 |

Linear SVM was selected by validation Macro F1. Its test accuracy is 0.7993, macro precision 0.7695, macro recall 0.7618, weighted F1 0.7978, and Bearish precision/recall/F1 are 0.6946/0.6589/0.6763. `model_performance.json` records the previous run beside the new metrics. The earlier test Macro F1 was 0.9846 and Bearish F1 was 0.9791; that run trained on text containing explicit sentiment words, so this is a directional comparison rather than a controlled benchmark.

The updated cleaned file supplies `clean_tweet` features as-is; no token removal, duplicate removal, or dataset rewrite is done by the retraining command. The resulting vectorizer is fitted only on the training/development partition, never on held-out test text.

The EDA workflow produces class distribution, word clouds, tweet lengths, company counts, and frequent uni/bi-grams under `reports/figures/`. Matplotlib/Seaborn/WordCloud output PNGs when installed; in a restricted environment without those optional wheels, the fallback writes equivalent data-derived SVG figures.

## Run the application

In a terminal at the project root:

```bash
uvicorn backend.main:app --reload
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL (usually `http://localhost:5173`). To use a hosted API, create `frontend/.env.local` with `VITE_API_URL=https://your-api.example/api`. No API keys are required. Yahoo Finance may rate-limit or fail; quote and history routes report unavailable data rather than inventing values. Install `requirements.txt` to enable yfinance.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/stocks/search?q=...` | Search popular symbols and direct ticker lookup |
| GET | `/api/stocks/{symbol}` | Latest available quote summary |
| GET | `/api/stocks/{symbol}/quote` | Quote details |
| GET | `/api/stocks/{symbol}/history?period=1y` | Historical bars; period supports 1d/1w/1m/6m/1y/5y |
| POST | `/api/sentiment/predict` | JSON body `{ "text": "..." }` |
| GET | `/api/sentiment/company/{symbol}` | Dataset records/counts/percentages/samples |
| GET | `/api/sentiment/overview` | Dataset-wide counts |
| GET | `/api/sentiment/model-performance` | Generated held-out evaluation results |

All stock endpoints can return HTTP 502 when Yahoo Finance/network data is unavailable. Sentiment endpoints do not invent dates; unknown company coverage returns zero records and null percentages. Set `CORS_ORIGINS` to comma-separated browser origins when hosting the API.

## Limitations

- The Kaggle source has no date field, so no daily or real-time tweet trend is available.
- Company coverage is uneven and concentrated in a few NSE symbols; a zero count means no matching records.
- Dataset label words may occur in the input text, creating leakage. Training reports this rather than blindly removing meaningful terms.
- Yahoo Finance availability, price delays, and rate limits are outside this app's control. The UI presents the provider's latest available historical close and timestamp; it does not assert real-time status.
- Text classification indicates learned dataset sentiment, not certainty, investment advice, or future share price movement.
- FinBERT is not part of the default run because it requires substantial model downloads and resources.

## Screenshots

Add screenshots of the dashboard, sentiment lab, and model performance here after running the application.

## Future enhancements

- Add a licensed market data provider with explicit delay metadata.
- Add maintained exchange symbol directories and richer company aliases.
- Compare with a second leakage-controlled dataset and preserve an independent final test set.
- Add optional FinBERT evaluation and confidence calibration.
- Add a time-stamped source feed for true sentiment-over-time analysis.



Reliance Industries shares decline after quarterly profits fall below market expectations.
Reliance Industries reports record quarterly profits, driven by strong retail growth and improved refining margins.