# 📈 PayPal Stock Price Prediction SaaS

A full end-to-end ML-powered stock prediction system for PayPal (PYPL), built with:
- **ML Pipeline**: Linear Regression, Ridge, Random Forest, Gradient Boosting, Extra Trees (Time Series CV)
- **Best Model**: Linear Regression — R²=0.98, RMSE=$2.91
- **Dashboard**: Beautiful dark-mode HTML dashboard (no install needed)
- **Backend**: FastAPI REST API
- **Frontend**: Streamlit multi-page app
- **Features**: 24 engineered features (MA, RSI, MACD, Bollinger Bands, Momentum, etc.)
- **Segmentation**: KMeans clustering (High Volatility / Stable / Growth)

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run full pipeline (preprocess → train → predict → segment)
```bash
python run_pipeline.py
```

### 3. Open the HTML Dashboard (no install needed)
```
Open dashboard.html in any browser
```

### 4. Start FastAPI backend
```bash
uvicorn backend.main:app --reload
```
API docs at: http://localhost:8000/docs

### 5. Start Streamlit frontend
```bash
streamlit run frontend/app.py
```

---

## 📁 Project Structure

```
paypal_saas/
├── data/
│   ├── raw/
│   │   └── PayPal_historical_data.csv   ← Pre-installed dataset
│   └── processed/
│       ├── cleaned.csv
│       └── columns.json
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── features.pkl
│   └── segmenter.pkl
├── exports/
│   ├── predictions.csv
│   ├── segments.csv
│   └── model_comparison.csv
├── src/
│   ├── preprocess.py     ← Data cleaning + feature engineering
│   ├── train.py          ← Time-series model training
│   ├── predict.py        ← Prediction engine + trading signals
│   └── segment.py        ← KMeans market segmentation
├── backend/
│   ├── main.py           ← FastAPI app
│   └── auth.py           ← SQLite auth system
├── frontend/
│   └── app.py            ← Streamlit dashboard
├── dashboard.html        ← Standalone HTML dashboard ✅
├── run_pipeline.py       ← One-click full pipeline runner
├── requirements.txt
└── README.md
```

---

## 🔮 API Endpoints

| Method | Endpoint     | Description              |
|--------|--------------|--------------------------|
| GET    | /            | Health check             |
| POST   | /predict     | Get next-day prediction  |
| POST   | /register    | Register new user        |
| POST   | /login       | Login                    |

### Example prediction request:
```bash
curl -X POST http://localhost:8000/predict
```

---

## 📊 Model Results

| Model             | RMSE   | MAE    | R²     |
|-------------------|--------|--------|--------|
| Linear Regression | $2.91  | $2.05  | 0.9795 |
| Ridge             | $3.82  | $2.95  | 0.9291 |
| Extra Trees       | $25.56 | $19.62 | -0.69  |
| Random Forest     | $25.63 | $19.61 | -0.68  |
| Gradient Boosting | $26.41 | $20.54 | -0.73  |

> Note: Tree-based models underperform on time-series data due to distribution shift.
> Linear models capture the autoregressive trend best for this dataset.

---

## 🧩 Market Segments

| Segment         | Days | Description                        |
|-----------------|------|------------------------------------|
| 🟢 Stable        | 1160 | Low volatility, predictable moves  |
| 🔵 Growth        | 1103 | Positive momentum, bullish days    |
| 🔴 High Volatility| 327 | Large swings, uncertain direction  |

---

## 📦 Data

- **Source**: PayPal Holdings (PYPL) historical data
- **Period**: July 2015 – December 2025
- **Rows**: 2,590 trading days
- **Features engineered**: 24 (MA, EMA, MACD, RSI, Bollinger Bands, Momentum, Volatility, Volume Ratio)

---

## 📤 Exports

All exports are in `exports/`:
- `predictions.csv` — Daily actual vs predicted prices + signals
- `segments.csv` — Market segments per day
- `model_comparison.csv` — Model performance metrics

Compatible with Power BI, Tableau, Excel.
