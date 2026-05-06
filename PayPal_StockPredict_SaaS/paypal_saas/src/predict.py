"""
Prediction Engine — Real-time inference + trading signals
"""
import os, joblib
import pandas as pd
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH    = os.path.join(BASE, 'models', 'best_model.pkl')
SCALER_PATH   = os.path.join(BASE, 'models', 'scaler.pkl')
FEATURES_PATH = os.path.join(BASE, 'models', 'features.pkl')
DATA_PROCESSED = os.path.join(BASE, 'data', 'processed', 'cleaned.csv')
PRED_PATH     = os.path.join(BASE, 'exports', 'predictions.csv')


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, scaler, features


def predict_next(row_dict=None):
    model, scaler, features = load_artifacts()
    df = pd.read_csv(DATA_PROCESSED)

    if row_dict is None:
        row = df[features].iloc[-1].values.reshape(1, -1)
        current_price = float(df['Close'].iloc[-1])
        current_date = df['Date'].iloc[-1] if 'Date' in df.columns else 'latest'
    else:
        row = np.array([row_dict[f] for f in features]).reshape(1, -1)
        current_price = row_dict.get('Close', 0)
        current_date = row_dict.get('Date', 'latest')

    row_scaled = scaler.transform(row)
    predicted_price = float(model.predict(row_scaled)[0])

    change = predicted_price - current_price
    change_pct = (change / current_price) * 100 if current_price else 0

    if predicted_price > current_price * 1.005:
        signal = 'Buy'
        direction = '📈 Uptrend'
        confidence = min(100, abs(change_pct) * 10)
    elif predicted_price < current_price * 0.995:
        signal = 'Sell'
        direction = '📉 Downtrend'
        confidence = min(100, abs(change_pct) * 10)
    else:
        signal = 'Hold'
        direction = '➡️ Sideways'
        confidence = 50.0

    return {
        'date': str(current_date),
        'current_price': round(current_price, 4),
        'predicted_price': round(predicted_price, 4),
        'price_change': round(change, 4),
        'change_pct': round(change_pct, 2),
        'direction': direction,
        'signal': signal,
        'confidence': round(confidence, 1),
    }


def generate_predictions_csv():
    model, scaler, features = load_artifacts()
    df = pd.read_csv(DATA_PROCESSED)

    X = df[features].values
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    out = df[['Date', 'Close']].copy() if 'Date' in df.columns else df[['Close']].copy()
    out['Predicted_Close'] = preds
    out['Signal'] = np.where(preds > df['Close'].values * 1.005, 'Buy',
                    np.where(preds < df['Close'].values * 0.995, 'Sell', 'Hold'))
    out.to_csv(PRED_PATH, index=False)
    print(f"✅ Predictions CSV saved to {PRED_PATH}")
    return out


if __name__ == '__main__':
    result = predict_next()
    print(result)
    generate_predictions_csv()
