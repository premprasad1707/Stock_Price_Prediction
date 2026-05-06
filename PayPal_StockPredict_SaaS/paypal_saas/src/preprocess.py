"""
PayPal Stock Price Prediction System
Preprocessing Module
"""
import pandas as pd
import numpy as np
import json
import os

DATA_RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'PayPal_historical_data.csv')
DATA_PROCESSED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'cleaned.csv')
COLUMNS_JSON = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'columns.json')


def load_and_clean():
    df = pd.read_csv(DATA_RAW)

    # Parse date — strip timezone offset
    df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.tz_localize(None)
    df = df.sort_values('Date').reset_index(drop=True)
    df = df.drop_duplicates(subset='Date')
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])

    for col in ['Open', 'High', 'Low', 'Close']:
        df[col] = df[col].astype(float)
    df['Volume'] = df['Volume'].astype(float)

    # Forward fill any remaining gaps
    df = df.ffill()

    return df


def engineer_features(df):
    # Returns & price features
    df['Daily_Return'] = df['Close'].pct_change()
    df['Price_Range'] = df['High'] - df['Low']
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Moving averages
    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA50'] = df['Close'].rolling(50).mean()

    # Exponential moving averages
    df['EMA12'] = df['Close'].ewm(span=12).mean()
    df['EMA26'] = df['Close'].ewm(span=26).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']

    # Volatility
    df['Volatility_10'] = df['Daily_Return'].rolling(10).std()
    df['Volatility_20'] = df['Daily_Return'].rolling(20).std()

    # Momentum
    df['Momentum_5'] = df['Close'] - df['Close'].shift(5)
    df['Momentum_10'] = df['Close'] - df['Close'].shift(10)

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))

    # Volume features
    df['Volume_MA10'] = df['Volume'].rolling(10).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA10']

    # Bollinger Bands
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['BB_Upper'] = bb_mid + 2 * bb_std
    df['BB_Lower'] = bb_mid - 2 * bb_std
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / bb_mid

    # Target
    df['target'] = df['Close'].shift(-1)

    # Drop NaNs from rolling
    df = df.dropna().reset_index(drop=True)

    return df


def preprocess():
    os.makedirs(os.path.dirname(DATA_PROCESSED), exist_ok=True)
    df = load_and_clean()
    df = engineer_features(df)

    df.to_csv(DATA_PROCESSED, index=False)

    feature_cols = [c for c in df.columns if c not in ['Date', 'ticker', 'name', 'target']]
    with open(COLUMNS_JSON, 'w') as f:
        json.dump({'features': feature_cols, 'target': 'target'}, f, indent=2)

    print(f"✅ Processed {len(df)} rows | {len(feature_cols)} features saved.")
    return df


if __name__ == '__main__':
    preprocess()
