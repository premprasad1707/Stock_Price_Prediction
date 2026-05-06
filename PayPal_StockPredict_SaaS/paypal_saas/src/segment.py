"""
Market Segmentation — KMeans clustering of trading sessions
"""
import os, joblib
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_PROCESSED = os.path.join(BASE, 'data', 'processed', 'cleaned.csv')
SEG_PATH = os.path.join(BASE, 'exports', 'segments.csv')
SEG_MODEL = os.path.join(BASE, 'models', 'segmenter.pkl')


SEGMENT_NAMES = {0: 'High Volatility', 1: 'Stable', 2: 'Growth'}
SEGMENT_COLORS = {'High Volatility': '#ef4444', 'Stable': '#22c55e', 'Growth': '#3b82f6'}


def segment():
    os.makedirs(os.path.join(BASE, 'exports'), exist_ok=True)
    df = pd.read_csv(DATA_PROCESSED)

    seg_features = ['Daily_Return', 'Volatility_10', 'Volume_Ratio', 'RSI', 'Momentum_5']
    seg_features = [f for f in seg_features if f in df.columns]

    X = df[seg_features].dropna().values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Assign meaningful segment names based on cluster centroids
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    center_df = pd.DataFrame(centers, columns=seg_features)

    # Rank by volatility to assign labels
    vol_col = 'Volatility_10' if 'Volatility_10' in seg_features else seg_features[0]
    vol_rank = center_df[vol_col].rank()
    return_col = 'Daily_Return' if 'Daily_Return' in seg_features else seg_features[0]
    ret_rank = center_df[return_col].rank()

    name_map = {}
    for i in range(3):
        if vol_rank[i] == 3:
            name_map[i] = 'High Volatility'
        elif ret_rank[i] == 3:
            name_map[i] = 'Growth'
        else:
            name_map[i] = 'Stable'

    valid_idx = df[seg_features].dropna().index
    df.loc[valid_idx, 'Segment_ID'] = labels
    df.loc[valid_idx, 'Segment'] = [name_map[l] for l in labels]

    out = df[['Date', 'Close', 'Daily_Return', 'Volatility_10', 'Segment']].dropna()
    out.to_csv(SEG_PATH, index=False)

    joblib.dump((kmeans, scaler, name_map), SEG_MODEL)
    print(f"✅ Segments saved → {SEG_PATH}")
    print(out['Segment'].value_counts().to_string())
    return out


if __name__ == '__main__':
    segment()
