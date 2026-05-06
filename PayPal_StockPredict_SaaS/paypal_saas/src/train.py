"""
Model Training Module — Time Series Split
Models: Linear Regression, Ridge, Random Forest, Gradient Boosting, Extra Trees
"""
import os, json, joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE = os.path.join(os.path.dirname(__file__), '..')
DATA_PROCESSED = os.path.join(BASE, 'data', 'processed', 'cleaned.csv')
COLUMNS_JSON   = os.path.join(BASE, 'data', 'processed', 'columns.json')
MODEL_PATH     = os.path.join(BASE, 'models', 'best_model.pkl')
SCALER_PATH    = os.path.join(BASE, 'models', 'scaler.pkl')
FEATURES_PATH  = os.path.join(BASE, 'models', 'features.pkl')
COMPARE_PATH   = os.path.join(BASE, 'exports', 'model_comparison.csv')


def train():
    os.makedirs(os.path.join(BASE, 'models'), exist_ok=True)
    os.makedirs(os.path.join(BASE, 'exports'), exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED)
    with open(COLUMNS_JSON) as f:
        meta = json.load(f)

    features = meta['features']
    X = df[features].values
    y = df['target'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    tscv = TimeSeriesSplit(n_splits=5)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
        'Extra Trees': ExtraTreesRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
    }

    results = []
    for name, model in models.items():
        rmse_list, mae_list, r2_list = [], [], []
        for train_idx, test_idx in tscv.split(X_scaled):
            Xtr, Xte = X_scaled[train_idx], X_scaled[test_idx]
            ytr, yte = y[train_idx], y[test_idx]
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            rmse_list.append(np.sqrt(mean_squared_error(yte, pred)))
            mae_list.append(mean_absolute_error(yte, pred))
            r2_list.append(r2_score(yte, pred))

        res = {
            'Model': name,
            'RMSE': round(np.mean(rmse_list), 4),
            'MAE':  round(np.mean(mae_list), 4),
            'R2':   round(np.mean(r2_list), 4),
        }
        results.append(res)
        print(f"  {name:25s} | RMSE={res['RMSE']:.4f} | MAE={res['MAE']:.4f} | R²={res['R2']:.4f}")

    compare_df = pd.DataFrame(results).sort_values('RMSE')
    compare_df.to_csv(COMPARE_PATH, index=False)

    # Train best model on all data
    best_name = compare_df.iloc[0]['Model']
    best_model = models[best_name]
    best_model.fit(X_scaled, y)
    print(f"\n🏆 Best Model: {best_name}")

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(features, FEATURES_PATH)

    print(f"✅ Models saved. Comparison → {COMPARE_PATH}")
    return compare_df, best_name


if __name__ == '__main__':
    train()
