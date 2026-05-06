"""
backend/main.py — FastAPI REST API
Run: uvicorn backend.main:app --reload
Docs: http://localhost:8000/docs
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.auth import register_user, login_user

app = FastAPI(
    title='PayPal Stock Prediction API',
    description='ML-powered PYPL stock price prediction with trading signals',
    version='1.0.0'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── Pydantic models ────────────────────────────────
class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

# ── Startup: ensure pipeline is run ───────────────
@app.on_event('startup')
def startup():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
    if not os.path.exists(model_path):
        print('⚙️  Models not found — running pipeline...')
        from preprocess import preprocess
        from train import train
        from predict import generate_predictions_csv
        from segment import segment
        preprocess()
        train()
        generate_predictions_csv()
        segment()
        print('✅ Pipeline complete')

# ── Endpoints ──────────────────────────────────────
@app.get('/', summary='Health check')
def root():
    return {
        'status': 'ok',
        'service': 'PayPal Stock Prediction API',
        'version': '1.0.0',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }


@app.post('/predict', summary='Get next-day price prediction')
def predict():
    try:
        t0 = time.time()
        from predict import predict_next
        result = predict_next()
        result['latency_ms'] = round((time.time() - t0) * 1000, 2)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/history', summary='Get recent price history')
def history(rows: int = 100):
    try:
        import pandas as pd
        data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'cleaned.csv')
        df = pd.read_csv(data_path)[['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'MA20', 'RSI']].tail(rows)
        return df.fillna(0).to_dict(orient='records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/model-comparison', summary='Model performance metrics')
def model_comparison():
    try:
        import pandas as pd
        path = os.path.join(os.path.dirname(__file__), '..', 'exports', 'model_comparison.csv')
        df = pd.read_csv(path)
        return df.to_dict(orient='records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/segments', summary='Market segment summary')
def segments():
    try:
        import pandas as pd
        path = os.path.join(os.path.dirname(__file__), '..', 'exports', 'segments.csv')
        df = pd.read_csv(path)
        counts = df['Segment'].value_counts().to_dict()
        return {'segments': counts, 'total': len(df)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/register', summary='Register a new user')
def register(req: RegisterRequest):
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail='Password must be at least 6 characters')
    result = register_user(req.name, req.email, req.password)
    if not result['success']:
        raise HTTPException(status_code=400, detail=result['message'])
    return result


@app.post('/login', summary='Login')
def login(req: LoginRequest):
    result = login_user(req.email, req.password)
    if not result['success']:
        raise HTTPException(status_code=401, detail=result['message'])
    return result
