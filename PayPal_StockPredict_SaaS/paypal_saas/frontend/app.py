"""
frontend/app.py — Streamlit Multi-Page Dashboard
Run: streamlit run frontend/app.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config ────────────────────────────────────
st.set_page_config(
    page_title='PayPal Stock Prediction',
    page_icon='📈',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ── Custom CSS ─────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f0e17; color: #e2e8f0; }
[data-testid="stSidebar"] { background: #1a1a2e; border-right: 1px solid #2d3748; }
.metric-card {
    background: #1a1a2e; border: 1px solid #2d3748; border-radius: 12px;
    padding: 20px; text-align: center; margin-bottom: 12px;
}
.signal-buy  { color: #10b981; font-size: 2rem; font-weight: 800; }
.signal-sell { color: #ef4444; font-size: 2rem; font-weight: 800; }
.signal-hold { color: #f59e0b; font-size: 2rem; font-weight: 800; }
.stMetric label { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), '..')

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, 'data', 'processed', 'cleaned.csv'))

@st.cache_data
def load_predictions():
    return pd.read_csv(os.path.join(BASE, 'exports', 'predictions.csv'))

@st.cache_data
def load_segments():
    return pd.read_csv(os.path.join(BASE, 'exports', 'segments.csv'))

@st.cache_data
def load_compare():
    return pd.read_csv(os.path.join(BASE, 'exports', 'model_comparison.csv'))

def ensure_pipeline():
    model_path = os.path.join(BASE, 'models', 'best_model.pkl')
    if not os.path.exists(model_path):
        with st.spinner('⚙️ Running ML pipeline for first time...'):
            from preprocess import preprocess
            from train import train
            from predict import generate_predictions_csv
            from segment import segment
            preprocess(); train(); generate_predictions_csv(); segment()
        st.success('✅ Pipeline complete!'); st.rerun()

# ── Sidebar ────────────────────────────────────────
with st.sidebar:
    st.markdown('## 📈 PayPal Predict')
    st.markdown('**PYPL · NASDAQ**')
    st.markdown('---')
    page = st.radio('Navigation', ['📊 Dashboard', '🔮 Predict', '🤖 Models', '🧩 Segments', '🔑 Login'])
    st.markdown('---')
    st.markdown('**Dataset**: 2015–2025')
    st.markdown('**Records**: 2,590 days')
    st.markdown('**Best Model**: Linear Reg')
    st.markdown('**R² Score**: 0.98')

ensure_pipeline()

# ══════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════
if page == '📊 Dashboard':
    st.title('📊 PayPal Stock Prediction Dashboard')

    df = load_data()
    preds = load_predictions()
    latest = df.iloc[-1]

    # Metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric('💰 Current Price',  f'${latest["Close"]:.2f}')
    col2.metric('📈 MA-20',          f'${latest["MA20"]:.2f}')
    col3.metric('📉 MA-50',          f'${latest["MA50"]:.2f}')
    col4.metric('💹 RSI (14)',        f'{latest["RSI"]:.1f}')
    col5.metric('⚡ Volatility',      f'{latest["Volatility_20"]*100:.3f}%')

    st.markdown('---')

    # Price chart
    st.subheader('📈 Price History + Moving Averages')
    chart_df = df[['Date', 'Close', 'MA10', 'MA20', 'MA50']].tail(400).set_index('Date')
    st.line_chart(chart_df, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader('🔮 Actual vs Predicted')
        pred_chart = preds[['Date', 'Close', 'Predicted_Close']].tail(300).set_index('Date')
        st.line_chart(pred_chart, use_container_width=True)

    with col_b:
        st.subheader('📊 Trading Volume')
        vol_df = df[['Date', 'Volume']].tail(400).set_index('Date')
        st.bar_chart(vol_df, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader('💹 RSI Indicator')
        rsi_df = df[['Date', 'RSI']].tail(300).set_index('Date')
        st.line_chart(rsi_df, use_container_width=True)
        st.caption('Overbought > 70 | Oversold < 30')

    with col_d:
        st.subheader('🌊 Bollinger Bands')
        bb_df = df[['Date', 'Close', 'BB_Upper', 'BB_Lower']].tail(300).set_index('Date')
        st.line_chart(bb_df, use_container_width=True)

    # Download
    st.markdown('---')
    st.download_button(
        '⬇ Download Predictions CSV',
        preds.to_csv(index=False),
        file_name='PayPal_Predictions.csv',
        mime='text/csv'
    )

# ══════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ══════════════════════════════════════════════════
elif page == '🔮 Predict':
    st.title('🔮 Next-Day Price Prediction')

    from predict import predict_next
    with st.spinner('Running prediction model...'):
        result = predict_next()

    sig = result['signal']
    sig_color = {'Buy': 'signal-buy', 'Sell': 'signal-sell', 'Hold': 'signal-hold'}[sig]
    sig_emoji = {'Buy': '🟢', 'Sell': '🔴', 'Hold': '🟡'}[sig]

    st.markdown(f'<div class="{sig_color}">{sig_emoji} {sig.upper()} SIGNAL — {result["direction"]}</div>', unsafe_allow_html=True)
    st.markdown('---')

    col1, col2, col3, col4 = st.columns(4)
    col1.metric('📅 Date',         result['date'])
    col2.metric('💰 Current Price', f'${result["current_price"]:.2f}')
    col3.metric('🔮 Predicted',     f'${result["predicted_price"]:.2f}', f'{result["change_pct"]:+.2f}%')
    col4.metric('🎯 Confidence',    f'{result["confidence"]:.0f}%')

    st.markdown('---')
    st.subheader('Signal Logic')
    st.code('''
if predicted_price > current_price * 1.005:
    signal = "Buy"   # ≥0.5% upside
elif predicted_price < current_price * 0.995:
    signal = "Sell"  # ≥0.5% downside
else:
    signal = "Hold"  # Within ±0.5%
    ''', language='python')

    # Recent signals
    st.subheader('📋 Recent Trading Signals')
    preds = load_predictions()
    recent = preds.tail(20)[['Date', 'Close', 'Predicted_Close', 'Signal']].copy()
    recent.columns = ['Date', 'Actual ($)', 'Predicted ($)', 'Signal']

    def color_signal(val):
        colors = {'Buy': 'color: #10b981', 'Sell': 'color: #ef4444', 'Hold': 'color: #f59e0b'}
        return colors.get(val, '')

    st.dataframe(recent.style.map(color_signal, subset=['Signal']), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════
# PAGE 3 — MODELS
# ══════════════════════════════════════════════════
elif page == '🤖 Models':
    st.title('🤖 Model Performance Comparison')
    st.caption('Evaluated using 5-Fold Time Series Cross Validation')

    compare = load_compare()
    st.dataframe(compare.style.highlight_min(subset=['RMSE', 'MAE'], color='#1e3a2f')
                              .highlight_max(subset=['R2'], color='#1e3a2f'),
                 use_container_width=True, hide_index=True)

    st.markdown('---')
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('RMSE Comparison')
        st.bar_chart(compare.set_index('Model')['RMSE'])
    with col2:
        st.subheader('R² Score Comparison')
        st.bar_chart(compare.set_index('Model')['R2'])

    st.info('💡 Linear Regression outperforms tree-based models because PYPL price has strong autoregressive properties (next price ≈ current price + small delta), which linear models capture better than non-linear splitters.')

# ══════════════════════════════════════════════════
# PAGE 4 — SEGMENTS
# ══════════════════════════════════════════════════
elif page == '🧩 Segments':
    st.title('🧩 Market Segmentation')
    st.caption('KMeans clustering (K=3) on volatility, momentum, RSI, and volume features')

    segs = load_segments()
    counts = segs['Segment'].value_counts()

    col1, col2, col3 = st.columns(3)
    col1.metric('🟢 Stable Days',        counts.get('Stable', 0))
    col2.metric('🔵 Growth Days',        counts.get('Growth', 0))
    col3.metric('🔴 High Volatility Days', counts.get('High Volatility', 0))

    st.markdown('---')
    st.subheader('Price Colored by Segment')
    seg_chart = segs[['Date', 'Close', 'Daily_Return']].tail(400).set_index('Date')
    st.line_chart(seg_chart['Close'], use_container_width=True)

    st.subheader('Daily Return by Segment')
    for seg, color in [('Growth', '🔵'), ('Stable', '🟢'), ('High Volatility', '🔴')]:
        subset = segs[segs['Segment'] == seg]['Daily_Return']
        if len(subset):
            st.markdown(f'**{color} {seg}** — Mean: `{subset.mean()*100:.3f}%` | Std: `{subset.std()*100:.3f}%` | Count: `{len(subset)}`')

    st.markdown('---')
    st.subheader('Segment Distribution')
    st.bar_chart(counts)

    st.download_button('⬇ Download Segments CSV', segs.to_csv(index=False), 'segments.csv', 'text/csv')

# ══════════════════════════════════════════════════
# PAGE 5 — LOGIN
# ══════════════════════════════════════════════════
elif page == '🔑 Login':
    st.title('🔑 Authentication')
    tab1, tab2 = st.tabs(['Login', 'Sign Up'])

    with tab1:
        st.subheader('Sign In')
        email = st.text_input('Email', key='l_email')
        password = st.text_input('Password', type='password', key='l_pass')
        if st.button('Login', type='primary'):
            from backend.auth import login_user
            result = login_user(email, password)
            if result['success']:
                st.success(f'✅ Welcome back, {result["name"]}!')
                st.session_state['user'] = result
            else:
                st.error(result['message'])

    with tab2:
        st.subheader('Create Account')
        name = st.text_input('Full Name')
        email2 = st.text_input('Email', key='s_email')
        pass2 = st.text_input('Password (min 6 chars)', type='password', key='s_pass')
        if st.button('Register', type='primary'):
            if len(pass2) < 6:
                st.error('Password must be at least 6 characters')
            else:
                from backend.auth import register_user
                result = register_user(name, email2, pass2)
                if result['success']:
                    st.success('✅ Account created! You can now log in.')
                else:
                    st.error(result['message'])
