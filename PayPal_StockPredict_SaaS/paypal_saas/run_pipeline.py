"""
run_pipeline.py — One-click full pipeline runner
Usage: python run_pipeline.py
"""
import sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def banner(title):
    print('\n' + '='*55)
    print(f'  {title}')
    print('='*55)

def main():
    print('\n🚀 PayPal Stock Prediction SaaS — Full Pipeline')
    print('   Dataset: data/raw/PayPal_historical_data.csv')

    # Step 1 — Preprocess
    banner('STEP 1/4 — Data Preprocessing & Feature Engineering')
    t0 = time.time()
    from preprocess import preprocess
    df = preprocess()
    print(f'   ✅ Done in {time.time()-t0:.1f}s | {len(df)} rows | {len(df.columns)} columns')

    # Step 2 — Train
    banner('STEP 2/4 — Model Training (Time Series CV)')
    t0 = time.time()
    from train import train
    compare_df, best = train()
    print(f'   ✅ Done in {time.time()-t0:.1f}s | Best: {best}')

    # Step 3 — Predict
    banner('STEP 3/4 — Prediction Engine')
    t0 = time.time()
    from predict import predict_next, generate_predictions_csv
    result = predict_next()
    generate_predictions_csv()
    print(f'   ✅ Done in {time.time()-t0:.1f}s')
    print(f'   📅 Date       : {result["date"]}')
    print(f'   💰 Current    : ${result["current_price"]:.2f}')
    print(f'   🔮 Predicted  : ${result["predicted_price"]:.2f}')
    print(f'   📊 Signal     : {result["signal"]} — {result["direction"]}')
    print(f'   📈 Change     : {result["change_pct"]:+.2f}%')

    # Step 4 — Segment
    banner('STEP 4/4 — Market Segmentation (KMeans K=3)')
    t0 = time.time()
    from segment import segment
    seg = segment()
    print(f'   ✅ Done in {time.time()-t0:.1f}s')

    # Summary
    banner('✅ PIPELINE COMPLETE')
    print('   📊 Dashboard  → open dashboard.html in browser')
    print('   📁 Exports    → exports/ (predictions, segments, model_comparison)')
    print('   🤖 Models     → models/ (best_model.pkl, scaler.pkl)')
    print()
    print('   To start API:        uvicorn backend.main:app --reload')
    print('   To start Streamlit:  streamlit run frontend/app.py')
    print()

if __name__ == '__main__':
    main()
