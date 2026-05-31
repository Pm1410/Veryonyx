import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.execution.bybit_paper_runner import init_bybit_demo
from Neuronova.execution.specialist_council import SpecialistCouncil
from Neuronova.execution.live_features import build_live_feature_row, get_all_predictions_safe
import pandas as pd

def test_pipeline():
    symbol = "SOLUSDT"
    interval = "15m"
    
    print(f"\n🚀 Initializing Live Pipeline Test for {symbol} ({interval})")
    
    # 1. Initialize CCXT
    t0 = time.time()
    try:
        public_exchange, _ = init_bybit_demo()
        print(f"✅ Exchange initialized in {time.time() - t0:.2f}s")
    except Exception as e:
        print(f"❌ Failed to init exchange: {e}")
        return

    # 2. Load Council
    t1 = time.time()
    try:
        council = SpecialistCouncil(symbol, interval)
        print(f"✅ Council loaded in {time.time() - t1:.2f}s")
    except Exception as e:
        print(f"❌ Failed to load council: {e}")
        return

    # 3. Build Live Features
    t2 = time.time()
    print("\n⏳ Fetching 200 candles and building stateless features...")
    try:
        df_features = build_live_feature_row(public_exchange, symbol, council, interval)
        print(f"✅ Features built in {time.time() - t2:.2f}s | Shape: {df_features.shape}")
    except Exception as e:
        print(f"❌ Failed to build features: {e}")
        import traceback
        traceback.print_exc()
        return

    # 4. Get Specialist Predictions
    t3 = time.time()
    print("\n⏳ Running 10-specialist inference ensemble...")
    try:
        meta_row, failed = get_all_predictions_safe(council, df_features)
        print(f"✅ Specialists finished in {time.time() - t3:.2f}s")
        if failed:
            print(f"⚠️ Failed specialists imputed to neutral: {failed}")
    except Exception as e:
        print(f"❌ Failed to get predictions: {e}")
        import traceback
        traceback.print_exc()
        return

    if meta_row is None:
        print("❌ Pipeline aborted: >3 specialists failed")
        return

    # 5. Meta-King Final Prediction
    t4 = time.time()
    print("\n⏳ Meta-King synthesizing consensus signal...")
    try:
        feature_values = pd.DataFrame([meta_row])[council.meta_features]
        probs = council.meta_king.predict_proba(feature_values)[0]
        print(f"✅ Meta-King finished in {time.time() - t4:.2f}s")
        
        prob_down, prob_neutral, prob_up = probs[0], probs[1], probs[2]
        print(f"\n🎯 FINAL LIVE SIGNAL FOR {symbol}:")
        print(f"   ⬆️ UP:      {prob_up:.1%}")
        print(f"   ➖ NEUTRAL: {prob_neutral:.1%}")
        print(f"   ⬇️ DOWN:    {prob_down:.1%}")
        
    except Exception as e:
        print(f"❌ Failed to run Meta-King: {e}")
        import traceback
        traceback.print_exc()
        return
        
    print(f"\n✅ Total End-to-End Pipeline Time (excl startup): {time.time() - t2:.2f}s")

if __name__ == "__main__":
    test_pipeline()
