import os
import sys
import argparse
import subprocess
import time
import gc

# Attempt to load torch to flush VRAM between runs
try:
    import torch
except ImportError:
    torch = None

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CLASSICAL_MODELS = [
    "train_lgbm.py",
    # "train_xgb.py",
    "train_catboost.py",
    "train_node.py",
    "train_tabnet.py",
    "train_ngboost.py"
]

def recycle_resources():
    """Trigger Python GC and empty CUDA VRAM caches to maximize hardware stability on 8GB GPUs."""
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser(description="Train all Classical ML models sequentially.")
    parser.add_argument("--symbols", nargs="+", default=["SOLUSDT","BNBUSDT","DOGEUSDT","AVAXUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    args = parser.parse_args()

    total_start = time.time()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    for symbol in args.symbols:
        print(f"\n{'='*70}")
        print(f"🚀 INITIATING MAX-ALPHA CLASSICAL PIPELINE FOR {symbol} ({args.interval})")
        print(f"{'='*70}")
        
        for model_script in CLASSICAL_MODELS:
            script_path = os.path.join(script_dir, model_script)
            
            if not os.path.exists(script_path):
                print(f"⚠️ Warning: {model_script} not found. Skipping.")
                continue
                
            print(f"\n>>> Executing {model_script} for {symbol}...")
            
            # Using subprocess to prevent VRAM memory leaks between heavily loaded ML tasks
            cmd = [
                sys.executable, script_path, 
                "--symbols", symbol, 
                "--interval", args.interval
            ]
            
            try:
                t0 = time.time()
                # Run the script in an isolated process to guarantee 0% VRAM leak
                subprocess.run(cmd, check=True)
                elapsed = time.time() - t0
                print(f"✅ {model_script} completed seamlessly in {elapsed/60:.1f} minutes.")
            except subprocess.CalledProcessError as e:
                print(f"❌ ERROR: {model_script} failed with exit code {e.returncode}.")
            except KeyboardInterrupt:
                print("\n🛑 Pipeline manually halted by user.")
                sys.exit(130)
            finally:
                recycle_resources()
                time.sleep(2) # Give the OS a moment to flush buffers
                
    total_elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"🎉 ALL CLASSICAL LIMIT-PUSHING MODELS COMPLETED. Total Time: {total_elapsed/60:.1f} min")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
