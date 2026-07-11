import os
import sys
import argparse
import subprocess
import logging
from datetime import datetime

# === Setup ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🚀 %(levelname)s: %(message)s')


def run_command(cmd, name):
    logging.info(f"========== STARTING: {name} ==========")
    logging.info(f"Command: {' '.join(cmd)}")
    
    start_time = datetime.now()
    try:
        # Run command and stream output directly to console
        process = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
        process.wait()
        
        if process.returncode != 0:
            logging.error(f"❌ {name} FAILED with exit code {process.returncode}")
            return False
            
        duration = datetime.now() - start_time
        logging.info(f"✅ {name} COMPLETED SUCCESSFULLY in {duration}")
        return True
        
    except KeyboardInterrupt:
        logging.warning(f"⚠️ {name} INTERRUPTED by user")
        process.terminate()
        return False
    except Exception as e:
        logging.error(f"❌ {name} ENCOUNTERED ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Deep Learning Pipeline Master Runner")
    parser.add_argument("--symbols", nargs="+", default=["DOGEUSDT2"], help="Symbols to train")
    parser.add_argument("--interval", type=str, default="15m", help="Timeframe interval")
    parser.add_argument("--skip-encoder", action="store_true", help="Skip SSL encoder training")
    parser.add_argument("--skip-tft", action="store_true", help="Skip TFT (slowest model)")
    parser.add_argument("--skip-ode", action="store_true", help="Skip NeuralODE (slowest model)")
    args = parser.parse_args()

    # The deep scripts to run (script_path, name)
    deep_models = [
        ("models/predictive_models/train_tcn.py", "TCN Ensemble"),
        ("models/predictive_models/train_transformer.py", "Transformer Ensemble"),
        ("models/predictive_models/train_lstm.py", "LSTM Ensemble"),
    ]
    
    # if not args.skip_tft:
    #     deep_models.append(("models/predictive_models/train_tft.py", "TFT Ensemble"))
    if not args.skip_ode:
        deep_models.append(("models/predictive_models/train_neuralode_transformer.py", "NeuralODE Ensemble"))

    total_start = datetime.now()

    for sym in args.symbols:
        logging.info(f"\n{'='*50}\n🚀 COMMENCING DEEP PIPELINE FOR {sym} ({args.interval})\n{'='*50}")
        
        # 1. Train SSL Encoder
        if not args.skip_encoder:
            input_data = f"data/{sym}/{args.interval}/labeled.parquet"
            output_model = f"models/trained/ssl/{sym}_{args.interval}_encoder.pth"
            
            # The encoder script requires specific args
            cmd = [
                sys.executable, "models/representation_learning/train_ssl_encoder.py",
                "--symbol", sym,
                "--timeframe", args.interval,
                "--input", input_data,
                "--output", output_model,
                "--config", "config/dreamer_config.yaml"
            ]
            
            success = run_command(cmd, f"SSL Encoder ({sym})")
            if not success:
                logging.error("Stopping pipeline due to encoder failure.")
                sys.exit(1)
        else:
            logging.info(f"⏩ Skipping SSL Encoder for {sym}")

        # 2. Train Deep Predictive Models
        for script, name in deep_models:
            cmd = [
                sys.executable, script,
                "--symbols", sym,
                "--interval", args.interval
            ]
            success = run_command(cmd, f"{name} ({sym})")
            if not success:
                logging.warning(f"⚠️ {name} failed for {sym}. Continuing to next model...")

    total_duration = datetime.now() - total_start
    logging.info(f"\n{'='*50}\n🎉 ALL DEEP PIPELINES COMPLETED IN {total_duration}\n{'='*50}")


if __name__ == "__main__":
    main()
