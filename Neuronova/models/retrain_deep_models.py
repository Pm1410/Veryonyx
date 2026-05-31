import os
import sys
import subprocess
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] 🚀 %(levelname)s: %(message)s')

def run_script(script_path, args):
    cmd = ["python3", script_path] + args
    logging.info(f"Running: {' '.join(cmd)}")
    try:
        # Use PYTHONPATH to ensure imports work
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        
        result = subprocess.run(cmd, env=env, check=True)
        logging.info(f"✅ Successfully completed {script_path}\n")
    except subprocess.CalledProcessError as e:
        logging.error(f"❌ Failed to run {script_path}. Error: {e}\n")
        sys.exit(1)

def main():
    base_dir = os.path.dirname(__file__)
    predictive_dir = os.path.join(base_dir, "predictive_models")
    
    # We will pass a small number of trials/splits to generate the params quickly,
    # or the user can modify this if they want a full heavy retrain.
    # We use 5 trials to be relatively fast but still let Optuna work.
    common_args = ["--symbols", "SOLUSDT", "--interval", "15m", "--trials", "5", "--splits", "2"]
    
    scripts = [
        os.path.join(predictive_dir, "train_lstm.py"),
        os.path.join(predictive_dir, "train_tft.py"),
        os.path.join(predictive_dir, "train_transformer.py"),
        os.path.join(predictive_dir, "train_neuralode_transformer.py")
    ]
    
    logging.info("Starting PyTorch Deep Learning Model Retraining...")
    logging.info("This will generate the required *params.json files for Live Inference.\n")
    
    for script in scripts:
        if not os.path.exists(script):
            logging.error(f"Could not find {script}")
            continue
        run_script(script, common_args)
        
    logging.info("🎉 All deep learning models retrained and parameters saved successfully!")
    logging.info("You can now run `bybit_paper_runner.py` and it will dynamically reconstruct and load the PyTorch models!")

if __name__ == "__main__":
    main()
