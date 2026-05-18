# === io_utils.py ===
import os
import pandas as pd

def load_csv_data(path, dropna=True):
    """
    Load a CSV and return clean DataFrame.
    Returns empty DataFrame on failure.
    """ 
    try:
        df = pd.read_csv(path)
        if dropna:
            df = df.dropna()
        return df
    except Exception as e:
        print(f"❌ Failed to load {path}: {e}")
        return pd.DataFrame()

def save_csv_data(df: pd.DataFrame, path: str, index: bool = False):
    """
    Saves a DataFrame to CSV safely.
    Creates directories if missing.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=index)
        print(f"💾 Saved CSV to {path}")
    except Exception as e:
        print(f"❌ Failed to save CSV to {path}: {e}")

def file_exists(path):
    """
    Checks if a file exists.
    """
    return os.path.isfile(path)

def get_script_path(name, base_dir="Neuronova"):
    """
    Returns full path to a file within the project.
    """
    return os.path.join(base_dir, name)
