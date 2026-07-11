import os
import glob
import re

def patch_file(filepath):
    with open(filepath, 'r') as f:
        content = f.read()

    original = content
    # Replace get_purged_cv_splits kwargs
    content = re.sub(r'embargo=\d+', 'embargo=32', content)
    
    # In train_meta_model.py, remove dead models
    if "train_meta_model.py" in filepath:
        content = content.replace('        "regime_hmm_oof.parquet",\n', '')
        content = content.replace('        "darwin_0_oof.parquet",\n', '')
        content = content.replace('        "dreamer_oof.parquet",\n', '')
        
    # Check for 18-month recency cutoff (add if not present in train_* scripts)
    if "models/classical_ml/train_" in filepath or "models/predictive_models/train_" in filepath:
        if "pd.DateOffset(months=18)" not in content and "DateOffset" not in content:
            # We will insert it after dropping NaNs in features
            # Let's find where df is sorted or dropping NaNs, usually: `df = df.sort_index()`
            cutoff_logic = """
    # 18-Month Recency Cutoff
    cutoff_date = df.index.max() - pd.DateOffset(months=18)
    df = df[df.index > cutoff_date]
    logging.info(f"Applied 18-month recency cutoff. Rows remaining: {len(df)}")
"""
            # Best place is right after loading data
            content = content.replace('df = df.sort_index()', 'df = df.sort_index()' + cutoff_logic)

    if original != content:
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"Patched {filepath}")

if __name__ == "__main__":
    search_paths = [
        "Neuronova/models/classical_ml/*.py",
        "Neuronova/models/predictive_models/*.py",
        "Neuronova/models/train_meta_model.py"
    ]
    for pattern in search_paths:
        for filepath in glob.glob(pattern):
            patch_file(filepath)
