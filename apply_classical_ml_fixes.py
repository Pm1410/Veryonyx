import os

# --- 1. train_ngboost.py ---
with open("Neuronova/models/classical_ml/train_ngboost.py", "r") as f:
    text = f.read()

# Fix 1: Zero-Row Contamination
target_save_block = """    eval_idx_all = np.concatenate(valid_eval_indices) if len(splits)==1 else np.concatenate([idx for _, idx in splits])
    y_true_eval = y[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\\n--- 💯 Deep NGBoost OOF Multi-Class Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
    logging.info(f"\\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs, columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps
    df_preds = df_preds.iloc[eval_idx_all].reset_index(drop=True)
    df_preds["model"] = "ngboost_ensemble"
"""

replacement_save_block = """    eval_idx_all = np.sort(np.unique(np.concatenate([va_idx for _, va_idx in splits])))
    y_true_eval = y[eval_idx_all]
    probs_eval = oof_probs[eval_idx_all]
    preds_eval = np.argmax(probs_eval, axis=1)

    logging.info(f"\\n--- 💯 Deep NGBoost OOF Multi-Class Results ---")
    logging.info(f"Test Accuracy: {accuracy_score(y_true_eval, preds_eval):.4f}")
    logging.info(f"LogLoss: {log_loss(y_true_eval, probs_eval, labels=[0, 1, 2]):.4f}")
    logging.info(f"F1 Score: {f1_score(y_true_eval, preds_eval, average='macro'):.4f}")
    logging.info(f"\\n{classification_report(y_true_eval, preds_eval, zero_division=0)}")

    # === SAVE OOF SOFT PRED FILE ===
    df_preds = pd.DataFrame(oof_probs[eval_idx_all], columns=["prob_down", "prob_neutral", "prob_up"])
    df_preds["timestamp"] = timestamps[eval_idx_all]
    df_preds.sort_values("timestamp", inplace=True)
    df_preds.reset_index(drop=True, inplace=True)
    df_preds["model"] = "ngboost_ensemble"
    df_preds["oof_recency_weight"] = np.linspace(0.5, 1.0, len(df_preds))
"""
text = text.replace(target_save_block, replacement_save_block)
text = text.replace("    valid_eval_indices = []\n\n    for fold, (tr_idx, va_idx) in enumerate(splits):\n        valid_eval_indices.extend(va_idx)", "    for fold, (tr_idx, va_idx) in enumerate(splits):")
with open("Neuronova/models/classical_ml/train_ngboost.py", "w") as f: f.write(text)


# --- 2. train_catboost.py ---
with open("Neuronova/models/classical_ml/train_catboost.py", "r") as f: text = f.read()
text = text.replace("from sklearn.isotonic import IsotonicRegression\n", "")

sharpen_target = """    df = pd.DataFrame(
        final_probs,
        columns=["prob_down", "prob_neutral", "prob_up"],
        index=X.iloc[eval_indices].index
    )"""

sharpen_replacement = """    temperature = 0.7
    final_probs = final_probs ** (1 / temperature)
    final_probs = final_probs / final_probs.sum(axis=1, keepdims=True)

    df = pd.DataFrame(
        final_probs,
        columns=["prob_down", "prob_neutral", "prob_up"],
        index=X.iloc[eval_indices].index
    )"""
text = text.replace(sharpen_target, sharpen_replacement)

# Adding label dist check
gate_target = """    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}- {interval}: {e}")
        return"""
gate_replacement = """    except Exception as e:
        logging.error(f"❌ Failed to load/validate {symbol}- {interval}: {e}")
        return

    label_dist = y.value_counts(normalize=True)
    logging.info(f"Label distribution:\\n{label_dist}")
    for cls in [0, 1, 2]:
        assert label_dist.get(cls, 0) > 0.10, f"🚨 Class {cls} has <10% representation ({label_dist.get(cls,0):.1%}). Labeling is broken. Abort."
    assert label_dist.get(1, 0) < 0.70, "🚨 Neutral class >70%! TP/SL params are wrong. Abort."
"""
text = text.replace(gate_target, gate_replacement)
text = text.replace("    df[\"model\"] = \"catboost\"", "    df[\"model\"] = \"catboost\"\n    df[\"oof_recency_weight\"] = np.linspace(0.5, 1.0, len(df))")
with open("Neuronova/models/classical_ml/train_catboost.py", "w") as f: f.write(text)


# --- 3. Regime scripts (train_lgbm.py, train_xgb.py, train_node.py) ---
for script in ["train_lgbm.py", "train_xgb.py", "train_node.py"]:
    with open(f"Neuronova/models/classical_ml/{script}", "r") as f: text = f.read()
    
    # NaN min_periods fix
    regime_target = """    df["vol"] = df["close"].pct_change().rolling(50).std()
    df["ema_fast"] = df["close"].ewm(20).mean()
    df["ema_slow"] = df["close"].ewm(100).mean()"""
    regime_replacement = """    df["vol"] = df["close"].pct_change().rolling(50, min_periods=50).std()
    df["ema_fast"] = df["close"].ewm(span=20, min_periods=20).mean()
    df["ema_slow"] = df["close"].ewm(span=100, min_periods=100).mean()
    df.dropna(subset=["vol", "ema_fast", "ema_slow"], inplace=True)"""
    text = text.replace(regime_target, regime_replacement)
    
    # Coverage warning
    cov_target = """    if out_probs_all:
        probs = np.vstack(out_probs_all)
        idx = np.concatenate(out_idx_all)
        targets = np.concatenate(out_targets_all)"""
    cov_replacement = """    if out_probs_all:
        probs = np.vstack(out_probs_all)
        idx = np.concatenate(out_idx_all)
        targets = np.concatenate(out_targets_all)
        
        coverage = len(idx) / len(X) if 'X' in locals() else len(idx) / len(df)
        logging.info(f"OOF Coverage: {coverage:.1%} of total data")
        if coverage < 0.55:
            logging.warning(f"⚠️ Low OOF coverage! King meta will have reduced training data.")"""
    text = text.replace(cov_target, cov_replacement)
    
    # Recency weight
    if "df_preds[\"model\"] =" in text:
        text = text.replace("df_preds[\"model\"] =", "df_preds[\"oof_recency_weight\"] = np.linspace(0.5, 1.0, len(df_preds))\n        df_preds[\"model\"] =")
        
    with open(f"Neuronova/models/classical_ml/{script}", "w") as f: f.write(text)


# --- 4. train_tabnet.py ---
with open("Neuronova/models/classical_ml/train_tabnet.py", "r") as f: text = f.read()

hpo_target = """    HPO_MAX_SAMPLES = 25000
    if len(X) > HPO_MAX_SAMPLES:
        X_hpo = X[-HPO_MAX_SAMPLES:]
        y_hpo = y[-HPO_MAX_SAMPLES:]
    else:
        X_hpo = X
        y_hpo = y"""
hpo_replacement = """    HPO_MAX_SAMPLES = 25000
    hpo_start = max(0, len(X) // 4)
    hpo_end = hpo_start + HPO_MAX_SAMPLES
    X_hpo = X[hpo_start:hpo_end]
    y_hpo = y[hpo_start:hpo_end]"""
text = text.replace(hpo_target, hpo_replacement)
text = text.replace("df_preds[\"model\"] = \"tabnet_ensemble\"", "df_preds[\"model\"] = \"tabnet_ensemble\"\n    df_preds[\"oof_recency_weight\"] = np.linspace(0.5, 1.0, len(df_preds))")

with open("Neuronova/models/classical_ml/train_tabnet.py", "w") as f: f.write(text)


# --- 5. train_node.py (HPO Embargo) ---
with open("Neuronova/models/classical_ml/train_node.py", "r") as f: text = f.read()
node_hpo_target = """        # Optuna HPO
        HPO_MAX_SAMPLES = 15000
        df_hpo = df_r.iloc[-HPO_MAX_SAMPLES:] if len(df_r) > HPO_MAX_SAMPLES else df_r"""
node_hpo_replacement = """        # Optuna HPO
        HPO_MAX_SAMPLES = 15000
        hpo_start = max(0, len(df_r) // 4)
        df_hpo = df_r.iloc[hpo_start:hpo_start+HPO_MAX_SAMPLES]
        embargo_size = max(20, len(df_r) // 500)"""
text = text.replace(node_hpo_target, node_hpo_replacement)
text = text.replace("splits = get_purged_cv_splits(len(df_hpo), n_splits=1, embargo=20)", "splits = get_purged_cv_splits(len(df_hpo), n_splits=1, embargo=embargo_size)")
text = text.replace("splits = get_purged_cv_splits(len(df_r), n_splits=n_splits, embargo=20)", "splits = get_purged_cv_splits(len(df_r), n_splits=n_splits, embargo=embargo_size)")

with open("Neuronova/models/classical_ml/train_node.py", "w") as f: f.write(text)


# --- 6. Add Distribution Logging to all ---
scripts = ["train_ngboost.py", "train_catboost.py", "train_lgbm.py", "train_xgb.py", "train_node.py", "train_tabnet.py"]
for script in scripts:
    with open(f"Neuronova/models/classical_ml/{script}", "r") as f: text = f.read()
    
    if "train_catboost" in script or "train_ngboost" in script or "train_tabnet" in script:
        # these scripts use "X, y" or "X, y, timestamps"
        load_target = "y = df[\"target\"].astype(int).values" if "train_tabnet" in script or "train_ngboost" in script else "y = df[\"target\"].astype(int)"
        load_replacement = load_target + """\n    dist = pd.Series(y).value_counts(normalize=True).sort_index()\n    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\\n{dist.to_string()}")\n"""
        text = text.replace(load_target, load_replacement)
    elif "train_lgbm" in script or "train_xgb" in script:
        load_target = "y = df[\"target\"].astype(int)"
        load_replacement = load_target + """\n    dist = pd.Series(y).value_counts(normalize=True).sort_index()\n    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\\n{dist.to_string()}")\n"""
        text = text.replace(load_target, load_replacement)
    elif "train_node" in script:
        load_target = "df_final['target'] = df_final['target'].astype(int)"
        load_replacement = load_target + """\n    dist = pd.Series(df_final['target']).value_counts(normalize=True).sort_index()\n    logging.info(f"Label distribution (0=DOWN, 1=NEUTRAL, 2=UP):\\n{dist.to_string()}")\n"""
        text = text.replace(load_target, load_replacement)

    with open(f"Neuronova/models/classical_ml/{script}", "w") as f: f.write(text)

print("All Classical ML fixes applied successfully.")
