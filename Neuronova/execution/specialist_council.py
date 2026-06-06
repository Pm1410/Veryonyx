import os
import sys
import psutil
import joblib
import torch
import glob
import xgboost as xgb
import numpy as np

# Ensure Neuronova root is in path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.models.ssl_encoder import load_ssl_encoder
from Neuronova.models.predictive_models.train_lstm import LSTMAttentionClassifier
from Neuronova.models.predictive_models.train_tft import TemporalFusionTransformer
from Neuronova.models.predictive_models.train_transformer import TransformerClassifier
from Neuronova.models.predictive_models.train_neuralode_transformer import AugmentedODETransformer
import json
class SpecialistCouncil:
    """
    Loads and holds all specialist models in system RAM for fast CPU inference.
    """
    def __init__(self, symbol="BTCUSDT", interval="15m"):
        self.symbol = symbol
        self.interval = interval
        self.models = {}
        self.device = torch.device("cpu")
        
        print("Loading specialist council to RAM (CPU)...")
        
        self.assets_dir = os.path.join(
            PROJECT_ROOT, "Neuronova", "models", "trained", "Assets", symbol, interval
        )
        
        # Load Meta-King metadata to know exactly which columns it expects
        meta_king_dir = os.path.join(self.assets_dir, "Meta King", "meta_king")
        metadata_path = os.path.join(meta_king_dir, "king_metadata.pkl")
        if os.path.exists(metadata_path):
            self.meta_metadata = joblib.load(metadata_path)
            self.meta_features = self.meta_metadata["features"]
            print(f"✅ Meta-King expects {len(self.meta_features)} features.")
        else:
            raise FileNotFoundError(f"Meta-King metadata not found at {metadata_path}")
            
        # Load all Meta-King folds for ensemble averaging
        self.meta_king_folds = []
        for fold_idx in range(4):
            fold_path = os.path.join(meta_king_dir, f"king_fold_{fold_idx}.pkl")
            if os.path.exists(fold_path):
                self.meta_king_folds.append(joblib.load(fold_path))
                print(f"  ✅ King fold {fold_idx} loaded")
            else:
                print(f"  ⚠️  King fold {fold_idx} not found at {fold_path}")

        if not self.meta_king_folds:
            raise FileNotFoundError(f"No Meta-King folds found in {meta_king_dir}")

        # Backward-compat alias — nothing else breaks if it references meta_king
        self.meta_king = self.meta_king_folds[0]
        print(f"✅ Meta-King ensemble: {len(self.meta_king_folds)} folds loaded.")
        
        # Load SSL Encoder
        ssl_path = os.path.join(self.assets_dir, "Representation Learning", "ssl_encoder", f"{symbol}_{interval}_encoder.pth")
        if not os.path.exists(ssl_path):
            # Fallback
            ssl_path = glob.glob(os.path.join(self.assets_dir, "Representation Learning", "ssl_encoder", "*.pth"))
            ssl_path = ssl_path[0] if ssl_path else None
            
        if ssl_path and os.path.exists(ssl_path):
            try:
                self.ssl_encoder = load_ssl_encoder(ssl_path, device=self.device)
            except Exception as e:
                print(f"⚠️ Failed to load SSL Encoder: {e}")
                self.ssl_encoder = None
        else:
            print("⚠️ SSL Encoder not found!")
            self.ssl_encoder = None
            
        self._load_all_specialists()
        
        ram_gb = psutil.Process().memory_info().rss / 1e9
        print(f"✅ Council loaded. RAM usage: ~{ram_gb:.2f}GB")

    def _load_all_specialists(self):
        """Dynamically load one fold of each model type found in the assets dir."""
        
        # Classical ML
        cml_dir = os.path.join(self.assets_dir, "Classical ML")
        if os.path.exists(cml_dir):
            for model_dir in os.listdir(cml_dir):
                full_dir = os.path.join(cml_dir, model_dir)
                if not os.path.isdir(full_dir): continue
                if "minirocket" in model_dir.lower(): continue
                
                name = model_dir.replace("_ensemble", "")
                
                # Name mapping for Meta-King alignment
                if model_dir == "lgbm_ensemble": name = "lgbm_ensemble"
                if model_dir == "xgb_ensemble": name = "xgb_ensemble"
                if model_dir == "catboost_ensemble": name = "catboost"
                
                # Try finding a pkl or json
                pkl_files = glob.glob(os.path.join(full_dir, "*.pkl"))
                json_files = glob.glob(os.path.join(full_dir, "*.json"))
                
                if json_files and "xgb" in name:
                    model = xgb.XGBClassifier()
                    model.load_model(json_files[0])
                    self.models[name] = ("xgb", model)
                elif pkl_files:
                    try:
                        # Find the ensemble pkl
                        pkl_to_load = pkl_files[0]
                        for f in pkl_files:
                            if "ensemble" in f.lower() or "final" in f.lower() or "regime" in f.lower():
                                pkl_to_load = f
                        model = joblib.load(pkl_to_load)
                        self.models[name] = ("joblib", model)
                    except Exception as e:
                        print(f"Failed to load {pkl_files[0]}: {e}")
                        
        # Predictive Models (Deep Learning)
        dl_dir = os.path.join(self.assets_dir, "Predictive Models")
        if os.path.exists(dl_dir):
            for model_dir in os.listdir(dl_dir):
                full_dir = os.path.join(dl_dir, model_dir)
                if not os.path.isdir(full_dir): continue
                
                pt_files = glob.glob(os.path.join(full_dir, "*.pt"))
                if pt_files:
                    try:
                        # Prefer fold_0 over arbitrary HPO checkpoints
                        pt_to_load = pt_files[0]
                        folds = sorted([f for f in pt_files if "fold" in f])
                        # Filter to only the final folds 0-3, ignore large HPO numbers
                        final_folds = [f for f in folds if f.split("_fold_")[-1].split(".")[0] in ["0", "1", "2", "3"]]
                        if final_folds: pt_to_load = final_folds[0]
                        
                        # Try to find corresponding params json
                        params_file = None
                        if "lstm" in model_dir: params_file = os.path.join(full_dir, "lstm_params.json")
                        elif "tft" in model_dir: params_file = os.path.join(full_dir, "tft_params.json")
                        elif "transformer" in model_dir: params_file = os.path.join(full_dir, "transformer_params.json")
                        elif "neuralode" in model_dir: params_file = os.path.join(full_dir, "neuralode_params.json")
                        
                        params = None
                        if params_file and os.path.exists(params_file):
                            with open(params_file, "r") as f:
                                params = json.load(f)
                        
                        state_dict_or_model = torch.load(pt_to_load, map_location=self.device, weights_only=False)
                        
                        if isinstance(state_dict_or_model, dict):
                            if params is None:
                                print(f"⚠️ {model_dir} is a state_dict without architecture params. Cannot load for live inference.")
                                continue
                            
                            # Instantiate based on model type
                            input_dim = params.get("input_dim")
                            seq_len = params.get("seq_len")
                            
                            if "lstm" in model_dir:
                                model = LSTMAttentionClassifier(input_dim, params).to(self.device)
                            elif "tft" in model_dir:
                                model = TemporalFusionTransformer(input_dim, params).to(self.device)
                            elif "transformer" in model_dir:
                                model = TransformerClassifier(input_dim, seq_len, params).to(self.device)
                            elif "neuralode" in model_dir:
                                model = AugmentedODETransformer(input_dim, params, seq_len=seq_len).to(self.device)
                            else:
                                print(f"⚠️ Unknown deep architecture {model_dir}")
                                continue
                                
                            model.input_dim = input_dim
                            
                            model.load_state_dict(state_dict_or_model)
                        else:
                            model = state_dict_or_model
                            
                        if hasattr(model, "eval"):
                            model.eval()
                            
                        # Name mapping for Meta-King alignment
                        name = model_dir
                        if name == "lstm_ensemble": name = "lstm_ssl_ensemble"
                        if name == "transformer_ensemble": name = "transformer_ssl_adv"
                        
                        self.models[name] = ("torch", model)
                    except Exception as e:
                        print(f"Failed to load {pt_files[0]}: {e}")
                else:
                    # Fallback for other files if needed
                    pass
                        
        # Darwin (Top 3 agents)
        # Since Darwin agents saved their soft preds offline and may not have 
        # live .pt weights, we add them as placeholders so the pipeline imputes neutral probabilities
        # for them, preventing missing-column errors in Meta-King.
        self.models["darwin_0"] = (None, None)
        self.models["darwin_1"] = (None, None)
        self.models["darwin_2"] = (None, None)
        self.models["rl_agent"] = (None, None)

        # Add regime_hmm to the predictive models so Meta King gets its probabilities
        if hasattr(self, 'regime_detector') and self.regime_detector is not None:
            self.models["regime_hmm"] = ("hmm", self.regime_detector)
                
        # Other explicit paths if needed...
        print(f"Loaded {len(self.models)} specialist ensembles/models.")

