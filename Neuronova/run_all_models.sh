#!/bin/bash
set -e

echo "=========================================="
echo "🚀 STARTING GPU-OPTIMIZED TRAINING CASCADE"
echo "=========================================="

SYMBOLS=("BTCUSDT" "ETHUSDT" "SOLUSDT")

echo "▶️ 1. Training Encoders (SSL/Fusion)"
for sym in "${SYMBOLS[@]}"; do
    echo "Training SSL Encoder for $sym"
    python3 models/train_ssl_encoder.py \
        --symbol $sym \
        --timeframe 15m \
        --input data/$sym/15m/labeled.parquet \
        --output models/trained/ssl/${sym}_15m_encoder.pt
done

echo "Training Fusion Encoder"
python3 models/train_fusionencoder.py

echo "▶️ 2. Training Base Learners (Tree Models)"
python3 models/train_lgbm.py
python3 models/train_xgb.py
python3 models/train_catboost.py

echo "▶️ 3. Training Deep Learning Models"
python3 models/train_mlp_dropout.py
python3 models/train_mlp_quantile.py
python3 models/train_lstm.py
python3 models/train_transformer.py

echo "▶️ 4. Training Meta-Learner (Cortex Level 2)"
python3 models/train_meta_model.py

echo "=========================================="
echo "✅ ALL FAST MODELS TRAINED SUCCESSFULLY"
echo "=========================================="

uvicorn dashboard.server:app --host 127.0.0.1 --port 8000 --reload
