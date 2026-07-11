#!/bin/bash
set -e

echo "=========================================================="
echo "🚀 PHASE 5: META-KING REBUILD"
echo "=========================================================="
echo "Training Meta-King without autoregressive lag features..."

python3 Neuronova/models/train_meta_model.py --symbols BTCUSDT --trials 2 --splits 2

echo "Running Backtest for Meta-King on BTCUSDT to verify execution..."
python3 Neuronova/backtest/backtest_king.py --symbol BTCUSDT --interval 15m --model king_meta

echo "=========================================================="
echo "✅ Phase 5 Complete!"
echo "=========================================================="
