#!/bin/bash
set -e

echo "=========================================================="
echo "🚀 PHASE 3: NON-PRICE FEATURE ENGINEERING"
echo "=========================================================="
echo "Generating features for all symbols..."

python3 Neuronova/features/feature_engineering.py

echo "=========================================================="
echo "✅ Phase 3 Complete!"
echo "=========================================================="
