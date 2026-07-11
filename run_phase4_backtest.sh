#!/bin/bash
set -e

echo "=========================================================="
echo "🚀 PHASE 4: WALK-FORWARD VALIDATION"
echo "=========================================================="
echo "Running Walk-Forward Diagnostic vs Purged CV..."

python3 Neuronova/diagnostics/walkforward_validate.py

echo "=========================================================="
echo "✅ Phase 4 Complete!"
echo "=========================================================="
