#!/bin/bash
set -e

# Change directory to where the script is located
cd "$(dirname "$0")"

# --- Configuration & Defaults ---
MAX_HOURS=99999
RETRAIN_ALL=0
STATE_FILE=".training_history.log"
SKIP_TASKS=()

# --- Argument Parsing ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --max-hours) MAX_HOURS="$2"; shift ;;
        --retrain-all) RETRAIN_ALL=1 ;;
        --skip) SKIP_TASKS+=("$2"); shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# --- State Management ---
if [ "$RETRAIN_ALL" -eq 1 ]; then
    echo "🧹 Retrain flag passed. Clearing training history..."
    rm -f "$STATE_FILE"
fi

touch "$STATE_FILE"

START_TIME=$(date +%s)
# Handle decimal hours using awk
MAX_SECONDS=$(awk "BEGIN {print int($MAX_HOURS * 3600)}")

echo "=========================================="
echo "🚀 STARTING NEURONOVA GPU-OPTIMIZED MASTER PIPELINE"
echo "⏱️  Time Constraint: $MAX_HOURS hours"
if [ ${#SKIP_TASKS[@]} -gt 0 ]; then
    echo "🚫 Skipping Tasks containing: ${SKIP_TASKS[*]}"
fi
echo "=========================================="

SYMBOLS=("BTCUSDT" "ETHUSDT" "SOLUSDT" "AVAXUSDT" "DOGEUSDT" "BNBUSDT")
INTERVAL="15m"

# --- Task Runner Function ---
run_task() {
    local task_id="$1"
    local task_name="$2"
    shift 2
    local cmd=("$@")

    # 1. Check if user explicitly asked to skip this task
    for skip_item in "${SKIP_TASKS[@]}"; do
        if [[ "$task_id" == *"$skip_item"* ]]; then
            echo "🚫 Explicitly skipping excluded task: $task_name"
            if ! grep -Fxq "$task_id" "$STATE_FILE"; then
                echo "$task_id" >> "$STATE_FILE"
            fi
            return 0
        fi
    done

    # 2. Check if already completed
    if grep -Fxq "$task_id" "$STATE_FILE"; then
        echo "⏭️  Skipping completed task: $task_name"
        return 0
    fi

    # 3. Check time constraint
    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))
    
    if [ "$ELAPSED" -ge "$MAX_SECONDS" ]; then
        echo "=========================================="
        echo "⏳ TIME LIMIT REACHED: $MAX_HOURS hours ($ELAPSED seconds elapsed)."
        echo "💾 Progress successfully saved to $STATE_FILE."
        echo "▶️  Run 'bash run_all_models.sh' again to resume from here."
        echo "▶️  Or run 'bash run_all_models.sh --retrain-all' to start over."
        echo "=========================================="
        exit 0
    fi

    # 4. Execute
    echo "▶️  Running: $task_name"
    "${cmd[@]}"
    
    # 5. Save state
    echo "$task_id" >> "$STATE_FILE"
    echo "✅ Completed: $task_name"
    echo "------------------------------------------"
}

# ==========================================
# PIPELINE TASKS
# ==========================================

run_task "dreamer_global" "1. Unified Dreamer PPO (Global)" \
    python3 models/dreamer/train_dreamer_agent.py

for sym in "${SYMBOLS[@]}"; do
    run_task "ssl_encoder_${sym}" "2. SSL Encoder for $sym" \
        python3 models/representation_learning/train_ssl_encoder.py \
            --symbol $sym \
            --timeframe $INTERVAL \
            --input data/$sym/$INTERVAL/labeled.parquet \
            --output "models/trained/Assets/$sym/$INTERVAL/Representation Learning/ssl_encoder/${sym}_${INTERVAL}_encoder.pth"
done

for sym in "${SYMBOLS[@]}"; do
    run_task "regime_hmm_${sym}" "3. Market Intelligence (HMM Regime) for $sym" \
        python3 models/market_intelligence/train_regime_hmm.py --symbols $sym --interval $INTERVAL
done

# --- Classical Base Learners ---
for sym in "${SYMBOLS[@]}"; do
    run_task "lgbm_${sym}" "4. Base Learner: LGBM for $sym" \
        python3 models/classical_ml/train_lgbm.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "catboost_${sym}" "4. Base Learner: CatBoost for $sym" \
        python3 models/classical_ml/train_catboost.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "node_${sym}" "4. Base Learner: NODE for $sym" \
        python3 models/classical_ml/train_node.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "ngboost_${sym}" "4. Base Learner: NGBoost for $sym" \
        python3 models/classical_ml/train_ngboost.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "tabnet_${sym}" "4. Base Learner: TabNet for $sym" \
        python3 models/classical_ml/train_tabnet.py --symbols $sym --interval $INTERVAL
done

# --- Deep Learners ---
for sym in "${SYMBOLS[@]}"; do
    run_task "lstm_${sym}" "5. Deep Learner: LSTM for $sym" \
        python3 models/predictive_models/train_lstm.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "transformer_${sym}" "5. Deep Learner: Transformer for $sym" \
        python3 models/predictive_models/train_transformer.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "neuralode_${sym}" "5. Deep Learner: NeuralODE for $sym" \
        python3 models/predictive_models/train_neuralode_transformer.py --symbols $sym --interval $INTERVAL
done

for sym in "${SYMBOLS[@]}"; do
    run_task "tcn_${sym}" "5. Deep Learner: TCN for $sym" \
        python3 models/predictive_models/train_tcn.py --symbols $sym --interval $INTERVAL
done

# --- Evolutionary Agents ---
for sym in "${SYMBOLS[@]}"; do
    run_task "darwin_${sym}" "6. Darwin Evolutionary Agents for $sym" \
        python3 models/evolutionary/train_darwin.py --symbol $sym --interval $INTERVAL
done

# --- Meta Aggregator ---
for sym in "${SYMBOLS[@]}"; do
    run_task "meta_king_${sym}" "7. Meta-Learner (Cortex Level 2 KING Aggregator) for $sym" \
        python3 models/train_meta_model.py --symbols $sym --interval $INTERVAL
done


echo "=========================================="
echo "👑 ALL ENSEMBLE MODELS & META-KING TRAINED SUCCESSFULLY!"
echo "=========================================="

echo "▶️  Starting Dashboard Server..."
uvicorn dashboard.server:app --host 127.0.0.1 --port 8000 --reload
