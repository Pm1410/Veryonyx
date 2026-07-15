#!/bin/bash
echo "Waiting for train_rl_agent.py to finish..."
# Wait for the python3 Neuronova/models/reinforcement_learning/train_rl_agent.py process to exit
while pgrep -f "train_rl_agent.py" > /dev/null; do
    sleep 10
done

echo "Training finished. Generating OOF predictions..."
python3 Neuronova/models/reinforcement_learning/generate_rl_oof.py --symbol BTCUSDT --interval 15m

echo "OOF generated. Retraining Meta-King..."
# We need to make sure the environment path is correct
cd /home/prateek/Code/personal/Veryonyx
export PYTHONPATH=/home/prateek/Code/personal/Veryonyx:$PYTHONPATH
python3 -c "
import sys
sys.path.insert(0, '.')
from Neuronova.models.train_meta_model import train_king_meta
train_king_meta(symbol='BTCUSDT', interval='15m')
"

echo "Darwin orchestration complete. Run backtest to verify!"
