#!/bin/bash
cd /home/prateek/Code/personal/Veryonyx/

# Activate the virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

cd Neuronova/models/classical_ml
mkdir -p ../../reporting
LOGFILE="../../reporting/classical_ml_retrain.log"
echo "Starting retraining at $(date)" > $LOGFILE

for SYMBOL in BTCUSDT; do
    echo "=====================================" >> $LOGFILE
    echo "  TRAINING NODE $SYMBOL" >> $LOGFILE
    python3 train_node.py --symbols $SYMBOL --trials 8 --splits 3 >> $LOGFILE 2>&1
done

echo "Retraining complete at $(date)" >> $LOGFILE
