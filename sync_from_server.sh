#!/bin/bash
# sync_from_server.sh
# Run this locally on your laptop while the dashboard is running.
# It pulls the tiny telemetry JSON and CSV logs from the server every 2 seconds
# without putting any memory pressure on the remote server.

SERVER_IP="104.211.114.15"
KEY_PATH="$HOME/.ssh/neuronova-key.pem"
REMOTE_USER="neuronova"
REMOTE_DIR="~/Veryonyx"
LOCAL_DIR="/home/prateek/Code/personal/Veryonyx"

echo "🔄 Starting lightweight sync from $SERVER_IP..."
echo "Press Ctrl+C to stop."

while true; do
    # Sync live_temp JSON files
    rsync -avz --delete -e "ssh -i $KEY_PATH -o StrictHostKeyChecking=no" \
        --include="*/" \
        --include="*.json" \
        --exclude="*" \
        $REMOTE_USER@$SERVER_IP:$REMOTE_DIR/Neuronova/data/live_temp/ \
        $LOCAL_DIR/Neuronova/data/live_temp/ > /dev/null 2>&1

    # Sync monthly CSV logs
    rsync -avz -e "ssh -i $KEY_PATH -o StrictHostKeyChecking=no" \
        --include="*/" \
        --include="*.csv" \
        --exclude="*" \
        $REMOTE_USER@$SERVER_IP:$REMOTE_DIR/Neuronova/logs/ \
        $LOCAL_DIR/Neuronova/logs/ > /dev/null 2>&1

    sleep 2
done
