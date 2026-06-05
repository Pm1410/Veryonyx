#!/bin/bash
tmux kill-session -t telegram_bot 2>/dev/null
pkill -f "[t]elegram_bot.py" 2>/dev/null
tmux new-session -d -s telegram_bot '~/Veryonyx/.venv/bin/python ~/Veryonyx/Neuronova/execution/telegram_bot.py'
echo "Bot started in tmux session 'telegram_bot'."
