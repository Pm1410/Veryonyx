# Neuronova Command Dashboard

## Launch
cd /home/prateek/Code/personal/Veryonyx
pip install -r dashboard/requirements.txt
uvicorn dashboard.server:app --host 127.0.0.1 --port 8000 --reload

Then open: http://localhost:8000

The dashboard connects to already-running bybit_paper_runner.py processes automatically.
Use the Control Panel to start new runners or trigger retraining.
