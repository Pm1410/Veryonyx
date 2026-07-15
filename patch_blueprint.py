import re

with open("NEURONOVA_BLUEPRINT.md", "r") as f:
    content = f.read()

# Add missing backtest files
content = content.replace(
    "│   ├── run_all_wf.py                   ← Orchestrator for walk-forward routines\n",
    "│   ├── run_all_wf.py                   ← Orchestrator for walk-forward routines\n│   ├── find_and_run_optimal.py         ← Script to find and re-run optimal grids\n│   ├── generate_report.py              ← Sub-report generation\n│   └── optimize_tpsl.py                ← Optuna-based TP/SL optimization tool\n"
)

# Add utils directory
utils_block = """│
│   ├── utils/                              ← SHARED SYSTEM UTILITIES
│   │   ├── io_utils.py                     ← File saving and loading utilities
│   │   ├── logger.py                       ← Unified logging configuration
│   │   └── paper_trade_logger.py           ← Specific logging for paper trades
│"""
content = content.replace("│   ├── backtest/                           ← SIMULATION & OPTIMIZATION", utils_block + "\n│   ├── backtest/                           ← SIMULATION & OPTIMIZATION")

# Add evolutionary missing file
content = content.replace(
    "│   │   │   ├── train_darwin.py             ← Main evolutionary orchestrator\n",
    "│   │   │   ├── train_darwin.py             ← Main evolutionary orchestrator\n│   │   │   ├── evaluate_darwin_agent.py    ← Sub-routine to validate single agent\n"
)

# Add scratch tools
scratch_block = """│
│   ├── scratch_eval_avax.py                ← Temporary scratchpad for AVAX tests
│   └── scratch_evaluate_all.py             ← Scratch script for evaluating all models
│"""
content = content.replace("│   └── data/                               ← DATA STORAGE (Ignored in Git)", scratch_block + "\n│   └── data/                               ← DATA STORAGE (Ignored in Git)")


with open("NEURONOVA_BLUEPRINT.md", "w") as f:
    f.write(content)
print("Final mirroring patch applied.")
