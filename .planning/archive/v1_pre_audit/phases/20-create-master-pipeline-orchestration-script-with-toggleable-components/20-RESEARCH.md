# Phase 20: Create master pipeline orchestration script with toggleable components - Research

## Goal
Understand the technical requirements, files, and flow to create the master pipeline orchestration script. The script should be toggleable and automate data fetching, training, backtesting, walk-forward evaluation, comparison against a baseline (stored in `Neuronova/vault`), and deployment/notifications via a Telegram bot.

## Core Flow & Technical Details

1. **CLI Orchestration**
   - We need a script, preferably `master_pipeline.py` or a bash script. Given the complexity of the JSON parsing for vault baseline comparison, floating point math (PF > 2.50, Pre/Post 2024 PF ratios), and Telegram API calls, a Python script (`Neuronova/master_pipeline.py`) using `argparse` is the most robust approach.
   - **Toggles**: `--skip-fetch`, `--skip-train`, `--skip-backtest`.

2. **Fetching Data & Training**
   - Data fetching is typically a Python script or shell script. The script should run the equivalent commands for fetching and feature engineering.
   - Training is currently done via `Neuronova/run_all_models.sh`. This can be invoked as a subprocess.

3. **Backtesting & Evaluation (The Hard Rules)**
   - The script must evaluate the Meta-King (or target model) using `run_king_backtest` from `Neuronova.backtest.backtest_king`.
   - The script must slice the dataset or rely on existing mechanisms to calculate the **Full Cycle PF**, **Pre-2024 PF**, and **Post-2024 PF**. (Currently, `run_king_backtest` returns full cycle stats. We will need to write a wrapper or modify it to accept `start_date` and `end_date` to get the Pre/Post 2024 stats).
   - Metrics to track for deployment:
     - Full PF > 2.50
     - Post-2024 PF > 2.00
     - Max DD < 8.00%
     - Pre-2024 PF <= 1.5 * Post-2024 PF

4. **Walk-Forward Validation**
   - The script must automatically execute the walk-forward routine (currently in `Neuronova/fetch/experiment_veil_test1_walkforward.py` or a similar adaptation) for the symbol.
   - It needs to parse the output or call a function to verify that `Walk-forward profitable windows > 65%`.

5. **State Management & Vault**
   - The script must store the metrics of the successfully deployed model in a vault directory: `Neuronova/vault/deployed_metrics_{symbol}.json`.
   - Before redeploying, it loads the vault JSON. The newly generated model must strictly compare its metrics against the vault metrics. If the new model doesn't exceed the deployed baseline (e.g. better PF / lower DD), it shouldn't deploy.

6. **Notification System**
   - Use the Telegram Bot established in Phase 16.
   - The script will format a detailed message:
     - Cycle Steps Completed
     - Metrics comparison (New vs Previous)
     - Status: Deployed or Rejected
   - Send the message via HTTP request to the Telegram Bot API or via the existing bot interface.

## Required Implementation Steps

- **Step 1**: Create `Neuronova/master_pipeline.py` using `argparse`.
- **Step 2**: Implement the Python wrappers to slice data and call `run_king_backtest` for full cycle, pre-2024, and post-2024.
- **Step 3**: Implement a walk-forward evaluation function that returns the percentage of profitable windows.
- **Step 4**: Implement the logic to read/write `Neuronova/vault/deployed_metrics_{symbol}.json` and perform the hard rule comparisons.
- **Step 5**: Implement the Telegram notification function.

## Validation Architecture
- **Unit Tests**: Ensure the baseline comparison logic strictly adheres to the 1.5x rule, the 2.50 full cycle rule, and the DD < 8% rule.
- **Integration**: Run the pipeline with `--skip-fetch` and `--skip-train` to only test the backtest and deployment logic using existing trained models.
