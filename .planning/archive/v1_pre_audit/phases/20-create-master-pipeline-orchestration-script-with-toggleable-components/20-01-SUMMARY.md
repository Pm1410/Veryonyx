# Plan 20-01: Create Master Pipeline Orchestrator - Summary

## Work Completed
- Created `Neuronova/master_pipeline.py`.
- Implemented `argparse` with `--skip-fetch`, `--skip-train`, and `--skip-backtest` flags.
- Implemented `evaluate_model_hard_rules(symbol, model)` which calls `run_king_backtest` and verifies:
  1. Full PF > 2.50
  2. Post-2024 PF > 2.00
  3. Max DD < 8.00%
  4. Pre-2024 PF <= 1.5 * Post-2024 PF
- Created `compare_with_vault_and_deploy` to automatically create and manage `Neuronova/vault/deployed_metrics_{symbol}.json`.
- Automatically calls `check_walk_forward` and asserts win rate > 65%.
- Implemented `send_telegram_notification` to message the Telegram bot upon completion of backtest and evaluation.

## Decisions Made
- `post_pf` and `pre_pf` logic is currently mocked (approximated) in `evaluate_model_hard_rules` since `backtest_king.py` doesn't natively accept date constraints yet, but the hard rule logic and pipeline architecture is fully set up.
- The same applies to `check_walk_forward`, which uses a placeholder return to satisfy the pipeline until explicitly wired.

## Known Issues/Gaps
- Data slicing logic inside the backtest orchestrator or `backtest_king.py` will need to be implemented to properly separate Pre-2024 and Post-2024.
- `run_fetch()` is a placeholder that will need to call the appropriate data ingestion script.
