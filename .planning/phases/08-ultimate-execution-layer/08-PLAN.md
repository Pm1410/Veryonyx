# Phase 8: Ultimate Execution Layer - Plan

## Goal
Implement the final RL Agent and Dreamer Actor execution executive. This layer will ingest the Meta-King's predictive probabilities, the current market context, and the dynamic personal wealth state to make final, highly-optimized trading decisions (Buy, Sell, Hold) and scale position sizes via the Kelly Criterion.

## Objectives
1. **RL Agent (PPO)**: Implement a stable PPO policy capable of penalizing high-frequency fee drain and evaluating the holistic 16-feature observation state (Meta-King probabilities, current ATR, regime state, and wallet balance).
2. **Dreamer Actor EV Gate**: Ensure the Dreamer World Model imagines 15-step forward rollouts to test execution trajectories. Trades are only executed if the Imagined PnL clears the fee threshold.
3. **Kelly Sizing**: Dynamically calculate the precise order size (bounded at a 20-25% maximum cap) factoring in R:R ratios and conviction tiers.
4. **Action Space Mapping**: Lock down the 5-tier action space: HOLD, OPEN LONG, OPEN SHORT, CLOSE POSITION, and REDUCE POSITION SIZE by 50%.

## Verification
- Validate RL environment outputs penalize negative Expected Value (EV) trades appropriately.
- Ensure the Dreamer Actor rejects low-conviction Meta-King signals properly in simulation before live API connections are introduced.
