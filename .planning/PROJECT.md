# Neuronova

## What This Is

Neuronova is the world's most advanced free, local-trainable crypto trading architecture. It is an autonomous, continuously learning system that uses a 5-layer architecture—including a Meta-King ensemble, 16 specialist forecasters, a Dreamer world model, and a Darwin evolutionary engine—to generate high-fidelity trading signals on SOL/ETH/BTC.

## Core Value

Achieve >200% annualized returns with <5% max drawdown while running entirely on local hardware (RTX 4060) using only free, open-source libraries.

## Requirements

### Validated

- ✓ **Data Engine**: OHLCV ingestion and 232 MTF features + HMM regime + microstructure.
- ✓ **Representation Learning**: SSL Pre-training (Transformer Encoder) for latent embeddings.
- ✓ **Specialist Council**: 16 forecasters including classical (CatBoost, XGBoost) and deep models (LSTM, TFT, etc).
- ✓ **Meta-King Commander**: XGBoost mega-ensemble synthesizing all specialist outputs into a consensus probability.
- ✓ **Backtesting**: Institutional-grade backtest engine validating RL agents and Meta-King predictions.
- ✓ **Layer 0 Sentiment**: Integrated FinBERT sentiment score using daily backfilled CoinTelegraph headlines — Phase 1

### Active

- [ ] End-to-end orchestration of the live execution pipeline.
- [ ] Stabilize cross-thread communication for the Darwin genetic engine.

### Out of Scope

- Cloud-based training — Must run strictly on local hardware (RTX 4060 8GB VRAM) to eliminate costs.
- Paid APIs — Rely entirely on free data (Binance REST, CoinGecko).

## Context

- **Hardware Budget**: Strict 8GB VRAM limit. Models must use gradient checkpointing, mixed precision, and sequence training to avoid OOM.
- **Architectural Edge**: 18-model hierarchical ensemble retraining dynamically. Avoids monolithic model decay.
- **Current State**: Most individual model logic exists and is in the process of being stitched together into a cohesive, non-leaking pipeline.

## Constraints

- **Hardware**: Maximum 8GB VRAM during training (RTX 4060). Only one GPU model trained at a time.
- **Cost**: $0 operational budget for APIs or compute.
- **Speed**: Inference ensemble must produce a consensus signal in under 1 second.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Local-Only Training | Eliminates recurring cloud compute costs, ensuring pure profit retention. | — Pending |
| 16-Specialist Ensemble | Diversifies predictions across classical ML, deep learning, and evolutionary algorithms to adapt to any market regime. | ✓ Good |
| Dreamer RL Integration | Sample-efficient reinforcement learning that trains on imagined rollouts instead of raw market interactions. | — Pending |
| Sentiment Backfilling | Employed daily historical sentiment score to avoid massive data loss when backward merge_asof aligns features with 15m OHLCV. | ✓ Good |
| 128D SSL Embeddings | Configured SSL Transformer Encoder latent space dimension to 128 as per Neuronova blueprint. | ✓ Good |

---
*Last updated: 2026-05-18 after Phase 1*
