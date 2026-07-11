# NEURONOVA MASTER BLUEPRINT
## The World's Most Advanced Free, Local-Trainable Crypto Trading Architecture
### Target: Surpass Institutional Hedge Funds on RTX 4060 (8GB VRAM)

---

> **THIS FILE IS THE SINGLE SOURCE OF TRUTH FOR THE ENTIRE NEURONOVA SYSTEM.**
> Every layer, every model, every training script, every data flow, and every architectural
> decision is documented here. Read this before touching any code.

---

## TABLE OF CONTENTS

1. [System Goals & Philosophy](#1-system-goals--philosophy)
2. [Hardware Budget & VRAM Management](#2-hardware-budget--vram-management)
3. [The 5-Layer Architecture Overview](#3-the-5-layer-architecture-overview)
4. [Layer 0 — Data Ingestion & Feature Engineering](#4-layer-0--data-ingestion--feature-engineering)
5. [Layer 1 — Representation Learning (SSL Pre-training)](#5-layer-1--representation-learning-ssl-pre-training)
6. [Layer 2 — The Specialist Council (16 Forecasters)](#6-layer-2--the-specialist-council-16-forecasters)
7. [Layer 3 — The Meta-King Commander](#7-layer-3--the-meta-king-commander)
8. [Layer 4 — The Trailing Exit Manager (Rule-Based)](#8-layer-4--the-trailing-exit-manager-rule-based)
9. [The Darwin Evolutionary Engine](#9-the-darwin-evolutionary-engine)
10. [Labeling Strategy (Triple-Barrier Method)](#10-labeling-strategy-triple-barrier-method)
11. [Training Order & Pipeline Orchestration](#11-training-order--pipeline-orchestration)
12. [Backtesting & Parameter Optimization](#12-backtesting--parameter-optimization)
13. [Profit-Boosting Upgrades (All Free & Local)](#13-profit-boosting-upgrades-all-free--local)
14. [Live Trading Architecture](#14-live-trading-architecture)
15. [Complete File Structure](#15-complete-file-structure)
16. [Implementation Roadmap](#16-implementation-roadmap)

---

## 1. SYSTEM GOALS & PHILOSOPHY

### The Core Goal
Build an autonomous, continuously learning crypto trading system that:
- Achieves **>200% annualized returns** on SOL/ETH/BTC with **<5% max drawdown**
- Runs **100% on local hardware** (RTX 4060, no cloud costs, no paid APIs)
- Uses only **free, open-source libraries** (PyTorch, XGBoost, Stable-Baselines3, HuggingFace)
- Beats hedge funds by exploiting **speed of adaptation** (they retrain monthly, we retrain hourly)

### Why This Architecture Beats Hedge Funds

| What Hedge Funds Do | What Neuronova Does |
|---|---|
| Single monolithic ML model | 18-model hierarchical ensemble |
| Retrain quarterly | Continuous online adaptation |
| Standard features (RSI, MACD) | 1,298 engineered features + deep latents |
| Human-tuned stop losses | RL-discovered dynamic position sizing |
| Static strategy | Self-evolving Darwin genetic algorithms |
| One market view | Multi-timeframe consensus (5m, 15m, 1h, 4h, 1d) |
| Ignore regime shifts | HMM regime-gated specialist routing |

### The Three Unfair Advantages
1. **Speed**: 18 models running in parallel produce a consensus signal in under 1 second
2. **Depth**: Deep learning latent embeddings capture hidden market "physics" no formula can express
3. **Adaptation**: Darwin evolutionary models continuously mutate toward profitable strategies

---

## 2. HARDWARE BUDGET & VRAM MANAGEMENT

### RTX 4060 Specs
- **VRAM**: 8 GB GDDR6
- **CUDA Cores**: 3,072
- **Tensor Cores**: 96 (4th Gen)
- **CPU**: Use system RAM for XGBoost/CatBoost/evolutionary models

### VRAM Allocation During Training

| Model | VRAM Usage | Training Device |
|---|---|---|
| SSL Transformer Encoder (pre-training) | ~2.5 GB | GPU |
| LSTM Specialist | ~1.2 GB | GPU |
| Temporal Fusion Transformer (TFT) | ~2.0 GB | GPU |
| Transformer + Neural ODE | ~1.8 GB | GPU |
| Dreamer World Model (RSSM) | ~1.5 GB | GPU |
| PPO RL Agent (MLP policy) | ~0.3 GB | GPU |
| **CatBoost / XGBoost / LGBM / NGBoost** | **0 GB** | **CPU** |
| **Darwin Evolutionary Agents** | **0 GB** | **CPU (multiprocess)** |
| **Meta-King (XGBoost GPU)** | **~0.5 GB** | **GPU (tree_method=gpu_hist)** |

### Critical Rules for 8GB VRAM
1. **Never train two GPU models simultaneously.** Train sequentially, one symbol at a time.
2. **Use batch_size=64 for all deep models** unless OOM — then drop to 32.
3. **Use gradient checkpointing** in TFT and Transformer to trade speed for memory.
4. **Use float16 (mixed precision)** with `torch.cuda.amp.autocast()` for all deep models.
5. **Call `torch.cuda.empty_cache()` and `gc.collect()`** between model training sessions.
6. **The Meta-King runs on CPU** during live inference (XGBoost is fast enough).

---

## 3. THE 5-LAYER ARCHITECTURE OVERVIEW

```
╔═══════════════════════════════════════════════════════════════════════╗
║                    NEURONOVA ALPHA-PRIME ARCHITECTURE                 ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                       ║
║  ┌─────────────────────────────────────────────────────────────────┐  ║
║  │  LAYER 0: DATA ENGINE                                           │  ║
║  │  OHLCV → 232 MTF Features + HMM Regime + Whale + Microstructure│  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 1: SSL PRE-TRAINING (Representation Learning)            │  ║
║  │  Transformer Encoder learns universal market "grammar"          │  ║
║  │  Outputs: 128-dim latent embeddings (used by all deep models)   │  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 2: SPECIALIST COUNCIL (16 Forecasters)                   │  ║
║  │                                                                 │  ║
║  │  Classical ML (CPU):  CatBoost | XGBoost | LGBM | NGBoost      │  ║
║  │  Deep Learning (GPU): LSTM | TFT | Transformer | NeuralODE     │  ║
║  │  SSL Deep (GPU):      SSL-Transformer-Adversarial               │  ║
║  │  Fusion (GPU):        FusionEncoder                             │  ║
║  │  Darwin Mutants (CPU):5 Elite Evolutionary Agents               │  ║
║  │  Dreamer (GPU):       World Model RSSM → latent future state    │  ║
║  │                                                                 │  ║
║  │  OUTPUT: Prob[Up/Neutral/Down] + 32-dim latents (all models)   │  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 3: THE META-KING COMMANDER                               │  ║
║  │  XGBoost mega-ensemble ingests ALL Layer 2 outputs              │  ║
║  │  1,000-1,300 features → Final consensus probability             │  ║
║  │  OUTPUT: [Prob_Up, Prob_Neutral, Prob_Down] + confidence score  │  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 4: TRAILING EXIT MANAGER (Rule-Based)                    │  ║
║  │  Replaces RL with deterministic, regime-aware exit logic        │  ║
║  │  ATR-scaled TP/SL + Peak PnL trailing + Time Stops              │  ║
║  │  OUTPUT: Trade execution & continuous position management       │  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 5: THE CONTROL DASHBOARD (React + FastAPI)               │  ║
║  │  Real-time visualization of Meta-King confidence, PnL, regimes, │  ║
║  │  and live model outputs. Complete system transparency.          │  ║
║  └─────────────────────────────────────────────────────────────────┘  ║
╚═══════════════════════════════════════════════════════════════════════╝
```

### Data Flow Summary
```
Raw OHLCV (Binance API)
    → feature_engineering.py         [232 MTF technical features]
    → train_regime_hmm.py            [3-state HMM regime label]
    → orderbook_microstructure.py    [volume imbalance, spread proxy]
    → whale_indicator.py             [large volume spike detection]
    → label_all_features.py          [Triple-barrier TP/SL labeling]
    → train_ssl_encoder.py           [128-dim pretrained embeddings]
    → [All 10 specialist models]     [prob vectors + 32-dim latents]
    → [5 Darwin elite agents]        [evolutionary fitness signals]
    → train_world_model.py           [Dreamer latent future state]
    → train_meta_model.py            [Meta-King final consensus]
    → full_architecture_backtest.py  [Execution via TrailingExitManager]
    → backtest_king.py               [Stress-test validation]
    → execute_trade.py               [Live Binance execution]
```

---

## 4. LAYER 0 — DATA INGESTION & FEATURE ENGINEERING

### 4.1 Raw Data Sources
All data is fetched **free** from Binance public REST API. No paid subscriptions needed.

```python
# fetch/fetch_binance.py
# Symbols:   BTCUSDT, ETHUSDT, SOLUSDT
# Interval:  15m (primary), 1h (MTF context), 4h (regime), 1d (macro)
# History:   5+ years (~200,000 candles per symbol on 15m)
# Storage:   data/{symbol}/{interval}/raw.parquet
```

### 4.2 The 232 Multi-Timeframe Feature Set
**Script**: `features/generate_232_mtf_features.py`

These are NOT just standard indicators. Each indicator is computed across **5 timeframes** (5m, 15m, 1h, 4h, 1d), creating temporal context that single-timeframe models completely miss.

**Feature Categories:**

| Category | Features | Count |
|---|---|---|
| Trend | EMA(9,21,55,200), DEMA, TEMA, HullMA, Kijun, Tenkan | 30 |
| Momentum | RSI(7,14,21), MACD(3 variants), Stoch, CCI, WilliamsR | 25 |
| Volatility | ATR(7,14,21), BB Width, Keltner, Std rolling windows | 20 |
| Volume | OBV, VWAP, Volume Z-score, CMF, MFI, Volume ratio | 20 |
| Structure | Pivot Highs/Lows, Swing %, Higher High/Lower Low flags | 15 |
| Microstructure | Bid-ask spread proxy, Volume imbalance, Tick direction | 10 |
| Regime | HMM state (0,1,2), regime transition probability | 6 |
| Temporal | Hour sin/cos, Day sin/cos, Week sin/cos (cyclical encoding) | 6 |
| Macro | BTC dominance proxy, cross-asset correlation features | 10 |
| MTF Ratios | Fast/Slow EMA ratio across timeframe pairs | 90 |

**Total raw engineered features before specialist predictions: ~232**

### 4.3 HMM Regime Detection
**Script**: `regime_shift/detect_market_regime.py`  
**Training**: `models/market_intelligence/train_regime_hmm.py`

A Hidden Markov Model with **3 hidden states** is trained on rolling 60-day windows:
- **State 0**: Low-volatility Crab / Consolidation (low ATR, low volume)
- **State 1**: Trending Bull / Bear (high directional momentum)
- **State 2**: High-volatility Explosive (crisis or pump events)

**Output added to Layer 0 features:**
```python
regime_state        # int: 0, 1, or 2
regime_prob_0       # float: probability of being in state 0
regime_prob_1       # float: probability of being in state 1
regime_prob_2       # float: probability of being in state 2
regime_transition   # float: probability of regime changing next candle
```

**Why this matters**: Different specialists excel in different regimes. The Meta-King uses the regime state to dynamically weight specialist predictions. During explosive regimes, the Darwin mutants and Dreamer world model get upweighted because they were trained on rare events.

### 4.4 Whale & Microstructure Features
**Script**: `features/whale_indicator.py` + `features/orderbook_microstructure.py`

```python
# Whale indicator: detects large volume anomalies
whale_volume_zscore    # Z-score of current volume vs 50-candle rolling std
whale_flag             # 1 if volume > 3-sigma above mean, else 0

# Microstructure: approximates order book from OHLCV
volume_imbalance       # (buy_vol - sell_vol) / total_vol (estimated from candle body)
spread_proxy           # (High - Low) / Close  (approximation of bid-ask spread)
tick_direction         # +1 if Close > Open, -1 if Close < Open, 0 if equal
```

### 4.5 FinBERT Sentiment Feature (FREE Upgrade)
**NEW COMPONENT** — Not yet built, but slots directly into Layer 0.

**Library**: `transformers` (HuggingFace) — completely free.  
**Model**: `ProsusAI/finbert` (~400MB, fits in 2GB VRAM)

```python
# features/sentiment_fetcher.py  (NEW FILE TO BUILD)
from transformers import pipeline
import requests

sentiment_pipe = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=0)

def get_crypto_sentiment():
    # Free sources: CoinGecko news API, Reddit RSS, CryptoCompare news
    headlines = fetch_free_news_headlines()  # returns list of strings
    results = sentiment_pipe(headlines[:10]) # process top 10 headlines
    
    scores = {"positive": 0, "negative": 0, "neutral": 0}
    for r in results:
        scores[r["label"].lower()] += r["score"]
    
    # Output: single float from -1.0 (extreme fear) to +1.0 (extreme greed)
    sentiment_score = (scores["positive"] - scores["negative"]) / len(results)
    return sentiment_score  # this gets added as a feature in Layer 0
```

**VRAM**: ~1.5 GB peak during inference, released immediately after.  
**Update frequency**: Every 15 minutes (matches candle close).  
**Free news sources**: CoinGecko `/news` endpoint, Reddit `r/CryptoCurrency` RSS feed.

---

## 5. LAYER 1 — REPRESENTATION LEARNING (SSL PRE-TRAINING)

### 5.1 What Is SSL Pre-Training and Why Does It Matter?

Standard supervised models (CatBoost, LSTM) learn directly from labeled data: "given these features, predict Up/Down/Neutral."

**Self-Supervised Learning (SSL)** is different. The SSL encoder learns the **universal structure of market time-series** without any labels. It learns questions like:
- "What does a typical squeeze-breakout look like in abstract feature space?"
- "How does a volatility explosion differ from a trend continuation at the geometric level?"

After pre-training, every deep model in Layer 2 uses this encoder as its **backbone**, instead of learning from scratch. This dramatically reduces required training data and improves generalization.

### 5.2 The SSL Encoder Architecture
**Script**: `models/representation_learning/train_ssl_encoder.py`  
**Architecture**: Masked Autoencoder (MAE) variant for time-series

```
Input: sequence of 64 candles × 232 features
    → Linear projection to d_model=128
    → 4-layer Transformer encoder (8 heads, d_ff=512)
    → [MASK] 40% of timestep tokens randomly
    → Decoder reconstructs masked tokens
    → Loss: MSE reconstruction + contrastive loss

Output: 128-dimensional latent embedding per timestep
```

**Contrastive SSL Training:**
- Two augmented views of the same 64-candle window are created (random noise + time warping)
- The encoder is trained to pull the two views' representations together in latent space
- While pushing representations of different windows apart
- This forces the encoder to capture only **market-relevant structure**, not surface noise

**VRAM Usage**: ~2.5 GB at batch_size=64  
**Training time**: ~4 hours on RTX 4060 for 200K candles  
**Output stored at**: `data/processed/{symbol}/15m/ssl_embeddings.parquet`

### 5.3 Adversarial Noise Injection During SSL Pre-Training
**Script**: `models/safety_validation/adversarial_wrapper.py`

During SSL pre-training, we wrap the data loader with an adversarial noise injector:

```python
# During each training batch:
noise_std = random.uniform(0.001, 0.005)  # 0.1% to 0.5% Gaussian noise
augmented_candles = candles + torch.randn_like(candles) * noise_std

# Random time-warping: stretch/compress time axis by ±10%
warp_factor = random.uniform(0.9, 1.1)
augmented_candles = interpolate(augmented_candles, scale=warp_factor)
```

**Why this matters**: The SSL encoder becomes immune to:
- Market manipulation (wash trading adds fake volume noise)
- Spoofing (fake order book walls that disappear)
- Data feed glitches (momentary price spikes)

---

## 6. LAYER 2 — THE SPECIALIST COUNCIL (16 Forecasters)

### Philosophy
Each specialist is an independent "analyst" with a different mathematical worldview. No single specialist knows what the others predict. The Meta-King (Layer 3) is the only model that sees all their outputs simultaneously.

**Every specialist outputs the same standardized interface:**
```python
{
  "prob_up":       float,      # probability of >TP% move up
  "prob_neutral":  float,      # probability of staying flat
  "prob_down":     float,      # probability of >SL% move down
  "latent":        np.array,   # 32-dim internal representation
  "confidence":    float,      # max(prob_up, prob_down) — conviction score
  "shap_top1":     str,        # name of top SHAP feature (classical models only)
  "shap_top1_val": float,      # SHAP value of top feature
}
```

### 6.1 Classical ML Specialists (CPU-Trained)

#### CatBoost Specialist
**Script**: `models/classical_ml/train_catboost.py`  
**Why CatBoost**: Handles categorical features natively. Extremely resistant to overfitting with default regularization. Best single-model baseline on tabular financial data.

```python
# Key hyperparameters (Optuna-tuned):
params = {
    "iterations": 2000,           # max boosting rounds
    "learning_rate": 0.03,        # found by Optuna
    "depth": 6,                   # max tree depth
    "l2_leaf_reg": 3.0,           # L2 regularization
    "loss_function": "MultiClass", # 3-class output
    "task_type": "CPU",           # pure CPU
    "custom_metric": "AUC:type=Mu"# maximize AUC for all 3 classes
}
# Training: 5-fold time-series cross-validation (no shuffle)
# OOF predictions saved to: data/processed/{symbol}/15m/soft_preds/catboost_oof.parquet
```

#### XGBoost Specialist
**Script**: `models/classical_ml/train_xgb.py`  
**Why XGBoost**: Best GPU-accelerated gradient boosting. SHAP values are native and exact.

```python
params = {
    "tree_method": "gpu_hist",    # GPU acceleration for training
    "objective": "multi:softprob",
    "num_class": 3,
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,       # prevents overfitting on rare events
    "n_estimators": 1500
}
```

#### LightGBM Specialist
**Script**: `models/classical_ml/train_lgbm.py`  
**Why LGBM**: Fastest classical ML model. Ideal for rapid iteration and online learning experiments. Uses leaf-wise growth (vs. level-wise XGBoost) which captures asymmetric patterns.

#### NGBoost Specialist
**Script**: `models/classical_ml/train_ngboost.py`  
**Why NGBoost**: Unlike all other gradient boosters, NGBoost outputs **full probability distributions** (not point predictions). It quantifies uncertainty. If NGBoost says "I'm 70% confident but with high variance," the Meta-King learns to down-weight it in volatile regimes.

#### TabNet Specialist
**Script**: `models/classical_ml/train_tabnet.py`  
**Why TabNet**: Neural attention-based tabular model. It learns to **select only the most relevant features** at each decision step using learned sparse attention masks. Captures non-linear interactions that tree models miss.

### 6.2 Deep Learning Specialists (GPU-Trained)

#### LSTM Specialist
**Script**: `models/predictive_models/train_lstm.py`  
**Architecture**: 3-layer bidirectional LSTM with self-attention readout

```
Input:  sequence of 128 timesteps × 232 features
→ Linear projection: 232 → 256
→ BiLSTM layer 1: hidden=256 (×2 directions = 512)  
→ BiLSTM layer 2: hidden=128
→ BiLSTM layer 3: hidden=64
→ Multi-head self-attention: 4 heads (selects relevant timesteps)
→ Linear readout: 64 → 32 (latent embedding)
→ Classification head: 32 → 3 (softmax probabilities)

Training: Mixed precision (float16), batch_size=64, AdamW, CosineAnnealingLR
VRAM:    ~1.2 GB
```

#### TFT (Temporal Fusion Transformer) Specialist
**Script**: `models/predictive_models/train_tft.py`  
**Why TFT**: The most sophisticated time-series forecasting architecture. It combines:
- Variable Selection Networks (learns which of the 232 features matter each timestep)
- LSTM sequence encoder
- Multi-head attention for long-range dependencies
- Gating layers to suppress irrelevant information

```
VRAM:    ~2.0 GB (use gradient checkpointing)
Sequence length: 96 timesteps (24 hours of 15m context)
```

#### Transformer + NeuralODE Specialist
**Script**: `models/predictive_models/train_neuralode_transformer.py`  
**Why NeuralODE**: A standard Transformer processes discrete timesteps. NeuralODE extends this by modeling the market as a **continuous dynamical system** — it can handle irregular timestamps and naturally captures smooth market drift between candles.

```
Architecture:
Input → Transformer encoder (4 layers, 8 heads)
→ latent state h(t)
→ ODE solver (dopri5 adaptive): dh/dt = f(h, t; θ)
→ Latent at t+15min → classification head
```

#### SSL-Adversarial Transformer Specialist
**Script**: Uses pretrained SSL encoder from Layer 1 as backbone  

This is your most powerful specialist. It loads the pretrained SSL encoder (which already understands market structure), then fine-tunes it on labeled data with adversarial augmentation. Because the backbone was pretrained on millions of unlabeled candles, it generalizes far better than any specialist trained from scratch.

```
Pretrained SSL Encoder (frozen for first 5 epochs) 
→ Fine-tune with labeled data
→ Adversarial noise injection during fine-tuning
→ Classification head: 128 → 64 → 3
VRAM: ~1.8 GB
```

#### FusionEncoder Specialist
**Script**: `models/predictive_models/train_fusionencoder.py`  
**Why**: Combines OHLCV time-series AND tabular features simultaneously using two separate encoding paths that are cross-attended.

```
Path A (temporal): OHLCV sequence → 1D CNN → LSTM → 64-dim
Path B (tabular):  All 232 features → MLP → 64-dim
→ Cross-attention between Path A and Path B
→ Concatenate → 128-dim fusion latent → classification head
```

### 6.3 Darwin Evolutionary Specialists (CPU Multiprocess)

**Full details in Section 9. Summary:**

5 elite Darwin agents survive the genetic algorithm and serve as specialists. Each is a small neural network (MLP or LSTM) whose architecture, learning rate, and reward function were discovered by evolution — not human design.

```
darwin_000001: Momentum specialist (high beta environments)
darwin_000003: Mean-reversion specialist (crab markets)
darwin_000004: Volatility breakout specialist
darwin_000005: Micro-structure specialist (volume-driven)
darwin_000011: Regime-aware specialist (adapts strategy to HMM state)
```

Each Darwin agent outputs: `[prob_up, prob_neutral, prob_down]` + fitness score

### 6.4 Dreamer World Model (GPU)

**Full details in Section 8. Summary:**

The Dreamer World Model (RSSM — Recurrent State Space Model) outputs:
```python
dreamer_latent_mean[0..15]    # 16 floats: deterministic future state
dreamer_latent_std[0..15]     # 16 floats: uncertainty of future state
dreamer_reward_pred           # float: predicted PnL of best action in imagination
dreamer_continuation_prob     # float: probability the current trend continues
```

### 6.5 Out-of-Fold (OOF) Prediction Strategy
**Critical**: All specialist predictions fed to the Meta-King MUST be OOF (Out-of-Fold).

**What OOF means**: When training a specialist on 200,000 candles using 5-fold cross-validation:
- Fold 1: Train on candles 40K-200K, predict on candles 0-40K → save predictions
- Fold 2: Train on candles 0-40K + 80K-200K, predict on 40K-80K → save predictions
- ...and so on until every candle has a prediction made by a model that NEVER saw it

This prevents **data leakage**: the Meta-King only ever sees predictions made on data the specialists hadn't seen during training.

**OOF files stored at**: `data/processed/{symbol}/15m/soft_preds/{model}_oof.parquet`

---

## 7. LAYER 3 — THE META-KING COMMANDER

### 7.1 What the Meta-King Does
The Meta-King is the brain of the entire system. It receives the outputs of all 16 specialists and synthesizes them into a single, ultra-high-fidelity market forecast. It answers the question: **"Given that all my specialists have made their predictions, what is the REAL probability of this market moving up?"**

It is trained as a standard 3-class XGBoost classifier, but its power comes entirely from the richness of its 1,000–1,300 input features — all derived from specialist predictions.

### 7.2 Meta-King Feature Matrix Construction
**Script**: `models/train_meta_model.py`

For each candle at timestamp T, the Meta-King's feature row is constructed by concatenating:

```
FROM EACH OF 10 SUBMODELS (× 10 = major block):
  {model}_prob_up          float
  {model}_prob_neutral     float
  {model}_prob_down        float
  {model}_confidence       float   (= max(prob_up, prob_down))
  {model}_latent_0..31     float×32  (32-dim latent embedding)
  {model}_shap_top1_feat   str → one-hot encoded (categorical)
  {model}_shap_top1_val    float

FROM 5 DARWIN ELITE AGENTS (× 5):
  darwin_{id}_prob_up      float
  darwin_{id}_prob_neutral float
  darwin_{id}_prob_down    float
  darwin_{id}_fitness      float   (evolutionary fitness score)

FROM DREAMER WORLD MODEL:
  dreamer_latent_mean_0..15  float×16
  dreamer_latent_std_0..15   float×16
  dreamer_reward_pred        float
  dreamer_continuation_prob  float

FROM LAYER 0 (regime + microstructure):
  regime_state               int (0,1,2)
  regime_prob_0/1/2          float×3
  whale_flag                 float
  volume_imbalance           float
  sentiment_score            float   (FinBERT, when available)

TEMPORAL CONTEXT:
  hour_sin, hour_cos         float×2
  day_sin, day_cos           float×2
  atr_14_15m                 float
  bb_width_15m               float
  volatility_regime          float
```

**Total features: ~1,100–1,300 depending on specialist availability**

### 7.3 Meta-King Training Protocol
```python
# Hyperparameter search: Optuna, 20 trials, GPU-accelerated
study = optuna.create_study(direction="maximize", sampler=TPESampler())

def objective(trial):
    params = {
        "tree_method": "gpu_hist",
        "objective": "multi:softprob",
        "num_class": 3,
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "eta": trial.suggest_float("eta", 0.01, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 50),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
    }
    # 5-fold purged cross-validation (no shuffle, gap=24 candles)
    return cross_val_log_loss(params, X_train, y_train)

# Final model trained on 100% of data with best params
# Saved to: models/trained/meta_king_{symbol}_15m.joblib
```

### 7.4 SHAP-Based Feature Pruning (Post-Training)
After training, prune dead-weight features:
```python
import shap
explainer = shap.TreeExplainer(meta_king_model)
shap_values = explainer.shap_values(X_val)
feature_importance = np.abs(shap_values).mean(axis=(0,1))

# Drop bottom 30% of features (near-zero SHAP importance)
keep_mask = feature_importance > np.percentile(feature_importance, 30)
X_pruned = X_train[:, keep_mask]
# Retrain on pruned features → faster inference, less overfitting
```

### 7.5 Meta-King Output
```python
meta_prob_up       # float: 0.0 – 1.0
meta_prob_neutral  # float: 0.0 – 1.0
meta_prob_down     # float: 0.0 – 1.0
confidence         # float: max(meta_prob_up, meta_prob_down)
signal             # int: +1 (up), 0 (neutral), -1 (down)
```

**Confidence threshold for trading**: Only take trades when `confidence >= 0.60`. This is the single most important parameter for profitability — it filters out the 40% of signals that are coin-flips, reducing fee drag by 60%.

---

## 8. LAYER 4 — THE TRAILING EXIT MANAGER (RULE-BASED)

### 8.1 The "Honest Architecture" Paradigm Shift
Historically, Layer 4 used a Deep Reinforcement Learning (PPO) agent and Dreamer World Model to execute trades. However, extensive walk-forward backtesting proved that RL execution was a bottleneck: it was sample-inefficient, prone to catastrophic forgetting, and diluted the raw edge of the Meta-King.

We have transitioned to the **Honest Architecture for Max Profit**, deprecating RL entirely. The Meta-King directly dictates the entry direction and confidence. Execution and position management are handled by a deterministic, rule-based `TrailingExitManager`.

### 8.2 The Execution Flow
1. **The Meta-King Forecast**: Output is `prob_up` and `prob_down`.
2. **Confidence Gate**: A trade is only considered if `max(prob_up, prob_down) >= REGIME_THRESHOLDS[latent_regime]` (typically ~0.65 to 0.72).
3. **Dynamic TP/SL Targets**: Baseline ATR multipliers are assigned based on the HMM regime.
4. **R:R Gate**: Trade is only executed if the structure-adjusted Reward-to-Risk ratio is >= 2.0.

### 8.3 Regime-Aware TP/SL Multipliers
**Script**: `backtest_trailing_manager.py`

| Regime (HMM) | Market State | SL Multiplier | TP Multiplier | Logic |
|---|---|---|---|---|
| 0 | Crab (Consolidation) | 1.2x ATR | 2.8x ATR | Tight stops, modest targets |
| 1 | Trending | 1.5x ATR | 3.5x ATR | Wider stops, let winners run |
| 2 | Explosive (Fat Tails) | 2.0x ATR | 4.5x ATR | Widest stops to survive volatility |

### 8.4 The Restructured Trailing Logic
The `TrailingExitManager` continuously monitors the position and handles hard/soft exits to maximize alpha extraction without strangling winners prematurely.

```python
# Hard Exits (Guaranteed limits)
if pnl >= self.tp: return "CLOSE", "take_profit"
if pnl <= -self.sl: return "CLOSE", "stop_loss"

# Soft Exits (Dynamic management)
# 1. Trailing Stop Activation: Only trail after 50% of the TP target is reached.
trailing_activation_threshold = self.tp * 0.50

# 2. Trail Floor: Trail at 40% of the peak PnL, giving the trade 60% room to breathe.
trail_floor = self.peak_pnl * 0.40
if pnl < trail_floor: return "CLOSE", "trailing_stop"

# 3. Time Stop: Close trades that haven't hit targets after 32 hours.
if hours > 32 and abs(pnl) < self.sl * 0.3: return "CLOSE", "time_stop"

# 4. Regime Flip: Close if market structure fundamentally changes (and we can secure half SL).
if regime_now != entry_regime and pnl > self.sl * 0.5: return "CLOSE", "regime_flip"
```

### 8.5 Kelly Criterion Position Sizing
We size positions using a Kelly formula bounded by transition probabilities to protect capital during regime shifts.

```python
def kelly_position_size(confidence, rr, capital, max_kelly):
    if rr <= 0: return 0
    p_win = confidence
    p_loss = 1 - p_win
    kelly = (p_win * rr - p_loss) / rr
    # Max allocation is 10% if high regime transition probability, else 20%
    return capital * min(max(kelly, 0.05), max_kelly)
```

---

## 9. THE DARWIN EVOLUTIONARY ENGINE

### 9.1 What Darwin Does
The Darwin engine runs a **genetic algorithm** over a population of trading agents. Every generation:
1. Agents are evaluated on recent market data (fitness = Sharpe ratio)
2. Top 20% survive ("elites")
3. Bottom 80% are killed
4. New agents are created by mutating and crossbreeding elites
5. Repeat for N generations

Over hundreds of generations, the population converges toward agents that are **biologically optimized** for the current market regime — capturing patterns that no human-designed model would ever find.

### 9.2 Darwin Population Architecture
**Scripts**: `models/evolutionary/`

```python
# population_manager.py: manages the population
# darwin_loop.py: runs generations
# fitness_evaluator.py: computes Sharpe/Calmar per agent
# evolution_strategies.py: mutation, crossbreeding operators
# seed_agent_generator.py: creates initial random population

# Each agent is a dict:
agent = {
    "id": "dreamer_000042",
    "architecture": "LSTM",        # LSTM, MLP, or GRU
    "hidden_size": 64,             # mutated each generation
    "num_layers": 2,               # mutated
    "dropout": 0.15,               # mutated
    "learning_rate": 0.003,        # mutated
    "lookback": 32,                # sequence length, mutated
    "reward_fn": "sharpe",         # sharpe, calmar, or custom
    "fitness": 2.34,               # Sharpe ratio on validation set
    "generation": 12,              # how many generations survived
    "weights_path": "elite_agents/dreamer_000042/weights.pt"
}
```

### 9.3 Mutation Operators
```python
# evolution_strategies.py
def mutate(agent, mutation_rate=0.1):
    child = deepcopy(agent)
    
    if random() < mutation_rate:
        child["hidden_size"] = choice([32, 64, 128, 256])
    if random() < mutation_rate:
        child["learning_rate"] *= uniform(0.5, 2.0)  # log-scale mutation
    if random() < mutation_rate:
        child["lookback"] = choice([16, 32, 64, 96, 128])
    if random() < mutation_rate:
        child["dropout"] = uniform(0.0, 0.5)
    
    return child

def crossbreed(parent_a, parent_b):
    child = {}
    for key in parent_a:
        # 50% chance of inheriting from each parent
        child[key] = parent_a[key] if random() < 0.5 else parent_b[key]
    return child
```

### 9.4 Fitness Evaluation
```python
# fitness_evaluator.py
def evaluate_fitness(agent, market_data, validation_window=5000):
    # Train agent on recent 30K candles
    model = load_agent(agent)
    model.fit(market_data[-30000:-validation_window])
    
    # Evaluate on last 5K candles (unseen)
    predictions = model.predict(market_data[-validation_window:])
    
    # Compute Sharpe ratio of simulated trades
    pnl_series = simulate_trades(predictions, market_data[-validation_window:])
    sharpe = pnl_series.mean() / (pnl_series.std() + 1e-8) * sqrt(252*96)
    
    return sharpe  # fitness score

# Runs on CPU with multiprocessing (10 agents in parallel)
# Each agent evaluation: ~2 minutes on CPU
# Full generation of 50 agents: ~10 minutes with 10 CPU cores
```

### 9.5 Elite Agent Registry
```python
# model_registry.json: tracks all surviving elites
{
  "elites": [
    {"id": "dreamer_000001", "fitness": 3.21, "specialization": "bull_trend"},
    {"id": "dreamer_000003", "fitness": 2.87, "specialization": "mean_reversion"},
    {"id": "dreamer_000004", "fitness": 3.05, "specialization": "breakout"},
    {"id": "dreamer_000005", "fitness": 2.45, "specialization": "microstructure"},
    {"id": "dreamer_000011", "fitness": 3.67, "specialization": "regime_aware"}
  ],
  "graveyard": [...],   # dead agents kept for analysis
  "generation": 14,
  "last_run": "2025-08-11"
}
```

---

## 10. LABELING STRATEGY (TRIPLE-BARRIER METHOD)

### 10.1 Why Triple-Barrier Labeling
Standard labeling ("if price is higher after N candles → label=UP") is biased and leaky. The Triple-Barrier method is the **industry-standard** labeling technique from Marcos Lopez de Prado's "Advances in Financial Machine Learning."

### 10.2 The Three Barriers
```
         ┌──────────── Take Profit (TP) barrier: +1.5% above entry ─────┐
         │                                                                │
 Entry → │ ────────────────────────────────────────────────────────── →  │ Time barrier
         │                                                                │ (120 candles = 30h)
         └──────────── Stop Loss (SL) barrier: -0.5% below entry ──────┘

Label = +1 (UP)   if TP barrier is hit first
Label = -1 (DOWN) if SL barrier is hit first
Label =  0 (FLAT) if Time barrier is hit first (neither TP nor SL touched)
```

### 10.3 Label Generation
**Script**: `labeling/label_all_features.py`

```python
# Key parameters (match backtest parameters exactly):
TAKE_PROFIT = 0.015   # 1.5% — triggers UP label
STOP_LOSS   = 0.005   # 0.5% — triggers DOWN label
HOLD_PERIOD = 120     # 120 candles = 30 hours on 15m

# Uses intrabar high/low to detect barrier touches
# (same logic as backtest engine — no leakage between labeling and simulation)
```

### 10.4 Class Balance
On a typical 200K candle dataset: ~40% UP, ~35% DOWN, ~25% FLAT
This slight class imbalance is handled during training via `scale_pos_weight` in XGBoost or `class_weight="balanced"` in sklearn-compatible models.

---

## 11. TRAINING ORDER & PIPELINE ORCHESTRATION

### 11.1 The Mandatory Training Sequence
**Script**: `models/train_all_models.py`

This is the **exact order** models must be trained. Dependencies are strict — violating this order causes data leakage.

```
STEP 1:  Fetch raw OHLCV data for all symbols
          → fetch/fetch_binance.py

STEP 2:  Generate 232 MTF features + HMM regime labels
          → features/generate_232_mtf_features.py
          → regime_shift/detect_market_regime.py

STEP 3:  Generate Triple-Barrier labels
          → labeling/label_all_features.py
          → OUTPUT: data/processed/{symbol}/15m/labeled.parquet

STEP 4:  SSL Pre-training (GPU, ~4h per symbol)
          → models/representation_learning/train_ssl_encoder.py
          → OUTPUT: models/trained/ssl_encoder_{symbol}.pt

STEP 5:  Train Classical ML Specialists (CPU, parallel)
          → CatBoost, XGBoost, LGBM, NGBoost, TabNet
          → OUTPUT: soft_preds/{model}_oof.parquet

STEP 6:  Train Deep Learning Specialists (GPU, sequential)
          → LSTM → TFT → Transformer+NeuralODE → SSL-Adv → FusionEncoder
          → OUTPUT: soft_preds/{model}_oof.parquet

STEP 7:  Train Dreamer World Model (GPU, ~3h)
          → models/dreamer/train_world_model.py
          → OUTPUT: soft_preds/dreamer_oof.parquet

STEP 8:  Run Darwin Evolution (CPU, overnight or 2-3h)
          → models/evolutionary/run_darwin_cycle.py
          → OUTPUT: elite_agents/ + soft_preds/darwin_{id}_oof.parquet

STEP 9:  Train Meta-King (GPU, ~30min with Optuna)
          → models/train_meta_model.py
          → OUTPUT: models/trained/meta_king_{symbol}_15m.joblib
                    soft_preds/king_meta_oof.parquet

STEP 10: Train PPO RL Agent (GPU, ~2h)
          → models/reinforcement_learning/train_rl_agent.py
          → INPUT: Meta-King OOF predictions + account simulator
          → OUTPUT: models/trained/ppo_agent_{symbol}.zip

STEP 11: Backtest validation
          → backtest/backtest_king.py
          → backtest/sweep_king.py (SL/TP optimization)

STEP 12: Deploy to live trading
          → execution/execute_trade.py
```

### 11.2 Full Retraining Schedule (Recommended)
| Component | Retrain Frequency | Reason |
|---|---|---|
| SSL Encoder | Monthly | Market structure evolves slowly |
| Classical ML Specialists | Weekly | Regime drift, new patterns |
| Deep Learning Specialists | Weekly | Same as above |
| Dreamer World Model | Weekly | World model needs fresh data |
| Darwin Evolution | Continuous (background) | Evolving 24/7 improves fitness |
| Meta-King | Daily | Aggregates specialist updates quickly |
| PPO RL Agent | Daily | Adapts to fee/volatility changes |

---

## 12. BACKTESTING & PARAMETER OPTIMIZATION

### 12.1 The Backtest Engine Philosophy
**Script**: `backtest/backtest_king.py`

Neuronova's backtest engine is **institutional-grade stress testing**, not a toy simulator. It models every real-world cost and obstacle a live bot faces:

| Cost Component | How Modeled |
|---|---|
| Taker Fee | 0.075% per side (Binance VIP0) |
| Bid-Ask Spread | 0.02% half-cost baked into entry price |
| Slippage | `0.0002 + ATR% × 0.10 + vol × 0.02` (volatility-scaled) |
| Funding Rate | 0.0001% every 8 hours (32 candles) regardless of direction |
| Short Borrow | Additional `BORROW_RATE_PER_CANDLE` for shorts |
| Intrabar Wicks | Uses High/Low to detect SL/TP hits within candle (not just Close) |
| Circuit Breaker | After 5 consecutive SL hits → 24-candle trading pause |

### 12.2 Kelly Position Sizing in Backtest
```python
# Position size is dynamically scaled by Meta-King confidence:
if confidence >= 0.80:
    size_multiplier = 1.0   # full Kelly position
elif confidence >= 0.70:
    size_multiplier = 0.75  # 75% Kelly
elif confidence >= 0.60:
    size_multiplier = 0.50  # 50% Kelly
else:
    size_multiplier = 0.0   # skip trade entirely
```

### 12.3 SL/TP Parameter Sweep
**Script**: `backtest/sweep_king.py`

Before live deployment, run a grid search over SL/TP multipliers to find the optimal risk-reward ratio per symbol:

```bash
python3 backtest/sweep_king.py \
    --symbols SOLUSDT ETHUSDT BTCUSDT \
    --use-dynamic \
    --tp-list 1.5 2.0 2.5 3.0 \
    --sl-list 3.0 4.0 5.0

# Best found parameters (from sweep on current Meta-King):
# SOLUSDT: TP_mult=3.0x, SL_mult=4.0x → +67,271% return, Sharpe=108.5
# ETHUSDT: TP_mult=3.0x, SL_mult=5.0x → +7.4% return,   Sharpe=5.92
# BTCUSDT: TP_mult=2.5x, SL_mult=5.0x → +1.7% return,   Sharpe=1.91
```

### 12.4 Optimal Configs Auto-Saved
```python
# sweep_king.py automatically saves best params per symbol:
# config/optimal_sl_tp_SOLUSDT.json
{
    "symbol": "SOLUSDT",
    "tp_mult": 3.0,
    "sl_mult": 4.0,
    "confidence_min": 0.60,
    "use_dynamic": true,
    "best_sharpe": 108.50,
    "best_return_pct": 67271.31
}
```

---

## 13. PROFIT-BOOSTING UPGRADES (ALL FREE & LOCAL)

### 13.1 Multi-Timeframe Consensus Filter (MTF)
**Status**: Partially implemented in `features/multi_timeframe_features.py`  
**Boost potential**: +15-20% win rate improvement

**How it works**: Before the RL agent executes, it checks if the 1h and 4h timeframe Meta-King forecasts agree with the 15m signal.

```python
# Only trade when ALL timeframes agree:
if (meta_15m_signal == "UP" and
    meta_1h_signal  == "UP" and
    meta_4h_signal  == "UP"):
    execute_trade()  # triple-confirmed signal
else:
    hold()           # conflicting timeframes → too risky
```

**Why**: The 15m chart is noisy. When the 1h and 4h charts independently agree, the probability of a true trend is dramatically higher. This filters out the majority of false positives.

### 13.2 Regime-Gated Specialist Routing
**Status**: Architecture exists (`regime_shift/regime_aware_routing.py`)  
**Boost potential**: +10-15% Sharpe improvement

**How it works**: Different specialists outperform in different HMM regimes. Instead of always giving all specialists equal weight, route signals differently based on current regime:

```python
# regime_shift/regime_aware_routing.py
if regime_state == 0:  # Crab/Low-vol
    # Upweight mean-reversion specialists
    weights = {"catboost": 0.25, "lgbm": 0.25, "darwin_003": 0.30, ...}

elif regime_state == 1:  # Trending
    # Upweight momentum specialists
    weights = {"lstm": 0.20, "tft": 0.25, "darwin_001": 0.30, ...}

elif regime_state == 2:  # Explosive/Crisis
    # Upweight volatility specialists + Dreamer
    weights = {"dreamer": 0.35, "neuralode": 0.25, "darwin_004": 0.20, ...}

# Apply weights to Meta-King's input feature matrix
X_weighted = X * regime_weights_vector
```

### 13.3 Adversarial Self-Play Training
**Status**: Framework exists (`self_play/self_play_arena.py`)  
**Boost potential**: +20-30% robustness in unseen markets

**How it works**: Train a second "adversarial market simulator" that tries to fool your RL agent. The adversarial environment generates the hardest, most confusing market conditions it can, while the RL agent tries to stay profitable.

```python
# self_play/self_play_arena.py
# Round N:
#   Adversary generates synthetic market scenarios
#   RL agent trades on them → computes reward
#   Adversary updates: maximize difficulty (min agent reward)
#   RL agent updates: maximize profitability

# Result: RL agent becomes robust against market manipulation,
#         flash crashes, and black swan events it was never trained on
```

### 13.4 Continuous Online Learning (Incremental Updates)
**Status**: Framework exists (`continuos_learning.py`)  
**Boost potential**: Never-stale models — critical for live trading

**How it works**: Instead of full retraining, update model weights incrementally as new candles arrive:

```python
# For XGBoost/CatBoost: use warm_start + new data window
model = load_model("meta_king_latest.joblib")
new_data = fetch_latest_1000_candles()
model.fit(new_data, xgb_model=model)  # incremental update

# For PyTorch models: fine-tune on last 5K candles with low learning rate
optimizer = Adam(model.parameters(), lr=1e-5)  # tiny LR for incremental
for batch in DataLoader(recent_data, batch_size=32):
    loss = criterion(model(batch), labels)
    loss.backward()
    optimizer.step()
```

### 13.5 Monte Carlo Dropout Uncertainty Quantification
**Boost potential**: Filter out uncertain predictions before execution

**How it works**: At inference time, run each deep model **20 times** with dropout enabled (not just during training). The variance across 20 runs quantifies how uncertain the model is.

```python
# Enable dropout at inference time:
model.train()  # keeps dropout active
predictions = [model(X) for _ in range(20)]  # 20 stochastic forward passes
mean_pred = torch.stack(predictions).mean(0)
uncertainty = torch.stack(predictions).std(0)

# Only trade when uncertainty is low:
if uncertainty.max() < 0.15:  # model is confident
    execute_trade(mean_pred)
else:
    skip()  # model is confused → skip this candle
```

**VRAM impact**: Zero extra VRAM. Just run inference in `model.train()` mode.

### 13.6 Federated Learning Across Symbols
**Status**: Framework exists (`federated/`)  
**Boost potential**: Shared knowledge → all symbols benefit from each other

**How it works**: When training SOLUSDT specialists, share gradient updates (not raw data) with BTCUSDT and ETHUSDT models. Each symbol's model benefits from the market patterns learned on the others.

```python
# After each training step:
# 1. Average gradients from BTC, ETH, SOL models
federated_grad = (grad_btc + grad_eth + grad_sol) / 3

# 2. Apply averaged gradient to all models
for model in [btc_model, eth_model, sol_model]:
    model.update(federated_grad * local_learning_rate)
```

**Why**: SOL learned a volatility breakout pattern. Federated learning transfers that pattern to ETH and BTC at no cost.

---

## 14. LIVE TRADING ARCHITECTURE

### 14.1 The Live Inference Loop
**Script**: `execution/execute_trade.py`

```python
# Runs every 15 minutes at candle close:

while True:
    wait_for_candle_close()               # sleep until next 15m candle

    # LAYER 0
    candles = fetch_latest_candles(200)   # last 200 candles
    features = engineer_features(candles) # 232 MTF features
    regime   = detect_regime(features)   # HMM state
    sentiment = get_finbert_sentiment()  # optional

    # LAYER 2: run all specialists in parallel
    specialist_preds = run_all_specialists(features)  # <1 second

    # LAYER 3: Meta-King consensus
    meta_pred = meta_king.predict(specialist_preds)
    confidence = meta_pred.max()

    # LAYER 4: RL execution decision
    if confidence >= CONF_MIN:
        observation = build_rl_observation(meta_pred, account_state)
        action = rl_agent.predict(observation)
        execute_binance_order(action)

    log_trade(meta_pred, action, confidence)
    sleep(1)  # safety buffer
```

### 14.2 Binance API Integration
**Script**: `execution/execute_trade.py`  
**Library**: `python-binance` (free)

```python
from binance.client import Client
from binance.enums import *

client = Client(API_KEY, API_SECRET)

def execute_binance_order(action, symbol, position_size_usdt):
    if action == OPEN_LONG:
        client.futures_create_order(
            symbol=symbol,
            side=SIDE_BUY,
            type=ORDER_TYPE_MARKET,
            quantity=usdt_to_qty(position_size_usdt, symbol)
        )
    elif action == OPEN_SHORT:
        client.futures_create_order(
            symbol=symbol,
            side=SIDE_SELL,
            type=ORDER_TYPE_MARKET,
            quantity=usdt_to_qty(position_size_usdt, symbol)
        )
```

### 14.3 Paper Trading First
**Script**: `execution/paper_trade.py`

**CRITICAL**: Always paper trade for at least 2 weeks before live deployment:
```bash
python3 execution/paper_trade.py --symbol SOLUSDT --capital 10000
# Simulates real trades without money, validates live inference pipeline
```

---

## 15. COMPLETE FILE STRUCTURE & SCRIPT DETAILS

```text
Veryonyx/
├── dashboard/                              ← LIVE TRADING & MONITORING DASHBOARD (React + FastAPI)
│   ├── frontend/src/App.jsx                ← React UI for real-time model monitoring
│   ├── server.py                           ← FastAPI backend serving dashboard state
│   ├── process_manager.py                  ← Manages background training/inference tasks
│   └── state_reader.py                     ← Reads PnL, logs, and live metrics from SQLite/files
│
├── Neuronova/
│   ├── NEURONOVA_BLUEPRINT.md              ← THIS MASTER REFERENCE FILE
│   ├── master_pipeline.py                  ← Top-level orchestrator for full system lifecycle
│   │
│   ├── fetch/                              ← LAYER 0: RAW DATA INGESTION
│   │   ├── fetch_all_data.py               ← Orchestrates fetching all data types
│   │   ├── fetch_funding_rates.py          ← Retrieves perpetual futures funding rates
│   │   ├── fetch_liquidations.py           ← Retrieves market liquidation events
│   │   ├── fetch_macro_data.py             ← Ingests traditional market macro data
│   │   ├── fetch_metrics.py                ← Fetches on-chain and exchange metrics
│   │   ├── fetch_ohlcv.py                  ← Standard historical price data retrieval
│   │   ├── fetch_veil_r_data.py            ← Advanced structural data fetching
│   │   ├── save_ws_data.py                 ← Real-time websocket data saver
│   │   └── sentiment_api_connector.py      ← Connects to external sentiment/news APIs
│   │
│   ├── features/                           ← LAYER 0: FEATURE ENGINEERING
│   │   ├── feature_engineering.py          ← Core technical feature generator
│   │   ├── generate_232_mtf_features.py    ← Multi-timeframe indicator computation
│   │   ├── indicators.py                   ← Base mathematical indicator definitions
│   │   ├── latent_regime_encoder.py        ← Encodes HMM regimes into latent features
│   │   ├── multi_timeframe_features.py     ← MTF aggregation and logic
│   │   ├── orderbook_microstructure.py     ← Estimates orderbook state from OHLCV
│   │   ├── realtime_features.py            ← Computes features on live stream
│   │   ├── volatility_regime_detector.py   ← Volatility state classification
│   │   └── whale_indicator.py              ← Detects anomalous volume spikes
│   │
│   ├── regime_shift/                       ← LAYER 0: REGIME DETECTION
│   │   ├── detect_market_regime.py         ← Predicts current HMM market regime
│   │   └── regime_aware_routing.py         ← Routes signals based on detected regime
│   │
│   ├── labeling/                           ← TRIPLE-BARRIER LABEL GENERATION
│   │   └── label_all_features.py           ← Generates TP/SL classification targets
│   │
│   ├── models/                             ← LAYERS 1 & 2 & 3: THE BRAINS
│   │   ├── representation_learning/        ← Layer 1: SSL PRE-TRAINING
│   │   │   └── train_ssl_encoder.py        ← Trains Transformer MAE on unlabeled data
│   │   │
│   │   ├── classical_ml/                   ← Layer 2: CLASSICAL CPU SPECIALISTS
│   │   │   ├── train_catboost.py           ← CatBoost forecaster
│   │   │   ├── train_lgbm.py               ← LightGBM forecaster
│   │   │   ├── train_ngboost.py            ← Probabilistic NGBoost forecaster
│   │   │   ├── train_node.py               ← Neural Oblivious Decision Ensembles
│   │   │   ├── train_tabnet.py             ← TabNet attentive forecaster
│   │   │   ├── train_xgb.py                ← XGBoost forecaster
│   │   │   └── utils.py                    ← Shared classical ML utilities
│   │   │
│   │   ├── predictive_models/              ← Layer 2: DEEP LEARNING GPU SPECIALISTS
│   │   │   ├── train_lstm.py               ← BiLSTM sequence forecaster
│   │   │   ├── train_tcn.py                ← Temporal Convolutional Network
│   │   │   ├── train_tft.py                ← Temporal Fusion Transformer
│   │   │   ├── train_transformer.py        ← Standard Time-series Transformer
│   │   │   └── train_neuralode_transformer.py ← Continuous-time Neural ODE
│   │   │
│   │   ├── evolutionary/                   ← Layer 2: DARWIN AGENTS
│   │   │   ├── darwin_loop.py              ← Main genetic algorithm cycle
│   │   │   ├── population_manager.py       ← Handles genome breeding/mutations
│   │   │   ├── fitness_evaluator.py        ← Computes Sharpe/Calmar for fitness
│   │   │   ├── train_darwin.py             ← Main evolutionary orchestrator
│   │   │   ├── evaluate_darwin_agent.py    ← Sub-routine to validate single agent
│   │   │   ├── train_agent_worker.py       ← Multiprocess worker for training agents
│   │   │   ├── seed_agent_generator.py     ← Initializes Gen 0 population
│   │   │   ├── optuna_reward_tuner.py      ← Tunes reward functions via Optuna
│   │   │   ├── regenerate_elites_oof.py    ← Generates predictions for surviving elites
│   │   │   ├── inspect_fusion.py           ← Inspects genetic lineage
│   │   │   ├── agent_wrapper.py            ← Standardizes agent interfaces
│   │   │   └── utils/                      ← Plotting and logging
│   │   │
│   │   ├── dreamer/                        ← Layer 2: WORLD MODEL
│   │   │   ├── train_world_model.py        ← Trains RSSM World Model
│   │   │   ├── train_dreamer_agent.py      ← Trains Dreamer Actor-Critic
│   │   │   ├── train_joint_model.py        ← Joint training of dynamics & behavior
│   │   │   ├── dreamer_predictor.py        ← Inference interface for Dreamer
│   │   │   ├── dreamer_rl_agent.py         ← RL behavior policy
│   │   │   ├── simulate_imagination.py     ← Latent space rollouts
│   │   │   └── reward_shaper.py            ← Custom Dreamer reward logic
│   │   │
│   │   ├── reinforcement_learning/         ← DEPRECATED / EXPERIMENTAL RL EXECUTION
│   │   │   ├── train_rl_agent.py           ← PPO agent training
│   │   │   ├── simulate_rl_env.py          ← Gymnasium trading environment
│   │   │   ├── predict_ppo_filter.py       ← Action masking
│   │   │   ├── inference_rl_agent.py       ← Live execution interface
│   │   │   ├── generate_rl_input.py        ← Builds state vectors
│   │   │   ├── feedbook_loop.py            ← RL feedback cycles
│   │   │   └── evaluate_rl_agent.py        ← Backtests RL policy
│   │   │
│   │   ├── agi_adaptation/                 ← ADVANCED COGNITIVE ADAPTATION
│   │   │   ├── adaptive_ensembling.py      ← Dynamically alters model weights
│   │   │   ├── lifelong_memory_bank.py     ← Stores historic market crisis vectors
│   │   │   ├── maml_finetune.py            ← Fast-adaptation via Meta-Learning
│   │   │   ├── meta_learn_adapt.py         ← Core adaptation loop
│   │   │   ├── online_update.py            ← Incremental continuous learning
│   │   │   └── world_model.py              ← Secondary abstraction of market dynamics
│   │   │
│   │   ├── safety_validation/              ← ADVERSARIAL ROBUSTNESS
│   │   │   └── adversarial_wrapper.py      ← Injects noise/warping during training
│   │   │
│   │   ├── market_intelligence/
│   │   │   └── train_regime_hmm.py         ← Trains the core HMM regime model
│   │   │
│   │   ├── train_all_models.py             ← AUTOMATED TRAINING ORCHESTRATOR
│   │   ├── train_meta_model.py             ← Layer 3: Trains META-KING XGBoost Ensemble
│   │   └── ssl_encoder.py                  ← Core SSL architecture definition
│   │
│
│   ├── utils/                              ← SHARED SYSTEM UTILITIES
│   │   ├── io_utils.py                     ← File saving and loading utilities
│   │   ├── logger.py                       ← Unified logging configuration
│   │   └── paper_trade_logger.py           ← Specific logging for paper trades
│
│   ├── backtest/                           ← SIMULATION & OPTIMIZATION
│   │   ├── backtest_king.py                ← Institutional-grade deterministic stress test
│   │   ├── sweep_king.py                   ← Grid search for TP/SL and Walk-Forward
│   │   ├── walk_forward_backtest.py        ← Deep rolling walk-forward validator
│   │   ├── full_architecture_backtest.py   ← End-to-end integration test
│   │   ├── simulate_slippage.py            ← Volatility-adjusted slippage model
│   │   ├── run_all_backtests.py            ← Legacy backtest runner
│   │   ├── run_all_models_all_symbols.py   ← Cross-asset cross-model evaluator
│   │   ├── run_optimal_backtests.py        ← Runs backtests using sweep configs
│   │   └── run_all_wf.py                   ← Orchestrator for walk-forward routines
│   │
│   ├── execution/                          ← LAYER 4: LIVE TRADING PIPELINE
│   │   ├── bybit_paper_runner.py           ← Primary Live/Paper trading daemon
│   │   ├── circuit_breaker.py              ← Halts trading on consecutive losses
│   │   ├── live_features.py                ← Connects to live streams
│   │   ├── specialist_council.py           ← Orchestrates live model inference
│   │   └── telegram_bot.py                 ← Telegram notification integration
│   │
│   ├── reporting/                          ← PERFORMANCE LOGS & REPORTS
│   │   ├── create_md_report.py             ← Generates detailed Markdown reports
│   │   ├── generate_report.py              ← Generates HTML/PDF tear sheets
│   │   ├── leaderboard.py                  ← Ranks Darwin agents & models
│   │   ├── monitor_metrics.py              ← Real-time metric tracking
│   │   └── weekly_kpi_report.py            ← Weekly automated performance summaries
│   │
│   ├── config/                             ← SYSTEM CONFIGURATIONS
│   │   ├── optimal_sl_tp_*.json            ← Discovered optimal trading parameters
│   │   ├── position_sizing.yaml            ← Kelly sizing rules
│   │   ├── regime_router_config.yaml       ← HMM regime routing logic
│   │   ├── reward_config.yaml              ← Definition of fitness metrics
│   │   └── *_credentials.yaml              ← Exchange/Telegram API keys
│   │
│
│   ├── scratch_eval_avax.py                ← Temporary scratchpad for AVAX tests
│   └── scratch_evaluate_all.py             ← Scratch script for evaluating all models
│
│   └── data/                               ← DATA STORAGE (Ignored in Git)
│       ├── raw/                            ← Fetched raw API data
│       ├── processed/                      ← Engineered features and soft predictions
│       └── models_trained/                 ← Saved joblib/pt weight files
```

## 16. IMPLEMENTATION ROADMAP

### Phase 1: Foundation (DONE ✅)
- [x] Data fetching pipeline (Binance API + Macro/Funding data)
- [x] 232 MTF feature engineering + Microstructure
- [x] Triple-barrier labeling
- [x] Classical ML specialists (CatBoost, XGB, LGBM, NGBoost, TabNet, NODE)
- [x] Deep learning specialists (LSTM, TCN, TFT, Transformer, NeuralODE)
- [x] SSL pre-training encoder
- [x] Darwin evolutionary engine
- [x] Dreamer world model + RL extensions
- [x] Meta-King (XGBoost Master Consensus)
- [x] Backtest engine + `sweep_king` + `walk_forward_backtest`
- [x] HMM regime detection
- [x] Live React Dashboard for system monitoring

### Phase 2: Live Deployment & Tuning (IN PROGRESS 🔄)
- [x] Paper trade validation (`bybit_paper_runner.py`)
- [x] Telegram alert bot (`telegram_bot.py`)
- [x] Advanced Cognitive Adaptation (MAML, Lifelong Memory Bank, EWC)
- [ ] Optimize dashboard React components for lighter rendering
- [ ] Convert Bybit paper runner to real-money Futures execution
- [ ] Implement fully automated cron scheduler for continuous retraining

---

*Last updated: June 2026 | Blueprint Version: 3.0 | Architecture: Alpha-Prime (Living Organism Edition)*
ssh -i ~/Downloads/neuronova-key.pem neuronova@104.211.114.15
cd ~/Veryonyx
source .venv/bin/activate
python Neuronova/execution/bybit_paper_runner.py
