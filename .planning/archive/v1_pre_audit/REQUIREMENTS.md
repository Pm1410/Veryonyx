# Requirements: Neuronova

**Defined:** 2026-05-18
**Core Value:** Achieve >200% annualized returns with <5% max drawdown while running entirely on local hardware (RTX 4060).

## v1 Requirements

### Core Architecture
- [ ] **CORE-01**: Fully orchestrate the Layer 0 Data Engine pipeline with all 232 features.
- [ ] **CORE-02**: Integrate the FinBERT sentiment feature into the pipeline.
- [ ] **CORE-03**: Train and integrate the SSL pre-trained Transformer encoder.

### Specialist Council
- [ ] **SPEC-01**: Automate sequential training of all 16 forecasters without VRAM overflow.
- [ ] **SPEC-02**: Ensure all specialists produce standardized OOF soft predictions.

### Meta-King & Execution
- [ ] **META-01**: Assemble the Meta-King feature matrix (~1300 features) safely without data leakage.
- [ ] **META-02**: Train the Meta-King XGBoost classifier and prune features via SHAP.
- [ ] **EXEC-01**: Implement the PPO RL Agent and Dreamer World Model for live Kelly sizing.
- [ ] **EXEC-02**: Live paper-trading and Binance execution integration.

## v2 Requirements

### Upgrades
- **UPG-01**: Scale to additional altcoins beyond BTC, ETH, and SOL.
- **UPG-02**: Advanced multi-exchange arbitrage execution.

## Out of Scope

| Feature | Reason |
|---------|--------|
| High-Frequency Trading (HFT) | Too latency-sensitive for a local 15m/1h based system. |
| Cloud Compute Integration | Violates the strict $0 budget constraint. |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| CORE-01 | Phase 1 | Pending |
| CORE-02 | Phase 1 | Pending |
| CORE-03 | Phase 1 | Pending |
| SPEC-01 | Phase 2 | Pending |
| SPEC-02 | Phase 2 | Pending |
| META-01 | Phase 3 | Pending |
| META-02 | Phase 3 | Pending |
| EXEC-01 | Phase 4 | Pending |
| EXEC-02 | Phase 4 | Pending |

**Coverage:**
- v1 requirements: 9 total
- Mapped to phases: 9
- Unmapped: 0 ✓

---
*Requirements defined: 2026-05-18*
*Last updated: 2026-05-18 after initial definition*
