---
last_mapped_commit: "unknown"
---
# Integrations

## External Services
- **Cryptocurrency Exchanges (via CCXT):** Real-time and historical market data fetching and live execution.
- **Data Providers:** Likely Binance for ETHUSDT, BTCUSDT, SOLUSDT via WebSockets and REST APIs.

## Data Pipelines
- The system heavily integrates with internal Parquet datasets for out-of-fold (OOF) "soft predictions".
- Model artifacts are integrated via `.pt`, `.pkl`, and `.joblib`.
