---
last_mapped_commit: "unknown"
---
# Coding Conventions

## Code Style
- Follows Python best practices.
- Strong modular separation. Models are heavily compartmentalized based on their learning paradigm.
- Output artifacts (OOF predictions) are standardized around `.parquet` files for downstream fusion.

## Design Patterns
- **Ensemble/Orchestrator Pattern:** Base specialists act as feature extractors, and a Meta-King makes the final decision.
- **Config-Driven Architecture:** Behavior for training, rewards, and position sizing is governed by YAML configs in `config/`.
- **Leakage Prevention:** Strict rules separating training data and evaluation data to prevent look-ahead bias in the Meta-King.
