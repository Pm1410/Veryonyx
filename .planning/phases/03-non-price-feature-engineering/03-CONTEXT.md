# Phase 3: Non-Price Feature Engineering - Context

**Goal**: Add alpha sources that price-only features can't provide.

## Implementation Decisions
- Upon reviewing `feature_engineering.py`, we found that funding rate, OI, and synthetic liquidations were partially implemented.
- We will explicitly add the `8h` rolling funding rate average requested in the Phase 3 specs.
- We will confirm these features are correctly passed down the pipeline by running the feature generator.

## Canonical Refs
- `Neuronova/features/feature_engineering.py`
