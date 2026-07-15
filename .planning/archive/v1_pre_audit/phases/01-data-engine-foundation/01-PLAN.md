---
phase: 1
plan: 1
type: feature
wave: 1
depends_on: []
files_modified:
  - "Neuronova/features/sentiment_fetcher.py"
  - "Neuronova/features/generate_232_mtf_features.py"
  - "Neuronova/models/representation_learning/train_ssl_encoder.py"
autonomous: true
requirements: ["CORE-01", "CORE-02", "CORE-03"]
---
<objective>
Fully orchestrate the Layer 0 Data Engine pipeline, integrate FinBERT sentiment feature, and train/integrate the SSL pre-trained Transformer encoder to establish the baseline embeddings.
</objective>

<tasks>
1. Create `Neuronova/features/sentiment_fetcher.py` to fetch crypto sentiment using HuggingFace `ProsusAI/finbert`.
   - type: add
   - action: Implement `get_crypto_sentiment()` using transformers pipeline and free news sources.
   - verify: Run unit test mocking news API to check sentiment score output format.
2. Update `Neuronova/features/generate_232_mtf_features.py` to include the new sentiment feature in the Layer 0 feature set.
   - type: modify
   - action: Append the sentiment score to the final feature dataframe.
   - verify: Ensure the feature count increases correctly and no null values exist.
3. Validate and integrate the SSL Encoder training script.
   - type: modify
   - action: Ensure `Neuronova/models/representation_learning/train_ssl_encoder.py` executes successfully on sample data and produces 128-dim latent embeddings.
   - verify: Run script with a small batch to check tensor shapes.
</tasks>

<verification>
1. Run data pipeline to ensure all 232 + FinBERT features are generated.
2. Execute SSL encoder training on a small subset to verify outputs.
</verification>

<success_criteria>
- FinBERT feature integrated and outputting values between -1.0 and 1.0.
- MTF features generated without errors.
- SSL encoder successfully runs and outputs expected embedding dimensions.
</success_criteria>
