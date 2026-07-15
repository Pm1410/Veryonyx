# Phase 2: Specialist Council Orchestration - Plan

```yaml
wave: 1
depends_on: []
files_modified:
  - Neuronova/models/train_all_models.py
  - Neuronova/models/train_meta_model.py
  - Neuronova/models/evolutionary/train_darwin.py
  - Neuronova/models/dreamer/train_dreamer_agent.py
autonomous: true
```

## Objective
Finalize the Specialist Council training architecture. Implement the isolated Darwin training pipeline with a top-5 selection graveyard, integrate the Dreamer OOF soft-predictions generator, and configure a CUDA process-isolated orchestrator ensuring peak 8GB VRAM performance.

---

## Tasks

### Wave 1: Core Evolutionary Isolation & Graveyard

<task id="2-1" wave="1">
#### Implement Isolated Darwin Trainer with Top-5 Graveyard
Create `Neuronova/models/evolutionary/train_darwin.py` to run the isolated evolution cycle. It will load/mutate/seed 10 candidate models, train them sequentially on CPU, rank them based on historical Sharpe/macro-F1 performance, and select the top 5 elite agents. The remaining 5 models and their parameter/performance records must be archived inside the graveyard directory.

<read_first>
- [run_darwin_cycle.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/run_darwin_cycle.py)
- [darwin_loop.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/darwin_loop.py)
- [population_manager.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/population_manager.py)
</read_first>

<action>
Create `Neuronova/models/evolutionary/train_darwin.py` containing:
1. Load population of 10 custom models.
2. Run standard mutation and seeding using `generate_mutated_config` and `generate_fresh_config`.
3. Train all 10 models sequentially.
4. Evaluate performance using validation metrics.
5. Sort the 10 models: Copy top 5 active specialists to `Neuronova/models/evolutionary/elite_agents/`.
6. Move the other 5 unselected models to `Neuronova/models/evolutionary/graveyard/` along with a performance summary JSON.
7. Export OOF soft predictions for the top 5 survivors directly to `data/processed/{symbol}/{interval}/soft_preds/darwin_{i}_oof.parquet` (where i is 0 to 4).
</action>

<acceptance_criteria>
- Running `python3 Neuronova/models/evolutionary/train_darwin.py` trains 10 models.
- Elite agents folder contains 5 elite models.
- Graveyard folder contains 5 archived models with performance files.
- Parquet soft prediction files `darwin_0_oof.parquet` through `darwin_4_oof.parquet` are exported correctly to `data/processed/SOLUSDT/15m/soft_preds/`.
</acceptance_criteria>
</task>

---

### Wave 2: Dreamer Soft Predictions & Meta Ingestion

<task id="2-2" wave="2" depends_on="2-1">
#### Implement Dreamer OOF Soft Prediction Exporter
Enhance `train_dreamer_agent.py` to output historical out-of-fold (OOF) soft predictions. Feed indicators through the trained Dreamer model and PPO policy to generate class probabilities `[prob_down, prob_neutral, prob_up]` and save them for downstream Meta-King training.

<read_first>
- [train_dreamer_agent.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/dreamer/train_dreamer_agent.py)
</read_first>

<action>
Update `Neuronova/models/dreamer/train_dreamer_agent.py` to add a validation evaluation loop that:
1. Ingests indicator features for the active symbol and timeframe.
2. Extracts 128D latent states.
3. Passes features through the PPO policy network to extract class logits.
4. Converts logits using Softmax to `prob_down`, `prob_neutral`, and `prob_up`.
5. Exports these probabilities to `data/processed/{symbol}/{interval}/soft_preds/dreamer_oof.parquet`.
</action>

<acceptance_criteria>
- Training the Dreamer agent finishes by saving a valid `dreamer_oof.parquet` file.
- The exported Parquet file contains columns: `timestamp`, `prob_down`, `prob_neutral`, `prob_up`, and `model`.
</acceptance_criteria>
</task>


<task id="2-3" wave="2" depends_on="2-2">
#### Update Meta-King to Ingest 16 Specialists
Configure `train_meta_model.py` to ingest the new 16-specialist dataset. The ensemble must read 10 standard models, 1 Dreamer OOF prediction, and 5 Darwin OOF predictions, and merge them with indicators for complete feature synchronization.

<read_first>
- [train_meta_model.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/train_meta_model.py)
</read_first>

<action>
Modify `load_and_merge_data` in `Neuronova/models/train_meta_model.py` to:
1. Keep `dreamer` soft-predictions in the active merging pool.
2. Keep `darwin` soft-predictions in the active merging pool.
3. Align all 16 forecaster signals (10 standard + 1 dreamer + 5 darwin) on timestamp inner join.
</action>

<acceptance_criteria>
- running `python3 Neuronova/models/train_meta_model.py` successfully reads and merges all 16 specialist soft predictions.
- No NaN values are introduced during training data assembly.
</acceptance_criteria>
</task>

---

### Wave 3: VRAM-Safe Orchestration Pipeline

<task id="2-4" wave="3" depends_on="2-3">
#### Refactor train_all_models.py to Enforce Subprocess CUDA Memory Sanitization
Update `train_all_models.py` to run all base model scripts in isolated subprocesses. After each script terminates, clear PyTorch CUDA caches and run garbage collection. Enable base models to utilize the full 8GB local RTX 4060 VRAM during execution, while resequencing model training in the correct order.

<read_first>
- [train_all_models.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/train_all_models.py)
</read_first>

<action>
Modify `Neuronova/models/train_all_models.py` to:
1. Sequentially run scripts in isolated processes using subprocesses.
2. In the parent process, perform `torch.cuda.empty_cache()` and `import gc; gc.collect()` after each child process exits.
3. Resequence the orchestration stages:
   - Phase 0: SSL Pretraining.
   - Phase 1: 10 Tabular & Deep specialists.
   - Phase 2: Isolated Darwin training (`train_darwin.py`) & Dreamer agent training (`train_dreamer_agent.py`) + OOF generation.
   - Phase 3: Meta-King ensemble (`train_meta_model.py`) using all 16 soft predictions.
   - Phase 4: Final execution executive PPO RL training.
4. Allow each child script to leverage standard GPU resource capacities without 4GB restrictions.
</action>

<acceptance_criteria>
- Running `python3 Neuronova/models/train_all_models.py` sequentially invokes the 16 specialists, Meta-King, and downstream execution agent.
- CUDA VRAM is fully freed between runs.
</acceptance_criteria>
</task>

---

## Verification Criteria

### Goals (must_haves)
- **M-01:** Isolated `train_darwin.py` runs, handles top 5 active selection, archives unselected to the graveyard, and exports 5 OOF predictions.
- **M-02:** Dreamer agent exports its `dreamer_oof.parquet` soft-prediction file.
- **M-03:** Meta-King successfully ingests and merges the complete 16-specialist dataset without leakage.
- **M-04:** Orchestration pipeline (`train_all_models.py`) runs VRAM-safely via subprocess CUDA isolation on the local hardware RTX 4060.
