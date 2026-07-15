---
phase: 5
plan: 1
type: feature
wave: 1
depends_on: []
files_modified:
  - "Neuronova/models/agi_adaptation/world_model.py"
  - "Neuronova/models/dreamer/train_world_model.py"
  - "Neuronova/models/dreamer/simulate_imagination.py"
  - "Neuronova/models/dreamer/train_dreamer_agent.py"
autonomous: true
requirements: []
---
<objective>
Refactor and implement the Ultimate Dreamer World Model pipeline (RSSM & Actor-Critic PPO) by standardizing on 128D latent space alignments, 3D one-hot action representations, dynamic cross-platform path resolution, and a memory-safe sequential offline training framework optimized for 8GB VRAM limits.
</objective>

<tasks>
<task>
  <id>1</id>
  <type>modify</type>
  <file>Neuronova/models/agi_adaptation/world_model.py</file>
  <read_first>
    - Neuronova/models/agi_adaptation/world_model.py
  </read_first>
  <action>
    Scale up neural model dims to 128D representation alignment (input_dim=128, latent_dim=128, hidden_dim=128). Update the recurrent transition cell from nn.GRUCell(latent_dim + 1, latent_dim) to nn.GRUCell(latent_dim + 3, latent_dim). Update the `transition` method to support 3D one-hot encoded discrete actions:
    ```python
    if action.dim() == 1 or (action.dim() == 2 and action.shape[1] == 1):
        action_one_hot = F.one_hot(action.squeeze(-1).long(), num_classes=3).float()
    else:
        action_one_hot = action.float()
    rnn_input = torch.cat([latent, action_one_hot], dim=-1)
    ```
  </action>
  <acceptance_criteria>
    - world_model.py successfully compiles without syntax errors.
    - nn.GRUCell input shape is verified as 128 + 3 = 131, output shape as 128.
    - transition method supports both raw action indices and pre-one-hot tensor inputs.
  </acceptance_criteria>
</task>

<task>
  <id>2</id>
  <type>modify</type>
  <file>Neuronova/models/dreamer/train_world_model.py</file>
  <read_first>
    - Neuronova/models/dreamer/train_world_model.py
    - Neuronova/config/dreamer_config.yaml
  </read_first>
  <action>
    Remove hardcoded Windows os.chdir references. Dynamically resolve PROJECT_ROOT relative to the script location. Scaled up config variables to 128D: set ENCODED_DIM=128, LATENT_DIM=128, and HIDDEN_DIM=128 in training. Inside the training epoch loop, convert raw index targets to 3D one-hot dummy action vectors (`torch.zeros((latent.shape[0], 3))` or actual state transition actions) for `world_model.transition`. Save symbols' trained weights to `Neuronova/models/trained/world_model/{symbol}_{timeframe}_world_model.pth`.
  </action>
  <acceptance_criteria>
    - Hardcoded Windows path is completely replaced with relative __file__ resolution.
    - Script runs on Linux workspace without raising pathing exceptions.
    - RSSM trains correctly and saves 128D state dict checkpoints.
  </acceptance_criteria>
</task>

<task>
  <id>3</id>
  <type>modify</type>
  <file>Neuronova/models/dreamer/simulate_imagination.py</file>
  <read_first>
    - Neuronova/models/dreamer/simulate_imagination.py
  </read_first>
  <action>
    Remove the hardcoded Windows path. Replace with relative path resolution. Update imports to point to `models.agi_adaptation.world_model` instead of the broken `models.world_model`. Update dimensions: set RAW_INPUT_DIM=232, ENCODED_DIM=128, LATENT_DIM=128, and HIDDEN_DIM=128. In the rollout loop, convert the policy's sampled action to a one-hot action of length 3 before transition projection. Output the imagined features and confidence score into `Neuronova/data/{symbol}/{timeframe}/imagined_latents.csv`.
  </action>
  <acceptance_criteria>
    - Windows paths are removed.
    - Imports are corrected to use the standard Python path.
    - Transition rollouts use 128D states and 3D one-hot action inputs.
    - CSV columns count matches 128 features + 1 confidence score = 129 columns.
  </acceptance_criteria>
</task>

<task>
  <id>4</id>
  <type>modify</type>
  <file>Neuronova/models/dreamer/train_dreamer_agent.py</file>
  <read_first>
    - Neuronova/models/dreamer/train_dreamer_agent.py
    - Neuronova/models/dreamer/dreamer_ppo.py
  </read_first>
  <action>
    Implement a complete offline PPO actor-critic training pipeline inside `train_dreamer_agent.py`. Ingest the cached imagined latents from `imagined_latents.csv`. Construct state-transition training tuples. Update `DreamerPPOPolicy` and `DreamerValueNet` with `obs_dim=128`. Train standard PPO policies directly on imagined transition trajectories for 40 epochs. Apply the custom double-incentive `RewardShaper` combining directional return profit, trade alignment confidence, and strict holding penalties. Save the trained weights to `Neuronova/models/trained/dreamer_ppo_policy.pth`.
  </action>
  <acceptance_criteria>
    - train_dreamer_agent.py successfully loads 128D imagined latents.
    - PPO policy and value networks are trained for the requested epochs.
    - Cumulative policy losses decrease and rewards shape positive gradients.
    - Saved state dict weights reside at `Neuronova/models/trained/dreamer_ppo_policy.pth`.
  </acceptance_criteria>
</task>
</tasks>

<verification>
1. Run `python Neuronova/models/dreamer/train_world_model.py` to verify RSSM trains and saves 128D weights.
2. Run `python Neuronova/models/dreamer/simulate_imagination.py` to generate 128D imagined trade rollouts.
3. Run `python Neuronova/models/dreamer/train_dreamer_agent.py` to train the PPO agent on cached trajectories.
</verification>

<success_criteria>
- 128D World Model transition MSE loss converges.
- Imagined latents cache CSV files contain 129 columns (128 features + confidence).
- PPO policy trains end-to-end on local RTX 4060 GPU without memory leakage or VRAM overflows.
- Clean system portability is maintained with zero hardcoded platform paths.
</success_criteria>
