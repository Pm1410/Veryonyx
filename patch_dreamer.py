import re
import os

with open("Neuronova/models/dreamer/train_dreamer_agent.py", "r") as f:
    content = f.read()

# Fix the probability mapping
old_mapping = """                df_preds = pd.DataFrame({
                    "timestamp": aligned_timestamps,
                    "prob_down": probs[:, 1],
                    "prob_neutral": probs[:, 2],
                    "prob_up": probs[:, 0],
                    "model": "dreamer"
                })"""

new_mapping = """                df_preds = pd.DataFrame({
                    "timestamp": aligned_timestamps,
                    "prob_down": probs[:, 0], # 0 = SELL
                    "prob_neutral": probs[:, 1], # 1 = HOLD
                    "prob_up": probs[:, 2], # 2 = BUY
                    "model": "dreamer"
                })"""

content = content.replace(old_mapping, new_mapping)

# Rewrite the PPO loop
old_ppo_section = """    # Prepare complete offline transitions dataset
    states_list = []
    next_states_list = []
    actions_list = []
    rewards_list = []

    # Process each symbol & timeframe to build the offline transitions cache"""

# Find the end of the loop, which is right before "    # 4. Save Trained Policy Weights"
end_marker = "    # 4. Save Trained Policy Weights"

start_idx = content.find(old_ppo_section)
end_idx = content.find(end_marker)

if start_idx != -1 and end_idx != -1:
    new_ppo_section = """    # Prepare complete offline transitions dataset
    env_data = []

    # Process each symbol & timeframe to build the offline transitions cache
    for symbol, timeframes in symbol_timeframes.items():
        for tf in timeframes:
            # 1. Load trained world model to decode transitions for reward shaping
            wm_path = os.path.join(ROOT, "models", "trained", "Assets", symbol, tf, "Reinforcement Learning", "world_model", f"{symbol}_{tf}_world_model.pth")
            if not os.path.exists(wm_path):
                _log.warning(f"⚠️ Missing world model checkpoint: {wm_path}. Skipping {symbol}-{tf}.")
                continue

            USE_SSL_ENCODER = config.get("encoder", {}).get("use_ssl_encoder", False)
            ENCODED_DIM = config.get("encoder", {}).get("output_dim", 128)
            world_model = WorldModel(input_dim=ENCODED_DIM if USE_SSL_ENCODER else LATENT_DIM, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(DEVICE)
            try:
                world_model.load_state_dict(torch.load(wm_path, map_location=DEVICE))
                world_model.eval()
                _log.info(f"🌍 Loaded World Model for {symbol}-{tf} from {wm_path}")
            except Exception as e:
                _log.error(f"❌ Failed to load world model: {e}")
                continue

            # Load Reward Shaper
            shaper_config = config.get("reward_shaper", {})
            reward_shaper = RewardShaper(shaper_config, reward_config, symbol=symbol)

            # 2. Ingest cached imagined latents NPY/CSV
            npy_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.npy")
            csv_path = os.path.join(ROOT, "data", symbol, tf, "imagined_latents.csv")
            if os.path.exists(npy_path):
                arr = np.load(npy_path).astype(np.float32)
            elif os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                arr = df.values.astype(np.float32)
            else:
                _log.warning(f"⚠️ Missing imagined latents file: {npy_path}. Skipping {symbol}-{tf}.")
                continue

            # Remove confidence column if present
            if arr.shape[1] == 129:
                arr = arr[:, :-1]
            
            _log.info(f"Loaded imagined transitions: shape {arr.shape} for {symbol}-{tf}")
            
            # Batch process features through decoder to compute prices
            latents_t = torch.tensor(arr[:-1], dtype=torch.float32, device=DEVICE)
            latents_tp1 = torch.tensor(arr[1:], dtype=torch.float32, device=DEVICE)

            with torch.no_grad():
                decoded_t = world_model.decode(latents_t)
                decoded_tp1 = world_model.decode(latents_tp1)
                decoded_pairs = torch.stack([decoded_t[:, 0], decoded_tp1[:, 0]], dim=1)

            env_data.append({
                'latents_t': latents_t,
                'latents_tp1': latents_tp1,
                'decoded_pairs': decoded_pairs,
                'shaper': reward_shaper
            })

    if not env_data:
        _log.error("❌ No offline transition data loaded. Cannot train PPO.")
        return

    # 3. PPO Training Loop
    OUTER_ITERATIONS = max(1, EPOCHS // 4)
    PPO_EPOCHS = 4
    
    for outer in range(OUTER_ITERATIONS):
        states_list = []
        next_states_list = []
        actions_list = []
        rewards_list = []
        old_log_probs_list = []

        for data in env_data:
            latents_t = data['latents_t']
            latents_tp1 = data['latents_tp1']
            decoded_pairs = data['decoded_pairs']
            shaper = data['shaper']
            
            with torch.no_grad():
                logits = policy(latents_t)
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
                old_log_probs = dist.log_prob(actions)
                
                rewards = shaper.shape(
                    latent=latents_t,
                    action_logits=logits,
                    next_latent=latents_tp1,
                    decoded=decoded_pairs
                )
            
            states_list.append(latents_t.cpu())
            next_states_list.append(latents_tp1.cpu())
            actions_list.append(actions.cpu())
            rewards_list.append(rewards.cpu())
            old_log_probs_list.append(old_log_probs.cpu())
            
        states_tensor = torch.cat(states_list, dim=0)
        next_states_tensor = torch.cat(next_states_list, dim=0)
        actions_tensor = torch.cat(actions_list, dim=0)
        rewards_tensor = torch.cat(rewards_list, dim=0)
        old_log_probs_tensor = torch.cat(old_log_probs_list, dim=0)

        dataset = torch.utils.data.TensorDataset(states_tensor, next_states_tensor, actions_tensor, rewards_tensor, old_log_probs_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        for epoch in range(PPO_EPOCHS):
            policy.train()
            value_net.train()
            
            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0

            for batch_states, batch_next_states, batch_actions, batch_rewards, batch_old_log_probs in loader:
                batch_states = batch_states.to(DEVICE)
                batch_next_states = batch_next_states.to(DEVICE)
                batch_actions = batch_actions.to(DEVICE)
                batch_rewards = batch_rewards.to(DEVICE)
                batch_old_log_probs = batch_old_log_probs.to(DEVICE)

                with torch.no_grad():
                    values = value_net(batch_states)
                    next_values = value_net(batch_next_states)
                    targets = batch_rewards + GAMMA * next_values
                    advantages = targets - values
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                logits = policy(batch_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * advantages

                policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy.mean()
                value_loss = VALUE_COEF * F.mse_loss(value_net(batch_states), targets)

                optimizer_policy.zero_grad()
                policy_loss.backward()
                optimizer_policy.step()

                optimizer_value.zero_grad()
                value_loss.backward()
                optimizer_value.step()

                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()

            _log.info(f"🏋️ Iter {outer+1}/{OUTER_ITERATIONS} | Epoch {epoch+1}/{PPO_EPOCHS} | Pol Loss: {epoch_policy_loss:.4f} | Val Loss: {epoch_value_loss:.4f}")

"""
    content = content[:start_idx] + new_ppo_section + content[end_idx:]

with open("Neuronova/models/dreamer/train_dreamer_agent.py", "w") as f:
    f.write(content)

print("Patch applied successfully.")
