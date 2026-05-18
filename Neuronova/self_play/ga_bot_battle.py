import os
import random
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# === Config ===
ROOT = "Neuronova"
GEN_SIZE = 5
GENERATIONS = 5
SEED = 42
DATA_PATH = os.path.join(ROOT, "data/processed", "full_dataset.csv")
RESULT_PATH = os.path.join(ROOT, "competition", "ga_bot_battle_results.csv")
os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)

# === Load Dataset ===
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["timestamp", "symbol", "target"])
y = df["target"]

# === Create Initial Population of Bots ===
def generate_bot():
    return {
        'n_estimators': random.choice([50, 100, 150]),
        'max_depth': random.choice([3, 5, 7, None]),
        'min_samples_split': random.choice([2, 4, 6]),
    }

# === Fitness Evaluation ===
def evaluate_bot(bot_config):
    clf = RandomForestClassifier(
        n_estimators=bot_config['n_estimators'],
        max_depth=bot_config['max_depth'],
        min_samples_split=bot_config['min_samples_split'],
        random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    return acc

# === GA Tournament ===
results = []
population = [generate_bot() for _ in range(GEN_SIZE)]

for gen in range(GENERATIONS):
    print(f"\n=== Generation {gen + 1} ===")
    fitness_scores = []
    for bot in population:
        score = evaluate_bot(bot)
        fitness_scores.append(score)
        print(f"Bot {bot} -> Accuracy: {score:.4f}")
        results.append({"generation": gen + 1, **bot, "accuracy": score})

    # Selection (top 50%)
    sorted_indices = np.argsort(fitness_scores)[::-1]
    top_half = [population[i] for i in sorted_indices[:GEN_SIZE // 2]]

    # Crossover + Mutation
    new_population = top_half.copy()
    while len(new_population) < GEN_SIZE:
        parent = random.choice(top_half)
        child = parent.copy()
        mutate_key = random.choice(list(child.keys()))
        child[mutate_key] = generate_bot()[mutate_key]  # Mutate one parameter
        new_population.append(child)

    population = new_population

# === Save Results ===
df_results = pd.DataFrame(results)
df_results.to_csv(RESULT_PATH, index=False)
print(f"\n🏁 GA Battle finished. Results saved to {RESULT_PATH}")
