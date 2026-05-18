import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

LOG_PATH = "models/evolutionary/evolution_history.csv"
SAVE_DIR = "models/evolutionary/plots"
os.makedirs(SAVE_DIR, exist_ok=True)

def load_log():
    if not os.path.exists(LOG_PATH):
        raise FileNotFoundError(f"❌ Log file not found: {LOG_PATH}")
    return pd.read_csv(LOG_PATH)

def plot_scores(df):
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x="generation", y="score", hue="agent_id", legend=False)
    plt.title("Agent Score over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "score_over_generations.png"))
    plt.close()

def plot_metric(df, metric):
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x="generation", y=metric, hue="agent_id", legend=False)
    plt.title(f"{metric.title()} over Generations")
    plt.xlabel("Generation")
    plt.ylabel(metric.title())
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"{metric}_over_generations.png"))
    plt.close()

def plot_parent_child_gap(df):
    parent_scores = df.set_index("agent_id")["score"].to_dict()
    gaps = []

    for _, row in df.iterrows():
        child_id = row["agent_id"]
        parent_id = row["parent_id"]
        child_score = row["score"]

        if parent_id != "origin" and parent_id in parent_scores:
            parent_score = parent_scores[parent_id]
            gap = child_score - parent_score
            gaps.append({
                "generation": row["generation"],
                "child_id": child_id,
                "parent_id": parent_id,
                "score_gap": gap
            })

    if not gaps:
        print("⚠️ No parent-child relationships found for gap analysis.")
        return

    gap_df = pd.DataFrame(gaps)
    plt.figure(figsize=(12, 6))
    sns.barplot(data=gap_df, x="generation", y="score_gap", dodge=False)
    plt.axhline(0, linestyle="--", color="gray")
    plt.title("Parent-Child Score Gap per Generation")
    plt.xlabel("Generation")
    plt.ylabel("Score Gap (Child - Parent)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "parent_child_score_gap.png"))
    plt.close()

def plot_mutation_diversity(df):
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, y="mutation", order=df["mutation"].value_counts().index)
    plt.title("Mutation Diversity")
    plt.xlabel("Count")
    plt.ylabel("Mutation Type")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "mutation_diversity.png"))
    plt.close()

def plot_mutation_success(df):
    mutated = df[df["parent_id"] != "origin"]
    if mutated.empty:
        print("⚠️ No mutated agents to compute success rate.")
        return

    success_rate = mutated["status"].value_counts(normalize=True) * 100

    plt.figure(figsize=(6, 4))
    sns.barplot(x=success_rate.index, y=success_rate.values)
    plt.title("Mutation Success Rate")
    plt.ylabel("Percentage")
    plt.xlabel("Status")
    plt.ylim(0, 100)
    for i, v in enumerate(success_rate.values):
        plt.text(i, v + 2, f"{v:.1f}%", ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "mutation_success_rate.png"))
    plt.close()

def main():
    df = load_log()
    print(f"✅ Loaded {len(df)} evolution records.")

    df = df.sort_values("generation")

    # Core visualizations
    plot_scores(df)
    plot_metric(df, "win")
    plot_metric(df, "sharpe")
    plot_metric(df, "drawdown")
    plot_metric(df, "volatility")

    # Darwin analytics
    plot_parent_child_gap(df)
    plot_mutation_diversity(df)
    plot_mutation_success(df)

    print(f"✅ All plots saved to: {SAVE_DIR}")

if __name__ == "__main__":
    main()
