import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

def plot_temporal_attention(attn_weights: torch.Tensor, input_sequence: torch.Tensor, 
                            token_labels=None, save_path=None, title="Temporal Attention Map"):
    """
    Plot attention weights over time (e.g., from Transformer encoder or LSTM with attention).
    attn_weights: [seq_len] or [1, seq_len]
    input_sequence: [seq_len, num_features]
    """
    attn = attn_weights.squeeze().detach().cpu().numpy()
    seq_len = input_sequence.shape[0]

    if token_labels is None:
        token_labels = [f"t-{i}" for i in reversed(range(seq_len))]

    plt.figure(figsize=(12, 4))
    sns.barplot(x=token_labels, y=attn, palette="viridis")
    plt.title(title)
    plt.xlabel("Time Steps")
    plt.ylabel("Attention Score")
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_feature_attention(attn_weights: torch.Tensor, feature_names=None, 
                           save_path=None, title="Feature Attention Map"):
    """
    Plot attention weights over input features (e.g., in a feature-attention network).
    attn_weights: [num_features]
    """
    attn = attn_weights.squeeze().detach().cpu().numpy()
    num_features = len(attn)

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(num_features)]

    plt.figure(figsize=(10, 4))
    sns.barplot(x=feature_names, y=attn, palette="plasma")
    plt.title(title)
    plt.xlabel("Features")
    plt.ylabel("Attention Score")
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_attention_matrix(attn_matrix: torch.Tensor, x_labels=None, y_labels=None,
                          save_path=None, title="Attention Matrix Heatmap"):
    """
    Plot a full attention matrix (e.g., self-attention or cross-attention).
    attn_matrix: [seq_len, seq_len]
    """
    matrix = attn_matrix.detach().cpu().numpy()
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, cmap="coolwarm", xticklabels=x_labels, yticklabels=y_labels, annot=False)
    plt.title(title)
    plt.xlabel("Query")
    plt.ylabel("Key")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()
