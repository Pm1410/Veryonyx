from pytorch_tabular.models.node.config import NodeConfig

try:
    cfg = NodeConfig(task="classification", metrics=[], metrics_params=[])
    print("Empty lists:", cfg.metrics, cfg.metrics_params)
except Exception as e:
    print("Empty lists ERROR:", e)

try:
    cfg = NodeConfig(task="classification", metrics=["accuracy"], metrics_params=[{"task": "multiclass", "num_classes": 3}])
    print("Multiclass:", cfg.metrics, cfg.metrics_params)
except Exception as e:
    print("Multiclass ERROR:", e)

try:
    cfg = NodeConfig(task="classification", metrics=["accuracy"], metrics_params=[{"task": "multiclass", "num_classes": 3}], metrics_prob_input=[True])
    print("Multiclass + prob:", cfg.metrics, cfg.metrics_params)
except Exception as e:
    print("Multiclass + prob ERROR:", e)
