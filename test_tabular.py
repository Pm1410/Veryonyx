from pytorch_tabular.models.node.config import NodeConfig

try:
    cfg = NodeConfig(task="classification", metrics=["accuracy"], metrics_params=[{"task":"multiclass", "num_classes": 3, "top_k": 1}])
    print("SUCCESS: metrics=accuracy")
except Exception as e:
    print("ERROR with accuracy:", e)

try:
    cfg = NodeConfig(task="classification", metrics=["accuracy"], metrics_prob_input=[True])
    print("SUCCESS: metrics_prob_input")
except Exception as e:
    print("ERROR with metrics_prob_input:", e)

try:
    cfg = NodeConfig(task="classification", metrics=["accuracy"], metrics_params=[{}])
    print("SUCCESS: metrics_params=[{}]")
except Exception as e:
    print("ERROR with metrics_params:", e)

try:
    cfg = NodeConfig(task="classification", metrics=None)
    print("SUCCESS: metrics=None works")
except Exception as e:
    print("ERROR with None:", e)
