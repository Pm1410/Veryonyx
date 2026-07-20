# Model Evaluation & Threshold Framework

This document outlines the evaluation guidelines and thresholds for classifying and routing machine learning submodels and the meta-ensemble (`king_meta`) in the Neuronova trading system.

> [!IMPORTANT]
> **Primary Optimization Target: Precision-Edge Over Base Rate**  
> Do **not** optimize for F1-score as the primary target—doing so will actively mislead model selection. Precision-edge is where the system's edge and profitability lie. Recall controls execution frequency, and Macro F1/Accuracy should be treated as diagnostic sanity checks rather than active optimization targets.

---

## 1. Why F1 is the Wrong Optimization Target

Optimizing for F1-score penalizes low recall, which directly conflicts with selective, high-conviction trading. 

* **The Case of `BNB/node_ensemble-Up`**:
  * **Precision**: `0.354` vs. a `~27.0%` base rate (an edge of **+8.4pt**).
  * **Recall**: `9.0%` (fires rarely, but with high precision).
  * **F1-score**: `0.145` (looks poorly performing under standard F1 screens).
  * **Implication**: If models were screened by F1, this high-edge submodel would have been discarded. With 6 symbols and 96 bars/day, low recall simply means selective execution, which is highly desirable.

---

## 2. Submodel Target Thresholds
*Per symbol, per directional class (Down/Up). Do not apply these to the Neutral class.*

| Metric | Floor (Minimum) | Good / Target | Notes & Diagnostic Action |
| :--- | :--- | :--- | :--- |
| **Precision Edge** <br>`(prec − base rate)` | **≥ +3.0pt** | **+5.0pt to +8.0pt+** | Below `+3.0pt` is noise given non-IID labels. |
| **Prediction Share** <br>`(volume)` | **≥ 5.0%** | **8.0% to 15.0%** | Below `~3.0%` is statistically real but economically irrelevant (e.g., `DOGE/lstm`, `BNB/lstm`). |
| **Accuracy** | **Baseline + 5.0pt** | **Baseline + 8.0pt to 10.0pt** | Always evaluate against the symbol's majority class baseline. Raw accuracy is meaningless. |
| **Macro F1** | **≥ 0.34** | **≥ 0.38** | Diagnostic only. Do not optimize toward this metric. |
| **Neutral Recall** | — | — | Not a target. Sanity range: `base_rate` to `base_rate + 20.0pt`. Values `> 60%` while precision fails to clear baseline indicate class collapse. |

---

## 3. Strict Rules for `king_meta` (Meta-Learner)

The meta-learner must justify its computational and structural complexity by outperforming its components.

> [!WARNING]
> **The King-Meta Bar**  
> `king_meta` must beat the **best single subordinate's** precision-edge on a given directional class, not just the base rate. 

* **Current Status**: `king_meta` is not clearing the baseline on 5 out of 6 symbols.
* **Routing Action**: Do not feed `king_meta` predictions into the live bot for `BNB` or `BTC` until it outperforms `node_ensemble` and `tabnet_ensemble` directly. Instead, route signals directly to the best subordinate model.
* **Rule**: A meta-learner that cannot beat its best input is noise with extra steps.

---

## 4. Identifying "Best Possible Return Models"

A deployable, high-conviction model must satisfy:
1. **Precision Edge**: $\ge +5.0\text{pt}$
2. **Prediction Share**: $5.0\% - 8.0\%$
3. **Accuracy**: $\ge \text{Baseline} + 8.0\text{pt}$

### Current Deployable Candidates
Based on current out-of-fold metrics, only the following candidates clear this bar:
* **`BNB/node_ensemble-Up`**
* **`BTC/tabnet_ensemble-Up`**

> [!NOTE]
> Symbols like **AVAX**, **ETH**, and most models for **DOGE** are currently failing to clear these thresholds. This is not a threshold-tuning problem; it indicates a lack of underlying predictive signal in the submodel. For these symbols, do not attempt to adjust thresholds; instead, engineer stronger features or disable trading on these assets entirely.
