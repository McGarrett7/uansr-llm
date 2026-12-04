# Results: simulation/controlled

- backend: `{'type': 'simulator', 'scenario': 'pattern', 'temperature': 1.0, 'top_k_vocab': 20, 'greedy_mode': 'gold', 'profiles': {'factual': {'pattern': [4, 1]}, 'commonsense': {'pattern': [4, 1]}, 'arithmetic': {'pattern': [3, 2]}}}`
- k = 5, UANSR params: `{'alpha': 0.5, 'beta': 0.5, 'lam': 0.5, 'entropy_source': 'sample', 'token_entropy_agg': 'max', 'tau': None}`
- seeds: [42] (Tables 1-5 use seed 42)
- runtime (seed 42): 0.78 s

## Dataset Description

| Dataset | Task Type | #Queries | Output Space | Uncertainty Type |
|---|---|---|---|---|
| Factual | Knowledge Verification | 100 | Finite (Entities) | Hallucination |
| Commonsense | Everyday Reasoning | 100 | Open-ended | Ambiguity |
| Arithmetic | Deterministic Reasoning | 100 | Finite (Numeric) | Conflict |

## Experimental Results of UANSR (representative query per task)

| Task | Samples | Final Output | u | w | Accuracy | Calibration |
|---|---|---|---|---|---|---|
| Factual | 4 Paris / 1 Berlin | Paris | 0.255 | 0.745 | 1.0 | 0.745 |
| Commonsense | 4 Refrigerator / 1 Cabinet | refrigerator | 0.255 | 0.745 | 1.0 | 0.745 |
| Arithmetic | 3 Correct / 2 Incorrect (6) | 5 | 0.409 | 0.591 | 1.0 | 0.591 |

## Dataset-level results of UANSR

| Task | #Queries | Accuracy | mean u | mean w | Calibration | ECE |
|---|---|---|---|---|---|---|
| Factual | 100 | 1.000 | 0.255 | 0.745 | 0.745 | 0.255 |
| Commonsense | 100 | 1.000 | 0.255 | 0.745 | 0.745 | 0.255 |
| Arithmetic | 100 | 1.000 | 0.409 | 0.591 | 0.591 | 0.409 |

## Comparison with Baseline Methods

| Method | Accuracy | Reliability | Consistency | Calibration |
|---|---|---|---|---|
| Standard LLM | 1.00 | 1.00 | -- | Overconfident |
| Self-consistency | 1.00 | 1.00 | 1.00 | Not modeled |
| UANSR | 1.00 | 1.00 | 1.00 | 0.693 |

## Extended comparison (all methods and ablations, pooled over tasks)

| Method | Confidence | Accuracy | Reliability | Consistency | Calibration | ECE | Brier | Sample agreement |
|---|---|---|---|---|---|---|---|---|
| Standard LLM | implicit 1.0 | 1.000 | 1.000 | -- | 1.000 | 0.000 | 0.000 | -- |
| Self-consistency | not modelled | 1.000 | 1.000 | 1.000 | -- | -- | -- | 0.733 |
| UANSR | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.693 | 0.307 | 0.099 | 0.733 |
| UANSR (token entropy, Sec. 4.2) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.751 | 0.249 | 0.066 | 0.733 |
| UANSR (lambda = 0) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.693 | 0.307 | 0.099 | 0.733 |
| UANSR (alpha=1, beta=0) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.653 | 0.347 | 0.123 | 0.733 |
| UANSR (alpha=0, beta=1) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.733 | 0.267 | 0.080 | 0.733 |
| UANSR + filtering (tau = 0.5) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.693 | 0.307 | 0.099 | 0.733 |
| UANSR-Infer (Sec. 4.3 operator) | w = 1 - u | 1.000 | 1.000 | 1.000 | 0.693 | 0.307 | 0.099 | 0.733 |

## Overall Performance with Confidence Interval (UANSR)

| Metric | Mean | Std | 95% CI |
|---|---|---|---|
| Accuracy (unit = task, n=3) | 1.000 | 0.000 | [1.000, 1.000] |
| Calibration (unit = task, n=3) | 0.693 | 0.089 | [0.473, 0.914] |
| ECE (mean over tasks) | 0.307 | -- | -- |
| Accuracy (unit = query, n=300) | 1.000 | 0.000 | [1.000, 1.000] |
| Calibration (unit = query, n=300) | 0.693 | 0.073 | [0.685, 0.702] |
| ECE (pooled) | 0.307 | -- | -- |

## Per-task results of all methods

| Method | Task | Accuracy | Reliability | Consistency | Calibration | ECE |
|---|---|---|---|---|---|---|
| Standard LLM | Factual | 1.000 | 1.000 | -- | 1.000 | 0.000 |
| Standard LLM | Commonsense | 1.000 | 1.000 | -- | 1.000 | 0.000 |
| Standard LLM | Arithmetic | 1.000 | 1.000 | -- | 1.000 | 0.000 |
| Self-consistency | Factual | 1.000 | 1.000 | 1.000 | -- | -- |
| Self-consistency | Commonsense | 1.000 | 1.000 | 1.000 | -- | -- |
| Self-consistency | Arithmetic | 1.000 | 1.000 | 1.000 | -- | -- |
| UANSR | Factual | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR | Commonsense | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR | Arithmetic | 1.000 | 1.000 | 1.000 | 0.591 | 0.409 |
| UANSR (token entropy, Sec. 4.2) | Factual | 1.000 | 1.000 | 1.000 | 0.793 | 0.207 |
| UANSR (token entropy, Sec. 4.2) | Commonsense | 1.000 | 1.000 | 1.000 | 0.793 | 0.207 |
| UANSR (token entropy, Sec. 4.2) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.665 | 0.335 |
| UANSR (lambda = 0) | Factual | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR (lambda = 0) | Commonsense | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR (lambda = 0) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.591 | 0.409 |
| UANSR (alpha=1, beta=0) | Factual | 1.000 | 1.000 | 1.000 | 0.689 | 0.311 |
| UANSR (alpha=1, beta=0) | Commonsense | 1.000 | 1.000 | 1.000 | 0.689 | 0.311 |
| UANSR (alpha=1, beta=0) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.582 | 0.418 |
| UANSR (alpha=0, beta=1) | Factual | 1.000 | 1.000 | 1.000 | 0.800 | 0.200 |
| UANSR (alpha=0, beta=1) | Commonsense | 1.000 | 1.000 | 1.000 | 0.800 | 0.200 |
| UANSR (alpha=0, beta=1) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.600 | 0.400 |
| UANSR + filtering (tau = 0.5) | Factual | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR + filtering (tau = 0.5) | Commonsense | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR + filtering (tau = 0.5) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.591 | 0.409 |
| UANSR-Infer (Sec. 4.3 operator) | Factual | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR-Infer (Sec. 4.3 operator) | Commonsense | 1.000 | 1.000 | 1.000 | 0.745 | 0.255 |
| UANSR-Infer (Sec. 4.3 operator) | Arithmetic | 1.000 | 1.000 | 1.000 | 0.591 | 0.409 |
