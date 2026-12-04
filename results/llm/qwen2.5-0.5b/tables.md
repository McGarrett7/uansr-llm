# Results: llm/qwen2.5-0.5b

- backend: `{'type': 'hf', 'scenario': 'pattern', 'temperature': 0.7, 'top_k_vocab': 20, 'model_name': 'Qwen/Qwen2.5-0.5B-Instruct', 'top_p': 1.0, 'top_k': 0, 'repetition_penalty': 1.0, 'max_new_tokens': 12}`
- k = 5, UANSR params: `{'alpha': 0.5, 'beta': 0.5, 'lam': 0.5, 'entropy_source': 'sample', 'token_entropy_agg': 'max', 'tau': None}`
- seeds: [42] (Tables 1-5 use seed 42)
- runtime (seed 42): 352.72 s

## Dataset Description

| Dataset | Task Type | #Queries | Output Space | Uncertainty Type |
|---|---|---|---|---|
| Factual | Knowledge Verification | 100 | Finite (Entities) | Hallucination |
| Commonsense | Everyday Reasoning | 100 | Open-ended | Ambiguity |
| Arithmetic | Deterministic Reasoning | 100 | Finite (Numeric) | Conflict |

## Experimental Results of UANSR (representative query per task)

| Task | Samples | Final Output | u | w | Accuracy | Calibration |
|---|---|---|---|---|---|---|
| Factual | 5 Paris | Paris | 0.000 | 1.000 | 1.0 | 1.000 |
| Commonsense | 1 Milk is stored in refrigerated containers / 1 Cow s milk tank / 1 <unparsed> / 1 Cabinet / 1 Refrigerator | milk is stored in refrigerated containers | 0.900 | 0.100 | 0.0 | 0.900 |
| Arithmetic | 5 Correct / 0 Incorrect | 5 | 0.000 | 1.000 | 1.0 | 1.000 |

## Dataset-level results of UANSR

| Task | #Queries | Accuracy | mean u | mean w | Calibration | ECE |
|---|---|---|---|---|---|---|
| Factual | 100 | 0.820 | 0.171 | 0.829 | 0.844 | 0.051 |
| Commonsense | 100 | 0.560 | 0.426 | 0.574 | 0.661 | 0.104 |
| Arithmetic | 100 | 0.630 | 0.213 | 0.787 | 0.682 | 0.162 |

## Comparison with Baseline Methods

| Method | Accuracy | Reliability | Consistency | Calibration |
|---|---|---|---|---|
| Standard LLM | 0.66 | 0.67 | -- | Overconfident |
| Self-consistency | 0.67 | 0.67 | 1.00 | Not modeled |
| UANSR | 0.67 | 0.67 | 0.96 | 0.729 |

## Extended comparison (all methods and ablations, pooled over tasks)

| Method | Confidence | Accuracy | Reliability | Consistency | Calibration | ECE | Brier | Sample agreement |
|---|---|---|---|---|---|---|---|---|
| Standard LLM | implicit 1.0 | 0.660 | 0.667 | -- | 0.667 | 0.333 | 0.333 | -- |
| Self-consistency | not modelled | 0.673 | 0.673 | 1.000 | -- | -- | -- | 0.768 |
| UANSR | w = 1 - u | 0.670 | 0.670 | 0.957 | 0.729 | 0.070 | 0.156 | 0.768 |
| UANSR (token entropy, Sec. 4.2) | w = 1 - u | 0.677 | 0.677 | 0.953 | 0.669 | 0.021 | 0.164 | 0.768 |
| UANSR (lambda = 0) | w = 1 - u | 0.673 | 0.673 | 1.000 | 0.726 | 0.066 | 0.159 | 0.768 |
| UANSR (alpha=1, beta=0) | w = 1 - u | 0.670 | 0.670 | 0.957 | 0.734 | 0.090 | 0.158 | 0.768 |
| UANSR (alpha=0, beta=1) | w = 1 - u | 0.670 | 0.670 | 0.957 | 0.725 | 0.098 | 0.160 | 0.768 |
| UANSR + filtering (tau = 0.5) | w = 1 - u | 0.627 | 0.780 | 1.000 | 0.748 | 0.075 | 0.155 | 0.768 |
| UANSR-Infer (Sec. 4.3 operator) | w = 1 - u | 0.673 | 0.673 | 1.000 | 0.726 | 0.066 | 0.159 | 0.768 |

## Overall Performance with Confidence Interval (UANSR)

| Metric | Mean | Std | 95% CI |
|---|---|---|---|
| Accuracy (unit = task, n=3) | 0.670 | 0.135 | [0.336, 1.004] |
| Calibration (unit = task, n=3) | 0.729 | 0.100 | [0.480, 0.978] |
| ECE (mean over tasks) | 0.106 | -- | -- |
| Accuracy (unit = query, n=300) | 0.670 | 0.471 | [0.616, 0.724] |
| Calibration (unit = query, n=300) | 0.729 | 0.288 | [0.696, 0.762] |
| ECE (pooled) | 0.070 | -- | -- |

## Per-task results of all methods

| Method | Task | Accuracy | Reliability | Consistency | Calibration | ECE |
|---|---|---|---|---|---|---|
| Standard LLM | Factual | 0.800 | 0.800 | -- | 0.800 | 0.200 |
| Standard LLM | Commonsense | 0.530 | 0.546 | -- | 0.546 | 0.454 |
| Standard LLM | Arithmetic | 0.650 | 0.650 | -- | 0.650 | 0.350 |
| Self-consistency | Factual | 0.820 | 0.820 | 1.000 | -- | -- |
| Self-consistency | Commonsense | 0.570 | 0.570 | 1.000 | -- | -- |
| Self-consistency | Arithmetic | 0.630 | 0.630 | 1.000 | -- | -- |
| UANSR | Factual | 0.820 | 0.820 | 0.970 | 0.844 | 0.051 |
| UANSR | Commonsense | 0.560 | 0.560 | 0.900 | 0.661 | 0.104 |
| UANSR | Arithmetic | 0.630 | 0.630 | 1.000 | 0.682 | 0.162 |
| UANSR (token entropy, Sec. 4.2) | Factual | 0.820 | 0.820 | 0.970 | 0.760 | 0.143 |
| UANSR (token entropy, Sec. 4.2) | Commonsense | 0.580 | 0.580 | 0.890 | 0.596 | 0.101 |
| UANSR (token entropy, Sec. 4.2) | Arithmetic | 0.630 | 0.630 | 1.000 | 0.651 | 0.133 |
| UANSR (lambda = 0) | Factual | 0.820 | 0.820 | 1.000 | 0.844 | 0.051 |
| UANSR (lambda = 0) | Commonsense | 0.570 | 0.570 | 1.000 | 0.653 | 0.094 |
| UANSR (lambda = 0) | Arithmetic | 0.630 | 0.630 | 1.000 | 0.682 | 0.162 |
| UANSR (alpha=1, beta=0) | Factual | 0.820 | 0.820 | 0.970 | 0.844 | 0.065 |
| UANSR (alpha=1, beta=0) | Commonsense | 0.560 | 0.560 | 0.900 | 0.671 | 0.111 |
| UANSR (alpha=1, beta=0) | Arithmetic | 0.630 | 0.630 | 1.000 | 0.686 | 0.169 |
| UANSR (alpha=0, beta=1) | Factual | 0.820 | 0.820 | 0.970 | 0.844 | 0.048 |
| UANSR (alpha=0, beta=1) | Commonsense | 0.560 | 0.560 | 0.900 | 0.652 | 0.132 |
| UANSR (alpha=0, beta=1) | Arithmetic | 0.630 | 0.630 | 1.000 | 0.678 | 0.186 |
| UANSR + filtering (tau = 0.5) | Factual | 0.790 | 0.898 | 1.000 | 0.872 | 0.041 |
| UANSR + filtering (tau = 0.5) | Commonsense | 0.490 | 0.754 | 1.000 | 0.649 | 0.135 |
| UANSR + filtering (tau = 0.5) | Arithmetic | 0.600 | 0.682 | 1.000 | 0.696 | 0.167 |
| UANSR-Infer (Sec. 4.3 operator) | Factual | 0.820 | 0.820 | 1.000 | 0.844 | 0.051 |
| UANSR-Infer (Sec. 4.3 operator) | Commonsense | 0.570 | 0.570 | 1.000 | 0.653 | 0.094 |
| UANSR-Infer (Sec. 4.3 operator) | Arithmetic | 0.630 | 0.630 | 1.000 | 0.682 | 0.162 |
