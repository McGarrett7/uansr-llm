# Results: llm/deepseek-v4.1-flash

- backend: `{'type': 'api', 'scenario': 'pattern', 'temperature': 0.7, 'top_k_vocab': 20, 'base_url': 'https://inference.14092005.xyz/openai/v1', 'model': 'deepseek-ai/DeepSeek-V4.1-Flash-1017', 'top_p': 1.0, 'max_tokens': 12, 'logprobs': False, 'top_logprobs': 20, 'api_key_env': 'UANSR_API_KEY', 'cache_dir': 'cache/api', 'extra_body': {'enable_thinking': False}, 'workers': 6}`
- k = 5, UANSR params: `{'alpha': 0.5, 'beta': 0.5, 'lam': 0.5, 'entropy_source': 'sample', 'token_entropy_agg': 'max', 'tau': None}`
- seeds: [42] (Tables 1-5 use seed 42)
- runtime (seed 42): 2427.28 s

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
| Commonsense | 5 Refrigerator | refrigerator | 0.000 | 1.000 | 1.0 | 1.000 |
| Arithmetic | 5 Correct / 0 Incorrect | 5 | 0.000 | 1.000 | 1.0 | 1.000 |

## Dataset-level results of UANSR

| Task | #Queries | Accuracy | mean u | mean w | Calibration | ECE |
|---|---|---|---|---|---|---|
| Factual | 100 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| Commonsense | 100 | 0.960 | 0.019 | 0.981 | 0.941 | 0.059 |
| Arithmetic | 100 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |

## Comparison with Baseline Methods

| Method | Accuracy | Reliability | Consistency | Calibration |
|---|---|---|---|---|
| Standard LLM | 0.98 | 0.98 | -- | Overconfident |
| Self-consistency | 0.99 | 0.99 | 1.00 | Not modeled |
| UANSR | 0.99 | 0.99 | 1.00 | 0.980 |

## Extended comparison (all methods and ablations, pooled over tasks)

| Method | Confidence | Accuracy | Reliability | Consistency | Calibration | ECE | Brier | Sample agreement |
|---|---|---|---|---|---|---|---|---|
| Standard LLM | implicit 1.0 | 0.977 | 0.977 | -- | 0.977 | 0.023 | 0.023 | -- |
| Self-consistency | not modelled | 0.987 | 0.987 | 1.000 | -- | -- | -- | 0.994 |
| UANSR | w = 1 - u | 0.987 | 0.987 | 1.000 | 0.980 | 0.020 | 0.017 | 0.994 |
| UANSR (lambda = 0) | w = 1 - u | 0.987 | 0.987 | 1.000 | 0.980 | 0.020 | 0.017 | 0.994 |
| UANSR (alpha=1, beta=0) | w = 1 - u | 0.983 | 0.983 | 0.997 | 0.982 | 0.018 | 0.015 | 0.994 |
| UANSR (alpha=0, beta=1) | w = 1 - u | 0.987 | 0.987 | 1.000 | 0.981 | 0.019 | 0.016 | 0.994 |
| UANSR + filtering (tau = 0.5) | w = 1 - u | 0.983 | 0.987 | 1.000 | 0.983 | 0.017 | 0.015 | 0.994 |
| UANSR-Infer (Sec. 4.3 operator) | w = 1 - u | 0.987 | 0.987 | 1.000 | 0.980 | 0.020 | 0.017 | 0.994 |

## Overall Performance with Confidence Interval (UANSR)

| Metric | Mean | Std | 95% CI |
|---|---|---|---|
| Accuracy (unit = task, n=3) | 0.987 | 0.023 | [0.929, 1.044] |
| Calibration (unit = task, n=3) | 0.980 | 0.034 | [0.895, 1.065] |
| ECE (mean over tasks) | 0.020 | -- | -- |
| Accuracy (unit = query, n=300) | 0.987 | 0.115 | [0.974, 1.000] |
| Calibration (unit = query, n=300) | 0.980 | 0.128 | [0.966, 0.995] |
| ECE (pooled) | 0.020 | -- | -- |

## Per-task results of all methods

| Method | Task | Accuracy | Reliability | Consistency | Calibration | ECE |
|---|---|---|---|---|---|---|
| Standard LLM | Factual | 1.000 | 1.000 | -- | 1.000 | 0.000 |
| Standard LLM | Commonsense | 0.930 | 0.930 | -- | 0.930 | 0.070 |
| Standard LLM | Arithmetic | 1.000 | 1.000 | -- | 1.000 | 0.000 |
| Self-consistency | Factual | 1.000 | 1.000 | 1.000 | -- | -- |
| Self-consistency | Commonsense | 0.960 | 0.960 | 1.000 | -- | -- |
| Self-consistency | Arithmetic | 1.000 | 1.000 | 1.000 | -- | -- |
| UANSR | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR | Commonsense | 0.960 | 0.960 | 1.000 | 0.941 | 0.059 |
| UANSR | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (lambda = 0) | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (lambda = 0) | Commonsense | 0.960 | 0.960 | 1.000 | 0.941 | 0.059 |
| UANSR (lambda = 0) | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (alpha=1, beta=0) | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (alpha=1, beta=0) | Commonsense | 0.950 | 0.950 | 0.990 | 0.946 | 0.054 |
| UANSR (alpha=1, beta=0) | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (alpha=0, beta=1) | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR (alpha=0, beta=1) | Commonsense | 0.960 | 0.960 | 1.000 | 0.942 | 0.058 |
| UANSR (alpha=0, beta=1) | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR + filtering (tau = 0.5) | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR + filtering (tau = 0.5) | Commonsense | 0.950 | 0.960 | 1.000 | 0.947 | 0.053 |
| UANSR + filtering (tau = 0.5) | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR-Infer (Sec. 4.3 operator) | Factual | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| UANSR-Infer (Sec. 4.3 operator) | Commonsense | 0.960 | 0.960 | 1.000 | 0.941 | 0.059 |
| UANSR-Infer (Sec. 4.3 operator) | Arithmetic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
