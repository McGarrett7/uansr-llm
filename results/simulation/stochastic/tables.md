# Results: simulation/stochastic

- backend: `{'type': 'simulator', 'scenario': 'stochastic', 'temperature': 0.7, 'top_k_vocab': 20, 'greedy_mode': 'sample', 'greedy_temperature': 0.3, 'profiles': {'factual': {'beta_a': 8.0, 'beta_b': 2.0}, 'commonsense': {'beta_a': 8.0, 'beta_b': 2.0, 'primary_conc': 4.0}, 'arithmetic': {'beta_a': 6.0, 'beta_b': 4.0}}}`
- k = 5, UANSR params: `{'alpha': 0.5, 'beta': 0.5, 'lam': 0.5, 'entropy_source': 'sample', 'token_entropy_agg': 'max', 'tau': None}`
- seeds: [42, 43, 44, 45, 46] (Tables 1-5 use seed 42)
- runtime (seed 42): 0.83 s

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
| Arithmetic | 4 Correct / 1 Incorrect (15) | 5 | 0.255 | 0.745 | 1.0 | 0.745 |

## Dataset-level results of UANSR

| Task | #Queries | Accuracy | mean u | mean w | Calibration | ECE |
|---|---|---|---|---|---|---|
| Factual | 100 | 0.960 | 0.138 | 0.862 | 0.861 | 0.098 |
| Commonsense | 100 | 0.960 | 0.122 | 0.878 | 0.871 | 0.082 |
| Arithmetic | 100 | 0.840 | 0.283 | 0.717 | 0.717 | 0.123 |

## Comparison with Baseline Methods

| Method | Accuracy | Reliability | Consistency | Calibration |
|---|---|---|---|---|
| Standard LLM | 0.95 | 0.95 | -- | Overconfident |
| Self-consistency | 0.92 | 0.92 | 1.00 | Not modeled |
| UANSR | 0.92 | 0.92 | 1.00 | 0.816 |

## Extended comparison (all methods and ablations, pooled over tasks)

| Method | Confidence | Accuracy | Reliability | Consistency | Calibration | ECE | Brier | Sample agreement |
|---|---|---|---|---|---|---|---|---|
| Standard LLM | implicit 1.0 | 0.953 | 0.953 | -- | 0.953 | 0.047 | 0.047 | -- |
| Self-consistency | not modelled | 0.920 | 0.920 | 1.000 | -- | -- | -- | 0.844 |
| UANSR | w = 1 - u | 0.920 | 0.920 | 1.000 | 0.816 | 0.101 | 0.076 | 0.844 |
| UANSR (token entropy, Sec. 4.2) | w = 1 - u | 0.917 | 0.917 | 0.983 | 0.801 | 0.125 | 0.067 | 0.844 |
| UANSR (lambda = 0) | w = 1 - u | 0.920 | 0.920 | 1.000 | 0.816 | 0.101 | 0.076 | 0.844 |
| UANSR (alpha=1, beta=0) | w = 1 - u | 0.920 | 0.920 | 1.000 | 0.797 | 0.126 | 0.090 | 0.844 |
| UANSR (alpha=0, beta=1) | w = 1 - u | 0.920 | 0.920 | 1.000 | 0.835 | 0.076 | 0.066 | 0.844 |
| UANSR + filtering (tau = 0.5) | w = 1 - u | 0.900 | 0.941 | 1.000 | 0.830 | 0.100 | 0.068 | 0.844 |
| UANSR-Infer (Sec. 4.3 operator) | w = 1 - u | 0.920 | 0.920 | 1.000 | 0.816 | 0.101 | 0.076 | 0.844 |

## Overall Performance with Confidence Interval (UANSR)

| Metric | Mean | Std | 95% CI |
|---|---|---|---|
| Accuracy (unit = task, n=3) | 0.920 | 0.069 | [0.748, 1.092] |
| Calibration (unit = task, n=3) | 0.816 | 0.086 | [0.602, 1.030] |
| ECE (mean over tasks) | 0.101 | -- | -- |
| Accuracy (unit = query, n=300) | 0.920 | 0.272 | [0.889, 0.951] |
| Calibration (unit = query, n=300) | 0.816 | 0.207 | [0.792, 0.839] |
| ECE (pooled) | 0.101 | -- | -- |

## Per-task results of all methods

| Method | Task | Accuracy | Reliability | Consistency | Calibration | ECE |
|---|---|---|---|---|---|---|
| Standard LLM | Factual | 0.970 | 0.970 | -- | 0.970 | 0.030 |
| Standard LLM | Commonsense | 0.950 | 0.950 | -- | 0.950 | 0.050 |
| Standard LLM | Arithmetic | 0.940 | 0.940 | -- | 0.940 | 0.060 |
| Self-consistency | Factual | 0.960 | 0.960 | 1.000 | -- | -- |
| Self-consistency | Commonsense | 0.960 | 0.960 | 1.000 | -- | -- |
| Self-consistency | Arithmetic | 0.840 | 0.840 | 1.000 | -- | -- |
| UANSR | Factual | 0.960 | 0.960 | 1.000 | 0.861 | 0.098 |
| UANSR | Commonsense | 0.960 | 0.960 | 1.000 | 0.871 | 0.082 |
| UANSR | Arithmetic | 0.840 | 0.840 | 1.000 | 0.717 | 0.123 |
| UANSR (token entropy, Sec. 4.2) | Factual | 0.960 | 0.960 | 1.000 | 0.849 | 0.101 |
| UANSR (token entropy, Sec. 4.2) | Commonsense | 0.960 | 0.960 | 1.000 | 0.850 | 0.096 |
| UANSR (token entropy, Sec. 4.2) | Arithmetic | 0.830 | 0.830 | 0.950 | 0.703 | 0.178 |
| UANSR (lambda = 0) | Factual | 0.960 | 0.960 | 1.000 | 0.861 | 0.098 |
| UANSR (lambda = 0) | Commonsense | 0.960 | 0.960 | 1.000 | 0.871 | 0.082 |
| UANSR (lambda = 0) | Arithmetic | 0.840 | 0.840 | 1.000 | 0.717 | 0.123 |
| UANSR (alpha=1, beta=0) | Factual | 0.960 | 0.960 | 1.000 | 0.844 | 0.118 |
| UANSR (alpha=1, beta=0) | Commonsense | 0.960 | 0.960 | 1.000 | 0.853 | 0.100 |
| UANSR (alpha=1, beta=0) | Arithmetic | 0.840 | 0.840 | 1.000 | 0.695 | 0.160 |
| UANSR (alpha=0, beta=1) | Factual | 0.960 | 0.960 | 1.000 | 0.878 | 0.078 |
| UANSR (alpha=0, beta=1) | Commonsense | 0.960 | 0.960 | 1.000 | 0.888 | 0.064 |
| UANSR (alpha=0, beta=1) | Arithmetic | 0.840 | 0.840 | 1.000 | 0.738 | 0.086 |
| UANSR + filtering (tau = 0.5) | Factual | 0.950 | 0.969 | 1.000 | 0.868 | 0.097 |
| UANSR + filtering (tau = 0.5) | Commonsense | 0.960 | 0.960 | 1.000 | 0.871 | 0.082 |
| UANSR + filtering (tau = 0.5) | Arithmetic | 0.790 | 0.888 | 1.000 | 0.742 | 0.124 |
| UANSR-Infer (Sec. 4.3 operator) | Factual | 0.960 | 0.960 | 1.000 | 0.861 | 0.098 |
| UANSR-Infer (Sec. 4.3 operator) | Commonsense | 0.960 | 0.960 | 1.000 | 0.871 | 0.082 |
| UANSR-Infer (Sec. 4.3 operator) | Arithmetic | 0.840 | 0.840 | 1.000 | 0.717 | 0.123 |

## Mean ± std across 5 seeds

| Method | Accuracy | Reliability | Consistency | Calibration | ECE |
|---|---|---|---|---|---|
| Standard LLM | 0.944 ± 0.006 | 0.944 ± 0.006 | -- | 0.944 ± 0.006 | 0.056 ± 0.006 |
| Self-consistency | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | -- | -- |
| UANSR | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | 0.821 ± 0.008 | 0.112 ± 0.016 |
| UANSR (token entropy, Sec. 4.2) | 0.931 ± 0.009 | 0.931 ± 0.009 | 0.985 ± 0.004 | 0.805 ± 0.006 | 0.124 ± 0.005 |
| UANSR (lambda = 0) | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | 0.821 ± 0.008 | 0.112 ± 0.016 |
| UANSR (alpha=1, beta=0) | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | 0.802 ± 0.010 | 0.135 ± 0.016 |
| UANSR (alpha=0, beta=1) | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | 0.840 ± 0.007 | 0.087 ± 0.015 |
| UANSR + filtering (tau = 0.5) | 0.915 ± 0.010 | 0.950 ± 0.007 | 1.000 ± 0.000 | 0.834 ± 0.010 | 0.109 ± 0.013 |
| UANSR-Infer (Sec. 4.3 operator) | 0.933 ± 0.011 | 0.933 ± 0.011 | 1.000 ± 0.000 | 0.821 ± 0.008 | 0.112 ± 0.016 |
