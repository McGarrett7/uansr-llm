# UANSR — Uncertainty-Aware Neuro-Symbolic Reasoning (reference implementation)

Code thực nghiệm cho paper `docs/MISNC.tex` (Section 5 — Experiments).
Môi trường đúng như paper: Python ≥ 3.10, NumPy, SciPy; không cần GPU (simulation có seed cố định).

## Cấu trúc

```
configs/
  paper_setting.json       # Setting Section 5: k=5, α=β=0.5, seed cố định, mẫu theo Table 2 (4/1, 4/1, 3/2)
  stochastic_setting.json  # Mô phỏng ngẫu nhiên có seed (5 seeds), T=0.7
  hf_llm.json              # (tuỳ chọn) LLM thật qua HuggingFace transformers
data/                      # factual / commonsense / arithmetic .jsonl, mỗi file 100 query (Table 1)
src/uansr/
  data/                    # xây dựng 3 dataset (Section 5.1)
  generation/              # (i) sinh mẫu: simulator.py (mặc định), hf_backend.py (tuỳ chọn)
  extraction.py            # (ii) trích xuất mệnh đề S → P, gom mệnh đề giống nhau
  uncertainty.py           # (iii) H, D, u = αH + βD, w = 1 − u
  semantic.py              # s_j (độ nhất quán ngữ nghĩa)
  algorithm.py             # (iv)+(v) Algorithm 1: Score = f·w + λs, argmax, K' = {(c*, u*, w*)}
  symbolic.py              # Toán tử Infer(K,u) Section 4.3: filtering τ, conflict resolution, propagation Ψ
  baselines.py             # Standard LLM, Self-consistency
  metrics.py               # Accuracy, Reliability, Consistency, Calibration, ECE (+ Brier)
  stats.py                 # Mean, Std, 95% CI (t / normal / bootstrap)
  experiment.py, reporting.py  # runner + xuất Table 1–4 (Markdown + LaTeX)
scripts/
  build_datasets.py  run_experiments.py  verify_paper_numbers.py  noise_sweep.py
tests/test_uansr.py        # 23 unit test (unittest, chạy được bằng pytest)
```

## Chạy

```bash
pip install -r requirements.txt            # hoặc: pip install -e .
python scripts/build_datasets.py           # tạo data/*.jsonl (tự động tạo nếu thiếu)
python scripts/run_experiments.py --config configs/paper_setting.json
python scripts/run_experiments.py --config configs/stochastic_setting.json
python scripts/verify_paper_numbers.py     # đối chiếu số liệu paper với công thức của paper
python scripts/noise_sweep.py              # độ bền khi 0..4/5 mẫu sai
python -m unittest discover -s tests -v

# Tuỳ chọn – LLM thật:
pip install -r requirements-llm.txt
python scripts/run_experiments.py --config configs/hf_llm.json
```

Output: `results/<name>/tables.md`, `tables.tex` (dán thẳng vào LaTeX), `config.json`,
`seed_<s>/metrics.json`, `seed_<s>/predictions.jsonl` (từng mẫu, ứng viên, f/H/D/u/w/s/Score).

## Ánh xạ paper → code

| Paper | Code |
|---|---|
| Table 1: 3 dataset × 100 query | `src/uansr/data/` (query đầu tiên mỗi bộ = ví dụ của paper: Eiffel→Paris/Berlin, milk→refrigerator/cabinet, 3+2→5/6) |
| k = 5, α = β = 0.5 | `configs/*.json` → `UANSRConfig` |
| Pipeline (i)–(v) Section 5.2 | `generation` → `extraction` → `uncertainty` → `algorithm` (scoring + filtering τ) → `K'` |
| Algorithm 1, dòng 5–11 | `UANSR.score_candidates` |
| Algorithm 1, dòng 12–13 | `UANSR.select`, `UANSR.run` |
| Baselines | `baselines.standard_llm`, `baselines.self_consistency` |
| Metrics + ECE | `metrics.py` |
| Table 4 (Mean/Std/95% CI) | `experiment.overall_summary`, `stats.summarize` |
| Fixed seed khi mô phỏng | `SimulatedLLM`: RNG = f(seed, qid), độc lập thứ tự chạy |

## Những điểm paper không nêu cụ thể (giả định, đều chỉnh được trong config)

| Điểm | Giả định trong code |
|---|---|
| λ trong Score = f·w + λs | `lam = 0.5` |
| Cách tính H_j | Mặc định `"sample"` (Algorithm 1: entropy trên phân phối mẫu, chuẩn hoá ln k); tuỳ chọn `"token"` (Section 4.2: entropy token-level, top-K = 20, chuẩn hoá ln K) |
| s_j | trung bình độ tương đồng giữa c_j và k mệnh đề mẫu (trùng = 1; text: cosine char-trigram; số: 1 − \|a−b\|/max(\|a\|,\|b\|,1)) |
| Reliability | precision của K' (đúng / số query có trả lời); = accuracy khi không abstain |
| Consistency | tỉ lệ query mà output cuối trùng mệnh đề đa số của k mẫu; Standard LLM = "--" |
| Calibration | trung bình (w nếu đúng, 1 − w nếu sai) → bằng mean(w) khi accuracy = 1 (khớp cách ra 0.924) |
| ECE | 10 bin đều |
| Standard LLM | greedy decode; độ tin cậy ngầm = 1.0 ("Overconfident") |
| Self-consistency | majority vote trên cùng k mẫu, hoà → mẫu xuất hiện trước |
| Simulator `pattern` | mỗi query có đúng thành phần mẫu như Table 2 (4/1, 4/1, 3/2), thứ tự xáo theo seed |
| Simulator `stochastic` | π_gold ~ Beta(a,b), phần còn lại ~ Dirichlet; mẫu ~ Cat(π^(1/T)) |

## Đối chiếu với số liệu paper (`scripts/verify_paper_numbers.py`)

- **Tái lập được:** Calibration mean 0.924 và ECE 0.076 tính từ các giá trị w (0.95, 0.95, 0.872) in trong Table 2.
- **Không tái lập được từ công thức đã nêu:**
  - u = 0.05 cho trường hợp 4/1: với β = 0.5, D = 1 − f = 0.2 thì riêng βD đã bằng 0.10 > 0.05.
  - u = 0.128 cho 3/2: tối thiểu βD = 0.20.
  - Std 0.038 và CI [0.880, 0.968]: từ 3 giá trị w, std = 0.0368 (ddof=0) hoặc 0.0450 (ddof=1); CI kiểu z = [0.882, 0.966] hoặc [0.873, 0.975]; CI kiểu t (n = 3) rộng hơn nhiều.
- Với đúng công thức của paper (`paper_setting`, λ = 0.5, H dạng sample): accuracy/reliability/consistency đều 1.00 như paper;
  u = 0.255 / 0.255 / 0.409, calibration trung bình = 0.693 (không phải 0.924).
