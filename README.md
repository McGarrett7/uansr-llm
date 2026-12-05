# UANSR — Uncertainty-Aware Neuro-Symbolic Reasoning (reference implementation)

Code thực nghiệm cho paper `docs/MISNC.tex` (Section 5 — Experiments). Thư mục `docs/` chỉ có ở máy local, không commit (xem `.gitignore`).
Môi trường đúng như paper: Python ≥ 3.10, NumPy, SciPy; không cần GPU (simulation có seed cố định).

## Cấu trúc

```
configs/
  simulation/
    controlled.json        # Setting Section 5: k=5, α=β=0.5, seed cố định, mẫu theo Table 2 (4/1, 4/1, 3/2)
    stochastic.json        # Mô phỏng ngẫu nhiên có seed (5 seeds), T=0.7
  llm/
    deepseek-v4.1-flash.json  # LLM thật qua API tương thích OpenAI
    qwen2.5-0.5b.json         # LLM thật chạy local qua HuggingFace transformers
data/                      # factual / commonsense / arithmetic .jsonl, mỗi file 100 query (Table 1)
results/                   # cùng cấu trúc với configs/ (results/<nhóm>/<tên>/)
  simulation/
    controlled/  stochastic/  noise_sweep.json
  llm/
    deepseek-v4.1-flash/  qwen2.5-0.5b/
cache/api/                 # cache response API (gitignore)
src/uansr/
  data/                    # xây dựng 3 dataset (Section 5.1)
  generation/              # (i) sinh mẫu: simulator.py (mặc định), hf_backend.py, api_backend.py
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
tests/test_uansr.py        # 35 unit test (unittest, chạy được bằng pytest)
```

## Chạy

```bash
pip install -r requirements.txt            # hoặc: pip install -e .
python scripts/build_datasets.py           # tạo data/*.jsonl (tự động tạo nếu thiếu)
python scripts/run_experiments.py --config configs/simulation/controlled.json
python scripts/run_experiments.py --config configs/simulation/stochastic.json
python scripts/verify_paper_numbers.py     # đối chiếu số liệu paper với công thức của paper
python scripts/noise_sweep.py              # độ bền khi 0..4/5 mẫu sai
python -m unittest discover -s tests -v

# Tuỳ chọn – LLM thật chạy local (HuggingFace):
pip install -r requirements-llm.txt
python scripts/run_experiments.py --config configs/llm/qwen2.5-0.5b.json

# Tuỳ chọn – LLM qua API tương thích OpenAI (DeepSeek-V4.1-Flash), không cần thư viện thêm:
export UANSR_API_KEY=...                   # PowerShell: $env:UANSR_API_KEY = "..."
python scripts/run_experiments.py --config configs/llm/deepseek-v4.1-flash.json
```

`configs/llm/deepseek-v4.1-flash.json` dùng đúng setting Section 5 (k = 5, α = β = 0.5, λ = 0.5, seed 42), chỉ thay simulator bằng LLM thật
(T = 0.7, top-p = 1.0, tối đa 12 token, `enable_thinking = false`; Standard LLM = 1 request ở T = 0).
API key chỉ đọc từ biến môi trường, không ghi vào file. Mọi response được cache ở `cache/api/` (đã gitignore),
nên chạy lại không tốn thêm request và cho đúng cùng mẫu. Endpoint này không trả `logprobs`,
nên ablation token entropy (Section 4.2) không có trong config này; tham số `seed` được gửi kèm nhưng
nhà cung cấp có thể không tôn trọng (cache là thứ đảm bảo tái lập).

Output: `results/<name>/tables.md`, `tables.tex` (dán thẳng vào LaTeX), `config.json`,
`seed_<s>/metrics.json`, `seed_<s>/predictions.jsonl` (đường dẫn: `results/<nhóm>/<tên>/`) (từng mẫu, ứng viên, f/H/D/u/w/s/Score).
