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
| Cách tính H_j | Mặc định `"sample"` (Algorithm 1: entropy trên phân phối mẫu, chuẩn hoá ln k); tuỳ chọn `"token"` (Section 4.2: entropy token-level, top-K = 20, chuẩn hoá ln K, gộp theo token bằng `max` vì `mean` thiên vị đáp án nhiều token) |
| s_j | trung bình độ tương đồng giữa c_j và k mệnh đề mẫu (trùng = 1; text: cosine char-trigram; hai số khác nhau = 0). Không cho điểm "gần đúng" với số: distractor số học được dựng đối xứng quanh gold (gold±1, gold±10) nên điểm gần đúng sẽ làm lộ gold khi các mẫu hoà phiếu. Biến thể cũ: `semantic.similarity_with_numeric_closeness` |
| Reliability | precision của K' (đúng / số query có trả lời); = accuracy khi không abstain |
| Consistency | tỉ lệ query mà output cuối trùng mệnh đề đa số của k mẫu; Standard LLM = "--" |
| Calibration | trung bình (w nếu đúng, 1 − w nếu sai) → bằng mean(w) khi accuracy = 1 (khớp cách ra 0.924) |
| ECE | 10 bin đều |
| Standard LLM | 1 output duy nhất; độ tin cậy ngầm = 1.0 ("Overconfident"). Simulator: `greedy_mode` = `"gold"` (pattern, như paper), `"sample"` (stochastic: 1 mẫu ở T_g = 0.3, RNG riêng) hoặc `"oracle"` (argmax π — **không công bằng**, chỉ để đối chiếu) |
| Self-consistency | majority vote trên cùng k mẫu, hoà → mẫu xuất hiện trước |
| Simulator `pattern` | mỗi query có đúng thành phần mẫu như Table 2 (4/1, 4/1, 3/2), thứ tự xáo theo seed |
| Simulator `stochastic` | π_gold ~ Beta(a,b), phần còn lại ~ Dirichlet; mẫu ~ Cat(π^(1/T)) |
| Trích xuất mệnh đề | khớp nguyên dòng với alias → nếu không khớp, tìm alias xuất hiện sớm nhất trong câu ("The city of Paris", "Paris is the answer"); số: chữ số hoặc số bằng chữ ghép ("thirty-five", "one hundred and twenty") |
| HF backend | seed theo (seed, qid); entropy/log-prob tính trên logits gốc (`output_logits`), chỉ trên các token của đáp án (bỏ "The answer is", dấu câu cuối); `top_k = 0`, `repetition_penalty = 1.0` ghi đè mặc định trong `generation_config` của model |

## Đối chiếu với số liệu paper (`scripts/verify_paper_numbers.py`)

- **Tái lập được:** Calibration mean 0.924 và ECE 0.076 tính từ các giá trị w (0.95, 0.95, 0.872) in trong Table 2.
- **Không tái lập được từ công thức đã nêu:**
  - u = 0.05 cho trường hợp 4/1: với β = 0.5, D = 1 − f = 0.2 thì riêng βD đã bằng 0.10 > 0.05.
  - u = 0.128 cho 3/2: tối thiểu βD = 0.20.
  - Std 0.038 và CI [0.880, 0.968]: từ 3 giá trị w, std = 0.0368 (ddof=0) hoặc 0.0450 (ddof=1); CI kiểu z = [0.882, 0.966] hoặc [0.873, 0.975]; CI kiểu t (n = 3) rộng hơn nhiều.
- Với đúng công thức của paper (`simulation/controlled`, λ = 0.5, H dạng sample): accuracy/reliability/consistency đều 1.00 như paper;
  u = 0.255 / 0.255 / 0.409, calibration trung bình = 0.693 (không phải 0.924).

## Giới hạn cần biết khi viết paper

- **`simulation/controlled` chỉ là sanity check.** Gold luôn chiếm đa số và Standard LLM luôn trả gold (`greedy_mode = "gold"`),
  nên mọi phương pháp đều đúng 100% theo cách dựng. Setting này không chứng minh UANSR tốt hơn baseline;
  ở Table 3b của nó, Standard LLM còn có calibration 1.000 / ECE 0.000.
- **`simulation/stochastic` (5 seeds):** Standard LLM 0.944 ± 0.006, Self-consistency 0.933 ± 0.011,
  UANSR 0.933 ± 0.011. Consistency của UANSR = 1.000, tức đáp án của UANSR trùng majority vote ở mọi query:
  phần UANSR đóng góp thêm là độ tin cậy w (calibration 0.821, ECE 0.112), không phải accuracy.
- **Noise sweep:** khi đa số mẫu sai thì cả SC và UANSR đều sai (độ tin cậy w không đổi chiều theo).
  Các dòng "spread" có n < 300 chỉ dùng query có đủ distractor (xem `n_per_task` trong `results/simulation/noise_sweep.json`).
- **Metric:** Consistency của Self-consistency luôn = 1 theo định nghĩa. "Calibration" ở đây = 1 − mean|correct − w|,
  không phải định nghĩa chuẩn; nên báo kèm ECE và Brier (có trong Table 3b).
- Số liệu cho kết luận chính nên lấy từ LLM thật (`configs/llm/qwen2.5-0.5b.json`), không chỉ từ simulator.
