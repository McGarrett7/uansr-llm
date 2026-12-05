"""Kiểm tra những con số nào được báo cáo trong bài báo suy ra được từ các công thức đã nêu.

1. Các giá trị tổng hợp của Table 4 được tính lại từ các giá trị (u, w) in trong Table 2.
2. u được tính lại từ Algorithm 1 (u = alpha*H + beta*D, D = 1 - f, alpha = beta = 0.5)
   cho các thành phần sample in trong Table 2, theo cả hai cách hiểu entropy.
"""
import math

import numpy as np

from _bootstrap import ROOT  # noqa: F401
from uansr.metrics import expected_calibration_error
from uansr.stats import summarize
from uansr.uncertainty import sample_entropy, uncertainty_score

PAPER_T2 = {  # task: (pattern, u được báo cáo, w được báo cáo, calibration được báo cáo)
    "Factual": ([4, 1], 0.05, 0.95, 0.95),
    "Commonsense": ([4, 1], 0.05, 0.95, 0.95),
    "Arithmetic": ([3, 2], 0.128, 0.872, 0.872),
}
PAPER_T4 = {"calibration_mean": 0.924, "calibration_std": 0.038,
            "calibration_ci": (0.880, 0.968), "ece": 0.076}


def main() -> None:
    w = np.array([v[2] for v in PAPER_T2.values()])
    print("== 1. Table 4 recomputed from Table 2 (w) ==")
    print(f"mean calibration         : {w.mean():.4f}   (paper {PAPER_T4['calibration_mean']})")
    print(f"std (ddof=0 / ddof=1)    : {w.std():.4f} / {w.std(ddof=1):.4f}   (paper {PAPER_T4['calibration_std']})")
    for meth in ("normal", "t"):
        for ddof in (0, 1):
            s = summarize(w, method=meth, ddof=ddof)
            print(f"95% CI {meth:<6} ddof={ddof}     : [{s['ci_low']:.3f}, {s['ci_high']:.3f}]   "
                  f"(paper {list(PAPER_T4['calibration_ci'])})")
    ece = expected_calibration_error(w, [True] * 3, n_bins=10)
    print(f"ECE (acc = 1, 10 bins)   : {ece:.4f}   (paper {PAPER_T4['ece']})")
    half = (PAPER_T4["calibration_ci"][1] - PAPER_T4["calibration_ci"][0]) / 2
    print(f"std implied by paper CI with z=1.96, n=3: {half / 1.96 * math.sqrt(3):.4f}")

    print("\n== 2. u from Algorithm 1 for the Table 2 compositions (alpha = beta = 0.5) ==")
    print(f"{'task':<12}{'pattern':<10}{'beta*D':>8}{'u(H=0)':>9}{'u(H=sample)':>13}{'paper u':>9}")
    for task, (pat, u_paper, _, _) in PAPER_T2.items():
        k = sum(pat)
        f = pat[0] / k
        d = 1 - f
        h = sample_entropy(pat, k)
        print(f"{task:<12}{str(pat):<10}{0.5 * d:>8.3f}{uncertainty_score(0, d):>9.3f}"
              f"{uncertainty_score(h, d):>13.3f}{u_paper:>9.3f}")
    print("\nNote: with beta = 0.5 and D = 1 - f = 0.2, beta*D = 0.10 > 0.05 already, so the u = 0.05\n"
          "reported for the 4/1 cases cannot be obtained from u = alpha*H + beta*D with H >= 0.")


if __name__ == "__main__":
    main()
