"""Tóm tắt thống kê (Table 4): trung bình, độ lệch chuẩn và khoảng tin cậy 95% (CI)."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats as _st


def summarize(values: Sequence[float], level: float = 0.95, method: str = "t",
              ddof: int = 1, n_boot: int = 10000, seed: int = 0) -> Dict[str, Optional[float]]:
    """``method``: "t" (Student-t), "normal" (z) hoặc "bootstrap" (percentile)."""
    x = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    n = x.size
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    mean = float(x.mean())
    std = float(x.std(ddof=ddof)) if n > ddof else 0.0
    if n < 2 or std == 0.0:
        return {"n": n, "mean": mean, "std": std, "ci_low": mean, "ci_high": mean}
    if method == "bootstrap":
        rng = np.random.default_rng(seed)
        boots = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)
        lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
        return {"n": n, "mean": mean, "std": std, "ci_low": float(lo), "ci_high": float(hi)}
    se = std / math.sqrt(n)
    crit = _st.t.ppf(0.5 + level / 2, n - 1) if method == "t" else _st.norm.ppf(0.5 + level / 2)
    return {"n": n, "mean": mean, "std": std, "ci_low": mean - crit * se, "ci_high": mean + crit * se}
