"""Khảo sát độ bền vững (hỗ trợ nhận định trong phần tóm tắt về khả năng chịu
các sample sai): số sample sai trên k = 5 được thay đổi từ 0 đến 4,
hoặc tập trung vào một alternative bị hallucinate, hoặc phân tán trên nhiều alternative.

Mẫu spread với m sample sai cần m distractor khác nhau, nên chỉ những
query có ít nhất m distractor được dùng cho mẫu này. Số query thực sự
được dùng được báo cáo tổng thể và theo từng task (task không có query dùng được
được báo cáo là n = 0 và bị loại, không tính là 300).

Đầu ra Standard LLM ở chế độ 'pattern' theo cách xây dựng là đáp án gold
(greedy_mode = "gold"), nên cột của nó là đường tham chiếu, không phải kết quả.
"""
import argparse
import json
import os

from _bootstrap import ROOT
from uansr.experiment import merge_config, run_seed
from uansr.data import load_or_build


def patterns(k: int):
    for n_wrong in range(0, k):
        yield n_wrong, "concentrated", [k - n_wrong] + ([n_wrong] if n_wrong else [])
        if n_wrong >= 2:
            yield n_wrong, "spread", [k - n_wrong] + [1] * n_wrong


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam", type=float, default=0.5)
    args = ap.parse_args()
    k = 5
    base = merge_config({"name": "noise_sweep", "k": k, "seeds": [args.seed],
                         "uansr": {"lam": args.lam}})
    data = load_or_build(os.path.join(ROOT, base["data_dir"]), base["tasks"], base["dataset_seed"])
    rows = []
    print(f"{'#wrong/5':<9}{'mode':<14}{'n':>5}  {'n per task (F/C/A)':<20}"
          f"{'StdLLM':>8}{'SC':>8}{'UANSR':>8}{'UANSR w':>9}")
    for n_wrong, mode, pat in patterns(k):
        usable = {t: [q for q in qs if len(q.distractors) >= len(pat) - 1] for t, qs in data.items()}
        tasks = [t for t in base["tasks"] if usable[t]]
        cfg = dict(base)
        cfg["tasks"] = tasks
        cfg["backend"] = {"type": "simulator", "scenario": "pattern", "greedy_mode": "gold",
                          "profiles": {t: {"pattern": pat} for t in tasks}}
        res = run_seed(cfg, args.seed, {t: usable[t] for t in tasks})
        m = res["metrics"]
        n_per_task = {t: len(usable[t]) for t in base["tasks"]}
        row = {"n_wrong": n_wrong, "mode": mode, "pattern": pat,
               "n_queries": sum(n_per_task.values()), "n_per_task": n_per_task,
               "standard_llm_acc": m["Standard LLM"]["overall"]["accuracy"],
               "self_consistency_acc": m["Self-consistency"]["overall"]["accuracy"],
               "uansr_acc": m["UANSR"]["overall"]["accuracy"],
               "uansr_mean_w": m["UANSR"]["overall"]["mean_w"],
               "per_task": {t: {"self_consistency_acc": m["Self-consistency"][t]["accuracy"],
                                "uansr_acc": m["UANSR"][t]["accuracy"],
                                "uansr_mean_w": m["UANSR"][t]["mean_w"]} for t in tasks}}
        rows.append(row)
        per = "/".join(str(n_per_task[t]) for t in base["tasks"])
        print(f"{n_wrong:<9}{mode:<14}{row['n_queries']:>5}  {per:<20}"
              f"{row['standard_llm_acc']:>8.3f}{row['self_consistency_acc']:>8.3f}"
              f"{row['uansr_acc']:>8.3f}{row['uansr_mean_w']:>9.3f}")
    out = os.path.join(ROOT, "results", "simulation", "noise_sweep.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print("\nNote: Standard LLM = gold answer by construction in 'pattern' mode (reference only).\n"
          "Rows with n < 300 use only the queries that have enough distractors (see n per task).\n"
          f"Written to {out}")


if __name__ == "__main__":
    main()
