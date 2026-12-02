"""Robustness sweep (supports the abstract's claim about tolerating incorrect
samples): number of incorrect samples out of k = 5 is varied from 0 to 4,
either concentrated on one hallucinated alternative or spread over several.
Reports accuracy and mean confidence of the three methods on all 300 queries.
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
    print(f"{'#wrong/5':<9}{'mode':<14}{'StdLLM':>8}{'SC':>8}{'UANSR':>8}{'UANSR w':>9}")
    for n_wrong, mode, pat in patterns(k):
        # spread patterns need >= n_wrong distractors; the arithmetic/factual sets have >= 2-4
        usable = {t: [q for q in qs if len(q.distractors) >= len(pat) - 1] for t, qs in data.items()}
        cfg = dict(base)
        cfg["backend"] = {"type": "simulator", "scenario": "pattern",
                          "profiles": {t: {"pattern": pat} for t in base["tasks"]}}
        res = run_seed(cfg, args.seed, usable)
        m = res["metrics"]
        row = {"n_wrong": n_wrong, "mode": mode, "pattern": pat,
               "n_queries": sum(len(v) for v in usable.values()),
               "standard_llm_acc": m["Standard LLM"]["overall"]["accuracy"],
               "self_consistency_acc": m["Self-consistency"]["overall"]["accuracy"],
               "uansr_acc": m["UANSR"]["overall"]["accuracy"],
               "uansr_mean_w": m["UANSR"]["overall"]["mean_w"]}
        rows.append(row)
        print(f"{n_wrong:<9}{mode:<14}{row['standard_llm_acc']:>8.3f}{row['self_consistency_acc']:>8.3f}"
              f"{row['uansr_acc']:>8.3f}{row['uansr_mean_w']:>9.3f}")
    out = os.path.join(ROOT, "results", "noise_sweep.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nNote: in 'pattern' mode the Standard LLM greedy output is the gold answer by construction.\n"
          f"Written to {out}")


if __name__ == "__main__":
    main()
