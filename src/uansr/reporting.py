"""Bảng Markdown + LaTeX tương ứng với Tables 1-4 của bài báo (+ ablation)."""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from .data import DATASET_INFO
from .schema import Query


def _f(x: Optional[float], nd: int = 3) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def _md(headers: Sequence[str], rows: List[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def _tex(caption: str, label: str, headers: Sequence[str], rows: List[Sequence[str]]) -> str:
    esc = lambda s: str(s).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")
    cols = "l" + "c" * (len(headers) - 1)
    lines = ["\\begin{table}[h]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             " & ".join(f"\\textbf{{{esc(h)}}}" for h in headers) + " \\\\", "\\midrule"]
    lines += [" & ".join(esc(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def _pattern(task: str, rec: Dict[str, Any], gold: str) -> str:
    answers = [s["answer"] for s in rec["samples"]]
    if task == "arithmetic":
        n_ok = sum(a == gold for a in answers)
        wrong = sorted({a for a in answers if a != gold and a is not None})
        tail = f" ({', '.join(wrong)})" if wrong else ""
        return f"{n_ok} Correct / {len(answers) - n_ok} Incorrect{tail}"
    cnt = Counter(a if a is not None else "<unparsed>" for a in answers)
    return " / ".join(f"{n} {a.title() if task == 'factual' else a.capitalize()}"
                      for a, n in cnt.most_common())


def build_tables(cfg: Dict[str, Any], data: Dict[str, List[Query]], res: Dict[str, Any],
                 across: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    main = cfg["main_method"]
    M = res["metrics"]
    tables: Dict[str, Dict[str, Any]] = {}

    # Table 1 -- các dataset
    rows = [[DATASET_INFO[t]["name"], DATASET_INFO[t]["task_type"], len(data[t]),
             DATASET_INFO[t]["output_space"], DATASET_INFO[t]["uncertainty_type"]] for t in cfg["tasks"]]
    tables["table1_datasets"] = {"caption": "Dataset Description", "label": "tab:dataset",
                                 "headers": ["Dataset", "Task Type", "#Queries", "Output Space",
                                             "Uncertainty Type"], "rows": rows}

    # Table 2 -- query đại diện cho mỗi task (query đầu tiên) của phương pháp chính
    rows = []
    by_task = {}
    for r in res["records"]:
        by_task.setdefault(r["task"], r)
    for t in cfg["tasks"]:
        rec = by_task[t]
        p = rec["predictions"][main]
        cal = None if p["confidence"] is None else (p["confidence"] if p["correct"] else 1 - p["confidence"])
        rows.append([DATASET_INFO[t]["name"], _pattern(t, rec, rec["gold"]), p["answer"] or "(abstain)",
                     _f(p["uncertainty"]), _f(p["confidence"]), _f(float(p["correct"]), 1), _f(cal)])
    tables["table2_representative"] = {
        "caption": f"Experimental Results of {main} (representative query per task)",
        "label": "tab:results", "headers": ["Task", "Samples", "Final Output", "u", "w", "Accuracy",
                                            "Calibration"], "rows": rows}

    # Table 2b -- kết quả mức dataset của phương pháp chính
    rows = [[DATASET_INFO[t]["name"], M[main][t]["n"], _f(M[main][t]["accuracy"]),
             _f(M[main][t]["mean_u"]), _f(M[main][t]["mean_w"]), _f(M[main][t]["calibration"]),
             _f(M[main][t]["ece"])] for t in cfg["tasks"]]
    tables["table2b_dataset_level"] = {
        "caption": f"Dataset-level results of {main}", "label": "tab:results_dataset",
        "headers": ["Task", "#Queries", "Accuracy", "mean u", "mean w", "Calibration", "ECE"],
        "rows": rows}

    # Table 3 -- so sánh với các baseline (định dạng như bài báo)
    rows = []
    for m in cfg["methods"]:
        name = m["name"]
        o = M[name]["overall"]
        if m["type"] == "standard_llm":
            cons, cal = "--", "Overconfident"
        elif m["type"] == "self_consistency":
            cons, cal = _f(o["consistency"], 2), "Not modeled"
        else:
            cons, cal = _f(o["consistency"], 2), _f(o["calibration"])
        rows.append([name, _f(o["accuracy"], 2), _f(o["reliability"], 2), cons, cal])
    tables["table3_baselines"] = {"caption": "Comparison with Baseline Methods",
                                  "label": "tab:comparison",
                                  "headers": ["Method", "Accuracy", "Reliability", "Consistency",
                                              "Calibration"], "rows": rows}

    # Table 3b -- so sánh số liệu mở rộng (nêu rõ các proxy cho confidence)
    rows = []
    for m in cfg["methods"] + cfg.get("ablations", []):
        name = m["name"]
        o = M[name]["overall"]
        conf_def = {"standard_llm": "implicit 1.0", "self_consistency": "not modelled"}.get(m["type"], "w = 1 - u")
        rows.append([name, conf_def, _f(o["accuracy"]), _f(o["reliability"]), _f(o["consistency"]),
                     _f(o["calibration"]), _f(o["ece"]), _f(o["brier"]), _f(o["sample_agreement"])])
    tables["table3b_extended"] = {
        "caption": "Extended comparison (all methods and ablations, pooled over tasks)",
        "label": "tab:comparison_ext",
        "headers": ["Method", "Confidence", "Accuracy", "Reliability", "Consistency", "Calibration",
                    "ECE", "Brier", "Sample agreement"], "rows": rows}

    # Table 4 -- hiệu năng tổng thể kèm khoảng tin cậy (CI)
    s = res["summary"]
    ut, uq = s["unit_task"], s["unit_query"]
    ci = lambda d: "--" if d["ci_low"] is None else f"[{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
    rows = [["Accuracy (unit = task, n=%d)" % ut["accuracy"]["n"], _f(ut["accuracy"]["mean"]),
             _f(ut["accuracy"]["std"]), ci(ut["accuracy"])],
            ["Calibration (unit = task, n=%d)" % ut["calibration"]["n"], _f(ut["calibration"]["mean"]),
             _f(ut["calibration"]["std"]), ci(ut["calibration"])],
            ["ECE (mean over tasks)", _f(ut["ece_mean_over_tasks"]), "--", "--"],
            ["Accuracy (unit = query, n=%d)" % uq["accuracy"]["n"], _f(uq["accuracy"]["mean"]),
             _f(uq["accuracy"]["std"]), ci(uq["accuracy"])],
            ["Calibration (unit = query, n=%d)" % uq["calibration"]["n"], _f(uq["calibration"]["mean"]),
             _f(uq["calibration"]["std"]), ci(uq["calibration"])],
            ["ECE (pooled)", _f(uq["ece_pooled"]), "--", "--"]]
    tables["table4_overall"] = {"caption": f"Overall Performance with Confidence Interval ({main})",
                                "label": "tab:overall",
                                "headers": ["Metric", "Mean", "Std", "95% CI"], "rows": rows}

    # Chi tiết theo từng task cho mọi phương pháp
    rows = []
    for m in cfg["methods"] + cfg.get("ablations", []):
        for t in cfg["tasks"]:
            o = M[m["name"]][t]
            rows.append([m["name"], DATASET_INFO[t]["name"], _f(o["accuracy"]), _f(o["reliability"]),
                         _f(o["consistency"]), _f(o["calibration"]), _f(o["ece"])])
    tables["table5_per_task"] = {"caption": "Per-task results of all methods", "label": "tab:per_task",
                                 "headers": ["Method", "Task", "Accuracy", "Reliability", "Consistency",
                                             "Calibration", "ECE"], "rows": rows}

    if across:
        rows = []
        for name, d in across.items():
            cell = lambda k: "--" if not d.get(k) else f"{d[k]['mean']:.3f} ± {d[k]['std']:.3f}"
            rows.append([name] + [cell(k) for k in ("accuracy", "reliability", "consistency",
                                                     "calibration", "ece")])
        tables["table6_across_seeds"] = {
            "caption": f"Mean ± std across {len(cfg['seeds'])} seeds", "label": "tab:seeds",
            "headers": ["Method", "Accuracy", "Reliability", "Consistency", "Calibration", "ECE"],
            "rows": rows}
    return tables


def write_reports(cfg, data, seed_results, across, out_dir: str) -> None:
    res = seed_results[0]
    tables = build_tables(cfg, data, res, across)
    md = [f"# Results: {cfg['name']}", "",
          f"- backend: `{cfg['backend']}`", f"- k = {cfg['k']}, UANSR params: `{cfg['uansr']}`",
          f"- seeds: {cfg['seeds']} (Tables 1-5 use seed {res['seed']})",
          f"- runtime (seed {res['seed']}): {res['elapsed_sec']:.2f} s", ""]
    tex = []
    for key, t in tables.items():
        md += [f"## {t['caption']}", "", _md(t["headers"], t["rows"]), ""]
        tex += [f"% {key}", _tex(t["caption"], t["label"], t["headers"], t["rows"]), ""]
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(out_dir, "tables.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex))
