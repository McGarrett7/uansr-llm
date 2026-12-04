"""Experiment runner (Section 5): datasets x methods x seeds -> metrics/tables."""
from __future__ import annotations

import copy
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from .algorithm import UANSR, UANSRConfig
from .baselines import majority_answer, self_consistency, standard_llm
from .data import DATASET_INFO, load_or_build
from .extraction import PropositionExtractor
from .generation import build_backend
from .metrics import compute_all
from .schema import KnowledgeItem, Prediction, Query
from .stats import summarize
from .symbolic import infer

DEFAULT_CONFIG: Dict[str, Any] = {
    "name": "simulation/controlled",
    "data_dir": "data",
    "output_dir": "results",
    "dataset_seed": 2024,
    "tasks": ["factual", "commonsense", "arithmetic"],
    "seeds": [42],
    "k": 5,
    "ece_bins": 10,
    "ci_method": "t",
    "backend": {"type": "simulator", "scenario": "pattern", "temperature": 1.0, "top_k_vocab": 20},
    "uansr": {"alpha": 0.5, "beta": 0.5, "lam": 0.5, "entropy_source": "sample",
              "token_entropy_agg": "max", "tau": None},
    "main_method": "UANSR",
    "methods": [
        {"name": "Standard LLM", "type": "standard_llm"},
        {"name": "Self-consistency", "type": "self_consistency"},
        {"name": "UANSR", "type": "uansr", "params": {}},
    ],
    "ablations": [],
}


def merge_config(user: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, val in user.items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **val}
        else:
            cfg[key] = val
    return cfg


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return merge_config(json.load(fh))


# ---------------------------------------------------------------- methods ---
def _uansr_prediction(name: str, q: Query, res, majority: Optional[str], agreement: float,
                      extractor: PropositionExtractor) -> Prediction:
    sel = res.selected
    ans = sel.answer if sel else None
    return Prediction(
        qid=q.qid, task=q.task, method=name, answer=ans,
        correct=extractor.is_correct(q, ans),
        confidence=sel.confidence if sel else None,
        uncertainty=sel.uncertainty if sel else None,
        agrees_with_majority=(ans == majority) if ans is not None else None,
        extra={"sample_agreement": agreement,
               "knowledge_base": [asdict(k) for k in res.knowledge_base],
               "candidates": [asdict(c) for c in res.candidates]})


def _uansr_infer_prediction(name: str, q: Query, algo: UANSR, samples, majority, agreement,
                            extractor, params) -> Prediction:
    cands, _ = algo.score_candidates(q, samples)
    kb = [KnowledgeItem(proposition=c.proposition, truth=1, uncertainty=c.uncertainty,
                        confidence=c.confidence, answer=c.answer, score=c.score) for c in cands]
    # candidate answers to one query are mutually exclusive: p_i |= not p_j
    kb2 = infer(kb, tau=params.get("tau"), mode=params.get("filter_mode", "hard"),
                conflict=lambda a, b: a.answer != b.answer, psi=params.get("psi", "max"))
    best = kb2[0] if kb2 else None
    ans = best.answer if best else None
    return Prediction(
        qid=q.qid, task=q.task, method=name, answer=ans, correct=extractor.is_correct(q, ans),
        confidence=best.confidence if best else None,
        uncertainty=best.uncertainty if best else None,
        agrees_with_majority=(ans == majority) if ans is not None else None,
        extra={"sample_agreement": agreement, "knowledge_base": [asdict(k) for k in kb2]})


def _build_methods(cfg: Dict[str, Any], extractor: PropositionExtractor):
    out = []
    for m in cfg["methods"] + cfg.get("ablations", []):
        params = {**cfg["uansr"], **m.get("params", {})}
        algo = None
        if m["type"] in ("uansr", "uansr_infer"):
            ucfg = {k: v for k, v in params.items() if k in UANSRConfig.__dataclass_fields__}
            algo = UANSR(UANSRConfig(k=cfg["k"], **ucfg), extractor=extractor)
        out.append((m, params, algo))
    return out


# -------------------------------------------------------------------- run ---
def run_seed(cfg: Dict[str, Any], seed: int, data: Dict[str, List[Query]]) -> Dict[str, Any]:
    backend = build_backend(cfg["backend"], seed)
    extractor = PropositionExtractor()
    methods = _build_methods(cfg, extractor)
    k = cfg["k"]
    preds: Dict[str, List[Prediction]] = {m["name"]: [] for m, _, _ in methods}
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    if hasattr(backend, "prefetch"):  # API backend: fetch all requests concurrently into the cache
        backend.prefetch([q for task in cfg["tasks"] for q in data[task]], k,
                         workers=cfg["backend"].get("workers", 24))
    for task in cfg["tasks"]:
        for q in data[task]:
            samples = backend.sample(q, k)
            greedy = backend.greedy(q)
            answers = [extractor.extract(s.text, q) for s in samples]
            majority, _ = majority_answer(answers)
            valid = [a for a in answers if a is not None]
            agreement = (max(Counter(valid).values()) / k) if valid else 0.0
            rec = {"qid": q.qid, "task": task, "question": q.question, "gold": q.gold,
                   "samples": [{"text": s.text, "answer": a, "token_entropies": s.token_entropies,
                                "logprob": s.logprob} for s, a in zip(samples, answers)],
                   "greedy": greedy.text, "predictions": {}}
            for m, params, algo in methods:
                if m["type"] == "standard_llm":
                    p = standard_llm(q, greedy, extractor, params.get("confidence_mode", "implicit"))
                elif m["type"] == "self_consistency":
                    p = self_consistency(q, answers, extractor)
                    p.extra["sample_agreement"] = agreement
                elif m["type"] == "uansr":
                    p = _uansr_prediction(m["name"], q, algo.run(q, samples), majority, agreement, extractor)
                elif m["type"] == "uansr_infer":
                    p = _uansr_infer_prediction(m["name"], q, algo, samples, majority, agreement,
                                                extractor, params)
                else:
                    raise ValueError(f"unknown method type {m['type']}")
                p.method = m["name"]
                preds[m["name"]].append(p)
                rec["predictions"][m["name"]] = {
                    "answer": p.answer, "correct": p.correct, "confidence": p.confidence,
                    "uncertainty": p.uncertainty, "agrees_with_majority": p.agrees_with_majority,
                    **{kk: vv for kk, vv in p.extra.items() if kk in ("candidates", "vote_share",
                                                                    "sequence_prob")}}
            records.append(rec)
    elapsed = time.perf_counter() - t0

    metrics: Dict[str, Dict[str, Any]] = {}
    for name, ps in preds.items():
        metrics[name] = {"overall": compute_all(ps, cfg["ece_bins"])}
        for task in cfg["tasks"]:
            metrics[name][task] = compute_all([p for p in ps if p.task == task], cfg["ece_bins"])
    return {"seed": seed, "metrics": metrics, "records": records, "elapsed_sec": elapsed,
            "predictions": preds}


def overall_summary(cfg: Dict[str, Any], seed_result: Dict[str, Any]) -> Dict[str, Any]:
    """Table 4 for the main method: task-level (n = #tasks) and query-level."""
    name = cfg["main_method"]
    m = seed_result["metrics"][name]
    preds = seed_result["predictions"][name]
    from .metrics import calibration_scores
    task_acc = [m[t]["accuracy"] for t in cfg["tasks"]]
    task_cal = [m[t]["calibration"] for t in cfg["tasks"] if m[t]["calibration"] is not None]
    # a task whose predictions were all filtered out (tau) has no ECE
    task_ece = [m[t]["ece"] for t in cfg["tasks"] if m[t]["ece"] is not None]
    return {
        "method": name,
        "unit_task": {"accuracy": summarize(task_acc, method=cfg["ci_method"]),
                      "calibration": summarize(task_cal, method=cfg["ci_method"]),
                      "ece_mean_over_tasks": float(sum(task_ece) / len(task_ece)) if task_ece else None},
        "unit_query": {"accuracy": summarize([float(p.correct) for p in preds], method=cfg["ci_method"]),
                       "calibration": summarize(calibration_scores(preds), method=cfg["ci_method"]),
                       "ece_pooled": m["overall"]["ece"]},
    }


def run_experiment(cfg: Dict[str, Any], root: str = ".") -> Dict[str, Any]:
    from .reporting import write_reports
    data_dir = os.path.join(root, cfg["data_dir"])
    data = load_or_build(data_dir, cfg["tasks"], cfg["dataset_seed"])
    out_dir = os.path.join(root, cfg["output_dir"], cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    seed_results = []
    for seed in cfg["seeds"]:
        res = run_seed(cfg, seed, data)
        res["summary"] = overall_summary(cfg, res)
        sdir = os.path.join(out_dir, f"seed_{seed}")
        os.makedirs(sdir, exist_ok=True)
        with open(os.path.join(sdir, "predictions.jsonl"), "w", encoding="utf-8") as fh:
            for r in res["records"]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(sdir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump({"metrics": res["metrics"], "summary": res["summary"],
                       "elapsed_sec": res["elapsed_sec"]}, fh, indent=2)
        seed_results.append(res)

    across = None
    if len(seed_results) > 1:
        across = {}
        for name in seed_results[0]["metrics"]:
            across[name] = {}
            for metric in ("accuracy", "reliability", "consistency", "calibration", "ece"):
                vals = [r["metrics"][name]["overall"][metric] for r in seed_results]
                vals = [v for v in vals if v is not None]
                across[name][metric] = summarize(vals, method=cfg["ci_method"]) if vals else None
        with open(os.path.join(out_dir, "across_seeds.json"), "w", encoding="utf-8") as fh:
            json.dump(across, fh, indent=2)

    write_reports(cfg, data, seed_results, across, out_dir)
    return {"out_dir": out_dir, "seed_results": seed_results, "across_seeds": across,
            "dataset_info": DATASET_INFO}
