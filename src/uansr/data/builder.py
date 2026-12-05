"""Xây dựng / nạp ba dataset đánh giá có kiểm soát (Section 5.1, Table 1)."""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List

from ..schema import Query
from .arithmetic import generate_arithmetic
from .commonsense import COMMONSENSE
from .factual import CAPITALS, DISTRACTOR_ALIASES, LANDMARKS, NO_ARTICLE, WITH_ARTICLE

TASKS = ("factual", "commonsense", "arithmetic")

# Metadata của Table 1
DATASET_INFO = {
    "factual": {"name": "Factual", "task_type": "Knowledge Verification",
                "output_space": "Finite (Entities)", "uncertainty_type": "Hallucination"},
    "commonsense": {"name": "Commonsense", "task_type": "Everyday Reasoning",
                    "output_space": "Open-ended", "uncertainty_type": "Ambiguity"},
    "arithmetic": {"name": "Arithmetic", "task_type": "Deterministic Reasoning",
                   "output_space": "Finite (Numeric)", "uncertainty_type": "Conflict"},
}


def build_factual(seed: int = 2024) -> List[Query]:
    rng = random.Random(seed)
    pool_landmark = sorted({g for _, g, _, _ in LANDMARKS})
    pool_capital = sorted({g for _, g, _, _ in CAPITALS})
    out: List[Query] = []
    groups = [
        ("located_in", "In which city is {s} located?", LANDMARKS, pool_landmark),
        ("capital_of", "What is the capital city of {s}?", CAPITALS, pool_capital),
    ]
    for relation, template, rows, pool in groups:
        for subj, gold, gold_alias, hard in rows:
            distractors = [d for d in hard if d != gold]
            # thêm một hallucination ngẫu nhiên cùng miền (một thực thể khác cùng loại)
            extra = [p for p in pool if p != gold and p not in distractors]
            distractors.append(rng.choice(extra))
            aliases = {gold: list(gold_alias)}
            for d in distractors:
                if d in DISTRACTOR_ALIASES:
                    aliases[d] = list(DISTRACTOR_ALIASES[d])
            if relation == "located_in":
                name = subj if subj in NO_ARTICLE else f"the {subj}"
            else:
                name = f"the {subj}" if subj in WITH_ARTICLE else subj
            out.append(Query(
                qid=f"fact-{len(out):03d}", task="factual",
                question=template.format(s=name), gold=gold, distractors=distractors,
                aliases=aliases, relation=relation, subject=subj,
                meta={"statement": f"{relation}({subj}, {gold})"},
            ))
    return out


def build_commonsense() -> List[Query]:
    out: List[Query] = []
    for i, (q, gold, gold_alias, alts) in enumerate(COMMONSENSE):
        out.append(Query(
            qid=f"cs-{i:03d}", task="commonsense", question=q, gold=gold,
            distractors=[a for a in alts if a != gold], aliases={gold: list(gold_alias)},
            relation="answer", subject=q,
        ))
    return out


def build_arithmetic(seed: int = 2024) -> List[Query]:
    out: List[Query] = []
    for i, (q, gold, distractors, meta) in enumerate(generate_arithmetic(100, seed)):
        out.append(Query(
            qid=f"arith-{i:03d}", task="arithmetic", question=q, gold=gold,
            distractors=distractors, aliases={}, relation="equals",
            subject=q.replace("=?", ""), meta=meta,
        ))
    return out


def build_all(seed: int = 2024) -> Dict[str, List[Query]]:
    data = {"factual": build_factual(seed), "commonsense": build_commonsense(),
            "arithmetic": build_arithmetic(seed)}
    validate(data)
    return data


def validate(data: Dict[str, List[Query]], expected_n: int = 100) -> None:
    for task, qs in data.items():
        if len(qs) != expected_n:
            raise ValueError(f"{task}: expected {expected_n} queries, got {len(qs)}")
        ids = [q.qid for q in qs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{task}: duplicated qids")
        for q in qs:
            if not q.distractors:
                raise ValueError(f"{q.qid}: no distractors")
            if q.gold in q.distractors:
                raise ValueError(f"{q.qid}: gold answer appears among distractors")


def save_datasets(data: Dict[str, List[Query]], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for task, qs in data.items():
        path = os.path.join(out_dir, f"{task}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for q in qs:
                fh.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
        paths[task] = path
    return paths


def load_dataset(path: str) -> List[Query]:
    with open(path, "r", encoding="utf-8") as fh:
        return [Query.from_dict(json.loads(line)) for line in fh if line.strip()]


def load_or_build(data_dir: str, tasks=TASKS, seed: int = 2024) -> Dict[str, List[Query]]:
    """Nạp ``<data_dir>/<task>.jsonl``; xây dựng và lưu chúng nếu chưa có."""
    missing = [t for t in tasks if not os.path.exists(os.path.join(data_dir, f"{t}.jsonl"))]
    if missing:
        save_datasets(build_all(seed), data_dir)
    return {t: load_dataset(os.path.join(data_dir, f"{t}.jsonl")) for t in tasks}
