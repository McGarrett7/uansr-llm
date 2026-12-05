"""Dataset số học (suy luận tất định) (Table 1: 100 query, không gian đầu ra
số hữu hạn, loại bất định = conflict).

Các query được sinh tất định từ một seed cố định. Query đầu tiên là
ví dụ xuyên suốt của bài báo "3+2=?" với đáp án mâu thuẫn "6".
Các distractor mô phỏng những mâu thuẫn số học điển hình của LLM: lệch một đơn vị,
nhầm toán tử và sai sót khi nhớ/mượn.
"""
from __future__ import annotations

import random
from typing import List, Tuple

OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}


def _distractors(a: int, op: str, b: int, gold: int, rng: random.Random) -> List[str]:
    cands: List[int] = [gold + 1, gold - 1]
    for alt in ("+", "-", "*"):
        if alt != op:
            cands.append(OPS[alt](a, b))
    cands += [gold + 10, gold - 10, gold + 2]
    out: List[int] = []
    for c in cands:
        if c != gold and c >= 0 and c not in out:
            out.append(c)
    # giữ "gold+1" làm đáp án mâu thuẫn chính (vd. 3+2 -> 6), xáo trộn phần còn lại
    head, tail = out[:1], out[1:]
    rng.shuffle(tail)
    return [str(x) for x in head + tail[:3]]


def generate_arithmetic(n: int = 100, seed: int = 2024) -> List[Tuple[str, str, List[str], dict]]:
    """Trả về ``n`` mục (question, gold, distractors, meta)."""
    rng = random.Random(seed)
    items: List[Tuple[str, str, List[str], dict]] = []
    seen = set()
    # ví dụ của bài báo đứng đầu
    first = (3, "+", 2)
    plan = [first]
    n_add, n_sub = int(round(n * 0.4)), int(round(n * 0.3))
    n_mul = n - n_add - n_sub
    quota = {"+": n_add - 1, "-": n_sub, "*": n_mul}
    while sum(quota.values()) > 0:
        op = rng.choice([o for o, q in quota.items() if q > 0])
        if op == "*":
            a, b = rng.randint(2, 12), rng.randint(2, 12)
        else:
            a, b = rng.randint(1, 50), rng.randint(1, 50)
            if op == "-" and b > a:
                a, b = b, a
        if (a, op, b) in seen or (a, op, b) == first:
            continue
        seen.add((a, op, b))
        plan.append((a, op, b))
        quota[op] -= 1
    for a, op, b in plan:
        gold = OPS[op](a, b)
        items.append((f"{a}{op}{b}=?", str(gold), _distractors(a, op, b, gold, rng),
                      {"a": a, "op": op, "b": b}))
    return items
