"""Build the three 100-query datasets of Table 1 into data/*.jsonl."""
import argparse
import os

from _bootstrap import ROOT  # noqa: F401
from uansr.data import DATASET_INFO, build_all, save_datasets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    data = build_all(args.seed)
    paths = save_datasets(data, args.out)
    for task, path in paths.items():
        info = DATASET_INFO[task]
        print(f"{info['name']:<12} {len(data[task]):>4} queries  {info['task_type']:<24} "
              f"{info['output_space']:<18} {info['uncertainty_type']:<13} -> {path}")


if __name__ == "__main__":
    main()
