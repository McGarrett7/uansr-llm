"""Run an experiment config and write results/<name>/{tables.md,tables.tex,...}."""
import argparse
import os
import sys

from _bootstrap import ROOT
from uansr.experiment import load_config, run_experiment


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "simulation", "controlled.json"))
    ap.add_argument("--seeds", type=int, nargs="*", help="override seeds")
    ap.add_argument("--lam", type=float, help="override lambda")
    ap.add_argument("--entropy-source", choices=["sample", "token"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.lam is not None:
        cfg["uansr"]["lam"] = args.lam
    if args.entropy_source:
        cfg["uansr"]["entropy_source"] = args.entropy_source
    out = run_experiment(cfg, root=ROOT)
    with open(os.path.join(out["out_dir"], "tables.md"), encoding="utf-8") as fh:
        print(fh.read())
    print(f"\nWritten to {out['out_dir']}")


if __name__ == "__main__":
    main()
