#!/usr/bin/env python3
"""End-to-end driver: build corpus -> QLoRA SFT -> base-vs-adapter benchmark.

    python run_pipeline.py                      # all three stages
    python run_pipeline.py --stages data,eval   # skip training
    python run_pipeline.py --preflight-only     # render one example, no GPU needed

Each stage is also runnable on its own; see README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.triage import build_dataset, evaluate, train

ALL_STAGES = ("data", "train", "eval")


def _banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/granite42_3b_qlora_triage.yaml")
    )
    parser.add_argument("--stages", default=",".join(ALL_STAGES))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--source", choices=("synthetic", "medqa"), default="synthetic")
    parser.add_argument("--n-train", type=int, default=600)
    parser.add_argument("--n-eval", type=int, default=90)
    parser.add_argument("--eval-samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Build data, show the loss mask for one example, then stop. No weights loaded.",
    )
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        parser.error(f"unknown stage(s) {unknown}; choose from {list(ALL_STAGES)}")

    config = train.load_config(args.config)
    output_dir = config["output_dir"]

    if "data" in stages or args.preflight_only:
        _banner("STAGE 1/3  build corpus")
        rc = build_dataset.main(
            [
                "--out-dir", str(args.data_dir),
                "--source", args.source,
                "--n-train", str(args.n_train),
                "--n-eval", str(args.n_eval),
                "--seed", str(args.seed),
            ]
        )
        if rc != 0:
            return rc

    if args.preflight_only:
        _banner("PREFLIGHT  show the loss mask for one example")
        return train.main(["--config", str(args.config), "--preflight"])

    if "train" in stages:
        _banner("STAGE 2/3  QLoRA SFT")
        rc = train.main(["--config", str(args.config)])
        if rc != 0:
            return rc

    if "eval" in stages:
        _banner("STAGE 3/3  base vs adapter benchmark")
        adapter_args = []
        if Path(output_dir).is_dir():
            adapter_args = ["--adapter", output_dir]
        else:
            print(f"[warn] {output_dir} not found; running base-only arms.")
        rc = evaluate.main(
            [
                "--model", config["base_model"],
                "--eval-file", str(args.data_dir / "med_triage_eval.jsonl"),
                "--max-samples", str(args.eval_samples),
                *adapter_args,
            ]
        )
        if rc != 0:
            return rc

    print("\npipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
