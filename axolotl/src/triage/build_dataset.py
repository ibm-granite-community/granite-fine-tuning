"""Emit the train/val JSONL splits Axolotl reads, plus the gold eval set.

Axolotl needs no dataset registry file: a `datasets:` entry points straight at a path
and names its `type`, so the wiring lives entirely in
`configs/granite42_3b_qlora_triage.yaml`.

JSONL rather than a JSON array, because that is what `ds_type: json` streams most
happily and what `axolotl preprocess` reports line numbers against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .data_engine import TriageExample, generate_examples, load_medqa_examples, to_messages
from .prompts import TRIAGE_SYSTEM_PROMPT

TRAIN_FILE = "med_triage_train.jsonl"
VAL_FILE = "med_triage_val.jsonl"
EVAL_FILE = "med_triage_eval.jsonl"


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_eval_jsonl(path: Path, examples: Sequence[TriageExample]) -> None:
    """Gold set for our own benchmark harness (Axolotl never sees this file)."""
    write_jsonl(
        path,
        [
            {
                "index": i,
                "vignette": ex.vignette,
                "gold": ex.payload,
                "pattern_key": ex.pattern_key,
                "weak_label": ex.weak_label,
            }
            for i, ex in enumerate(examples)
        ],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the triage SFT corpus.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--source", choices=("synthetic", "medqa"), default="synthetic")
    parser.add_argument("--n-train", type=int, default=600)
    parser.add_argument("--n-val", type=int, default=60)
    parser.add_argument("--n-eval", type=int, default=90)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    if args.source == "synthetic":
        # Distinct seeds keep the three splits from sharing sampled vignettes.
        train = generate_examples(args.n_train, seed=args.seed)
        val = generate_examples(args.n_val, seed=args.seed + 9_001)
        evalset = generate_examples(args.n_eval, seed=args.seed + 77_003)
    else:
        print(
            "[warn] MedQA triage labels are keyword-derived weak supervision, not "
            "ground truth. See weak_label_medqa's docstring before trusting any "
            "accuracy number computed against them."
        )
        train = load_medqa_examples(args.n_train, split="train", seed=args.seed)
        val = load_medqa_examples(args.n_val, split="validation", seed=args.seed + 1)
        evalset = load_medqa_examples(args.n_eval, split="test", seed=args.seed + 2)

    out = args.out_dir
    write_jsonl(out / TRAIN_FILE, to_messages(train))
    write_jsonl(out / VAL_FILE, to_messages(val))
    write_eval_jsonl(out / EVAL_FILE, evalset)
    (out / "system_prompt.txt").write_text(TRIAGE_SYSTEM_PROMPT + "\n", encoding="utf-8")

    levels: dict[str, int] = {}
    for ex in train:
        levels[ex.payload["triage_level"]] = levels.get(ex.payload["triage_level"], 0) + 1

    print(f"source={args.source}")
    print(f"train={len(train)}  val={len(val)}  eval={len(evalset)}")
    print(f"train class balance: {dict(sorted(levels.items()))}")
    print(f"wrote -> {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
