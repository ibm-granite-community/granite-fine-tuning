"""Emit ShareGPT train/val/eval splits and the `dataset_info.json` LLaMA Factory reads.

All three splits are registered the same way, including the held-out one: LLaMA
Factory's `do_predict` runs over an `eval_dataset`, and it keeps each record's
reference response as the `label` field of `generated_predictions.jsonl`. Gold labels
therefore travel with the predictions and need no separate file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .data_engine import generate_examples, load_medqa_examples, to_sharegpt
from .prompts import TRIAGE_SYSTEM_PROMPT

TRAIN_DATASET = "med_triage_train"
VAL_DATASET = "med_triage_val"
EVAL_DATASET = "med_triage_eval"

DATASETS = (TRAIN_DATASET, VAL_DATASET, EVAL_DATASET)


def build_dataset_info(*names: str) -> dict[str, Any]:
    """The ShareGPT wiring LLaMA Factory needs.

    `columns.messages` names the conversation column and `columns.system` pulls the
    system prompt from its own field, so the prompt is stored once per record rather
    than being smuggled into the first turn.
    """
    tags = {
        "role_tag": "from",
        "content_tag": "value",
        "user_tag": "human",
        "assistant_tag": "gpt",
        "system_tag": "system",
    }
    columns = {"messages": "conversations", "system": "system"}
    return {
        name: {
            "file_name": f"{name}.json",
            "formatting": "sharegpt",
            "columns": columns,
            "tags": tags,
        }
        for name in names
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
    for name, split in zip(DATASETS, (train, val, evalset)):
        write_json(out / f"{name}.json", to_sharegpt(split))

    write_json(out / "dataset_info.json", build_dataset_info(*DATASETS))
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
