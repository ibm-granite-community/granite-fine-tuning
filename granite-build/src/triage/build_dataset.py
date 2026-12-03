"""Emit the chat-format train/val splits and the gold eval set.

The tuning step's data handler wants one JSON object per line with a `messages`
column, so this writes JSONL rather than a JSON array. The step infers the `json`
builder from the `.jsonl` extension, which is why the extension is not negotiable.

`med_triage_eval.jsonl` is *not* consumed by the tuning step -- it is the gold set for
our own base-vs-adapter benchmark, and it holds the label rather than a conversation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .data_engine import TriageExample, generate_examples, load_medqa_examples, to_chat_messages
from .prompts import TRIAGE_SYSTEM_PROMPT

TRAIN_FILE = "med_triage_train.jsonl"
VAL_FILE = "med_triage_val.jsonl"
EVAL_FILE = "med_triage_eval.jsonl"

#: Everything under here is uploaded as one artifact, so it must contain the training
#: files and nothing else -- the eval set and the system prompt live one level up.
UPLOAD_SUBDIR = "gb_upload"

#: Artifact names are content-addressed: `<prefix>_<fingerprint>`. The generator is
#: deterministic under --seed, so the same flags always resolve to the same artifact, and a
#: changed corpus can never silently reuse the previous URI.
ARTIFACT_PREFIX = "med_triage_sft"


def corpus_fingerprint(upload_dir: Path) -> str:
    """Stable 10-hex digest over the uploaded files, in a fixed order."""
    digest = hashlib.sha256()
    for name in (TRAIN_FILE, VAL_FILE):
        path = upload_dir / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def artifact_name(upload_dir: Path) -> str:
    return f"{ARTIFACT_PREFIX}_{corpus_fingerprint(upload_dir)}"


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_eval_jsonl(path: Path, examples: Sequence[TriageExample]) -> None:
    """Gold set for our benchmark harness (not read by granite.build)."""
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

    upload = args.out_dir / UPLOAD_SUBDIR
    write_jsonl(upload / TRAIN_FILE, to_chat_messages(train))
    write_jsonl(upload / VAL_FILE, to_chat_messages(val))
    write_eval_jsonl(args.out_dir / EVAL_FILE, evalset)
    (args.out_dir / "system_prompt.txt").write_text(TRIAGE_SYSTEM_PROMPT + "\n", encoding="utf-8")

    levels: dict[str, int] = {}
    for ex in train:
        levels[ex.payload["triage_level"]] = levels.get(ex.payload["triage_level"], 0) + 1

    print(f"source={args.source}")
    print(f"train={len(train)}  val={len(val)}  eval={len(evalset)}")
    print(f"train class balance: {dict(sorted(levels.items()))}")
    print(f"upload dir    -> {upload.resolve()}")
    # The name the corpus must be registered under. Content-addressed, so this is also the
    # check that your data matches what the build YAML points at.
    print(f"artifact name -> {artifact_name(upload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
