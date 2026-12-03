"""Prove the loss mask before booking a GPU.

    python -m src.triage.preflight

Renders one real training record through Granite 4.2's own chat template, applies the
tuning step's masking rule, and prints exactly which tokens will carry loss. Tokenizer
only -- no cluster, no GPU, seconds.

The settings come from the build YAML you are about to submit, not from a separate config
file, so the thing proved here is the thing that runs. `max_seq_length` and
`conversation_column` are read out of the tuning target's data handler.

Exit status is 1 if the mask cannot be trusted, so this is usable as a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from .build_dataset import TRAIN_FILE, UPLOAD_SUBDIR
from .gb_masking import (
    DATA_HANDLER,
    GENERATION_PROMPT_THINKING,
    check_prefix_property,
    mask_chat_example,
    patched_chat_template,
)

DEFAULT_BUILD_FILE = Path("builds/triage-tune-eval.yaml")
DEFAULT_MODEL = "ibm-granite/granite-4.2-3b"
TUNING_STEP_URI = "space://steps/tuning"


def handler_settings(build_file: Path) -> dict[str, Any]:
    """Pull the masking handler's fn_kwargs out of the build YAML's tuning target.

    Reading the submitted artifact rather than a parallel config file is the point: a
    preflight that proves a different max_seq_length than the cluster will use proves
    nothing.
    """
    build = yaml.safe_load(build_file.read_text(encoding="utf-8"))
    targets = build["granite.build"]["targets"]

    for target_name, target in targets.items():
        for step in target.get("steps", []):
            if step.get("step_uri") != TUNING_STEP_URI:
                continue
            datasets = step["config"]["tuning_data_config"]["datasets"]
            for dataset in datasets:
                for handler in dataset.get("data_handlers", []):
                    if handler.get("name") != DATA_HANDLER:
                        continue
                    kwargs = dict(handler["arguments"].get("fn_kwargs") or {})
                    kwargs["_target"] = target_name
                    kwargs["_dataset"] = dataset.get("name")
                    return kwargs
            raise SystemExit(
                f"{build_file}: tuning target {target_name!r} has no {DATA_HANDLER} "
                "handler -- nothing to preflight."
            )

    raise SystemExit(f"{build_file}: no target uses {TUNING_STEP_URI}.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-file", type=Path, default=DEFAULT_BUILD_FILE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Tokenizer to render with.")
    parser.add_argument(
        "--patch-chat-template",
        action="store_true",
        help="Render with truncate_history_thinking defaulted to False. Required the "
        "moment your corpus has a second user turn; see TRAPS.md section 4.",
    )
    args = parser.parse_args(argv)

    if not args.build_file.is_file():
        print(f"{args.build_file} not found.", file=sys.stderr)
        return 4

    settings = handler_settings(args.build_file)
    max_seq_length = int(settings["max_seq_length"])
    conversation_column = settings.get("conversation_column", "messages")

    train_path = args.data_dir / UPLOAD_SUBDIR / TRAIN_FILE
    if not train_path.is_file():
        print(
            f"{train_path} not found; run `python -m src.triage.build_dataset` first.",
            file=sys.stderr,
        )
        return 4

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.patch_chat_template:
        tokenizer.chat_template = patched_chat_template(tokenizer)

    with train_path.open("r", encoding="utf-8") as fh:
        record = json.loads(fh.readline())
    if conversation_column not in record:
        print(
            f"{train_path}: records have no {conversation_column!r} column, which is what "
            f"the build's handler is configured to read.",
            file=sys.stderr,
        )
        return 4
    messages = record[conversation_column]

    problems = check_prefix_property(tokenizer, messages)
    example = mask_chat_example(tokenizer, messages, max_seq_length=max_seq_length)
    n_masked = example.n_masked

    prompt = tokenizer.decode(example.input_ids[:n_masked])
    response = tokenizer.decode(example.input_ids[n_masked:])

    print("=" * 78)
    print("PROMPT (masked, no loss)")
    print("=" * 78)
    print(prompt)
    print()
    print("=" * 78)
    print("RESPONSE (loss computed on these tokens)")
    print("=" * 78)
    print(response)
    print()

    reasoning_in_loss = "</think>" in response
    print(f"build file          : {args.build_file}")
    print(f"target / dataset    : {settings['_target']} / {settings['_dataset']}")
    print(f"data handler        : {DATA_HANDLER}")
    print(f"chat template       : {'patched (multi-turn safe)' if args.patch_chat_template else 'model default'}")
    print(f"conversation column : {conversation_column}")
    print(f"prompt tokens       : {n_masked}")
    print(f"response tokens     : {len(example.input_ids) - n_masked}")
    print(f"total tokens        : {len(example.input_ids)} (max_seq_length={max_seq_length})")
    print(f"mask is contiguous  : {example.contiguous}")
    print(
        f"prompt ends with    : {GENERATION_PROMPT_THINKING!r}"
        f" -> {prompt.endswith(GENERATION_PROMPT_THINKING)}"
    )
    print(f"reasoning in loss   : {reasoning_in_loss}")
    print(f"prefix property     : {'holds' if not problems else 'BROKEN'}")
    for problem in problems:
        print(f"  [warn] {problem}")
    if not reasoning_in_loss:
        print(
            "  [warn] the think block is not inside the response span -- the adapter "
            "would be trained to skip reasoning."
        )
    if problems:
        print(
            "  [warn] the masking handler measures one render and slices another, so the "
            "loss mask cannot be trusted. Re-run with --patch-chat-template, and set the "
            "patched template in the build's dataprocessor.chat_template."
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
