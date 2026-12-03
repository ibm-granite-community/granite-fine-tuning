"""Run the QLoRA SFT, with the checks worth running before you spend GPU hours.

Use Axolotl's own CLI to train: `axolotl train configs/...yaml`. Nothing has to be
registered in-process, and Axolotl exposes every config key as a CLI flag, so per-run
overrides need nothing from this module -- `axolotl train cfg.yaml --num-epochs 1
--lora-r 16` is the idiomatic form. This module exists for the two things the CLI does
not do:

    python -m src.triage.train --preflight   # render one example, show the loss mask
    python -m src.triage.train --dry-run     # validate the config, print it, stop

`--dry-run` runs `check_config`, which rejects mistakes Axolotl itself accepts without
complaint (see that function). `--preflight` shows the loss mask without a GPU, without
model weights and -- unlike `axolotl preprocess --debug`, which does the same job
authoritatively -- without Axolotl installed, because `ax_template.compute_labels`
reimplements the boundary search. If you have Axolotl, prefer `axolotl preprocess
--debug`; when Axolotl is importable preflight uses the real strategy anyway and says so.

Running this module with no flags trains, by handing the config to `axolotl train`. That
is a convenience for the pipeline runner, not the recommended entry point.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from .ax_template import (
    CHAT_TEMPLATE,
    IGNORE_INDEX,
    THOUGHT_WORDS,
    axolotl_version,
    compute_labels,
    labels_via_axolotl,
)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return config


def check_config(config: dict[str, Any]) -> list[str]:
    """Catch the mistakes that silently produce a bad adapter.

    Every item here is a failure Axolotl itself accepts without complaint.
    """
    problems: list[str] = []

    template = config.get("chat_template", CHAT_TEMPLATE)
    if template != CHAT_TEMPLATE:
        problems.append(
            f"chat_template is {template!r}; expected {CHAT_TEMPLATE!r}. Anything else "
            "replaces Granite 4.2's own template, which both pulls the prefilled "
            "<think> token into the loss span and overwrites the chat template saved "
            "next to the adapter (losing enable_thinking at inference)."
        )
    if config.get("train_on_inputs") is True:
        problems.append("train_on_inputs must be false to train on outputs only.")
    if config.get("load_in_4bit") and config.get("adapter") != "qlora":
        problems.append(
            "load_in_4bit needs adapter: qlora -- with adapter: lora Axolotl builds no "
            "4-bit BitsAndBytesConfig and the flag is ignored."
        )
    if config.get("adapter") == "qlora" and not config.get("load_in_4bit"):
        problems.append("adapter: qlora requires load_in_4bit: true.")
    if config.get("load_in_4bit") and not (config.get("bf16") or config.get("fp16")):
        problems.append(
            "set bf16: true -- it is also the 4-bit compute dtype, and defaulting to "
            "fp32 compute defeats the point of the quantization."
        )
    if config.get("test_datasets") and config.get("val_set_size"):
        problems.append("test_datasets and a non-zero val_set_size are mutually exclusive.")

    for key in ("datasets", "test_datasets"):
        for i, entry in enumerate(config.get(key) or []):
            where = f"{key}[{i}]"
            if entry.get("type") != "chat_template":
                problems.append(f"{where}.type should be 'chat_template', got {entry.get('type')!r}.")
            if entry.get("train_on_eos") == "none":
                problems.append(
                    f"{where}.train_on_eos is 'none', so <|im_end|> is never trained "
                    "and the adapter will not learn to stop."
                )
            roles = entry.get("roles_to_train")
            if roles is not None and "assistant" not in roles:
                problems.append(f"{where}.roles_to_train omits 'assistant'; nothing would be trained.")

    if not config.get("datasets"):
        problems.append("no `datasets:` entry; run build_dataset first and point the config at it.")

    return problems


def _first_record(config: dict[str, Any]) -> dict[str, Any]:
    entry = (config.get("datasets") or [{}])[0]
    path = Path(entry.get("path", "data/med_triage_train.jsonl"))
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found -- run `python -m src.triage.build_dataset` first."
        )
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return json.loads(line)
    raise ValueError(f"{path} is empty")


def preflight(config: dict[str, Any]) -> int:
    """Render one real training example and show exactly which tokens carry loss."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], trust_remote_code=config.get("trust_remote_code", True)
    )
    messages = _first_record(config)["messages"]
    sequence_len = int(config.get("sequence_len", 4096))

    ax_version = axolotl_version()
    source = "axolotl (authoritative)"
    try:
        if ax_version is None:
            raise ImportError("axolotl is not installed")
        input_ids, labels = labels_via_axolotl(
            tokenizer, messages, sequence_len=sequence_len
        )
    except Exception as exc:  # noqa: BLE001 - any Axolotl failure falls back
        if ax_version is not None:
            print(f"[warn] real Axolotl path failed ({exc}); using the local port.")
        source = "local port of axolotl find_turn (install axolotl to confirm)"
        input_ids, labels = compute_labels(tokenizer, messages)

    trained_idx = [i for i, lab in enumerate(labels) if lab != IGNORE_INDEX]
    if not trained_idx:
        print("[fail] no token carries loss at all. Check roles_to_train and the data format.")
        return 1
    first, last = trained_idx[0], trained_idx[-1]
    trained = [input_ids[i] for i in trained_idx]
    trained_text = tokenizer.decode(input_ids[first : last + 1])
    interior_masked = (last - first + 1) - len(trained_idx)

    print("=" * 78)
    print("MASKED PREFIX (no loss)")
    print("=" * 78)
    print(tokenizer.decode(input_ids[:first]))
    print()
    print("=" * 78)
    print(f"TRAINED SPAN (loss on tokens {first}..{last})")
    print("=" * 78)
    print(trained_text)
    print()
    if interior_masked:
        print(f"[note] {interior_masked} token(s) inside the span are masked.")
    if last + 1 < len(input_ids):
        print(f"masked tail          : {tokenizer.decode(input_ids[last + 1:])!r}")

    reasoning_in_loss = "</think>" in trained_text
    think_open_masked = "<think>" not in trained_text
    eos_trained = tokenizer.eos_token_id in trained

    print(f"mask computed by     : {source}")
    print(f"axolotl version      : {ax_version or 'not installed'}")
    print(f"chat_template        : {config.get('chat_template', CHAT_TEMPLATE)}")
    print(f"thought words        : {THOUGHT_WORDS!r}")
    print(f"total tokens         : {len(input_ids)} (sequence_len={sequence_len})")
    print(f"trained tokens       : {len(trained)}")
    print(f"reasoning in loss    : {reasoning_in_loss}")
    print(f"prefilled <think> masked : {think_open_masked}")
    print(f"eos in loss          : {eos_trained}")

    ok = True
    if not reasoning_in_loss:
        ok = False
        print(
            "  [fail] the think block is not inside the trained span -- the adapter "
            "would be trained to skip reasoning. Check that the target text really "
            f"contains {THOUGHT_WORDS[0]!r} ... {THOUGHT_WORDS[1]!r}."
        )
    if not think_open_masked:
        print(
            "  [warn] the opening <think> is inside the loss span. Expected with "
            "`chat_template: chatml`; with tokenizer_default it means the template "
            "stopped prepending <think></think> to the boundary probe."
        )
    if not eos_trained:
        print(
            "  [warn] <|im_end|> is not trained; the adapter may not learn to stop. "
            "Check train_on_eos on the dataset entry."
        )
    if len(input_ids) > sequence_len:
        ok = False
        print(f"  [fail] this example is longer than sequence_len and would be truncated.")

    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA SFT for Granite 4.2 3B triage.")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/granite42_3b_qlora_triage.yaml")
    )
    parser.add_argument("--preflight", action="store_true", help="Show the loss mask and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the config and exit.")
    parser.add_argument(
        "--launcher",
        choices=("accelerate", "torchrun", "python"),
        default="accelerate",
        help="Passed through to `axolotl train`. accelerate is Axolotl's own default.",
    )
    parser.epilog = (
        "To override a config key for one run, use Axolotl's own flags: "
        "`axolotl train configs/granite42_3b_qlora_triage.yaml --num-epochs 1`. "
        "Every key in the config has one."
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)

    problems = check_config(config)
    if problems:
        print("Config problems:")
        for p in problems:
            print(f"  - {p}")
        return 2

    if args.dry_run:
        print(yaml.safe_dump(config, sort_keys=False).rstrip())
        print("\nconfig OK")
        return 0

    if args.preflight:
        return preflight(config)

    if axolotl_version() is None:
        print(
            "Axolotl is not installed.\n"
            "Install it with:  pip install -r requirements.txt\n"
            "(Install torch from your vendor's index first; see that file's header.)",
            file=sys.stderr,
        )
        return 3

    cmd = ["axolotl", "train", str(args.config), "--launcher", args.launcher]
    print(f"$ {' '.join(cmd)}", flush=True)
    completed = subprocess.run(cmd, check=False)

    if completed.returncode == 0:
        print(f"\nadapter written to: {config['output_dir']}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
