"""Show which tokens the loss is computed on, without loading model weights.

LLaMA Factory prints this itself at the start of every training run, just after
preprocessing and before it touches the model -- so on a machine with a GPU you can
simply read the `inputs:` / `labels:` block in your training log. This script runs the
same preprocessing and calls the same printer, so you can check the mask on a laptop
before queueing anything.

    python tools/show_mask.py
    python tools/show_mask.py --config configs/granite42_qlora.yaml
    python tools/show_mask.py --set dataset=med_triage_eval

`inputs:` is the whole rendered sequence. `labels:` is only the part that carries
gradient. For a reasoning fine-tune, `labels:` must begin with `<think>`; if it does
not, the model is not being taught to reason and the run will look fine anyway.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO / "configs" / "granite42_qlora.yaml"


def load_config(path: Path, overrides: list[str]) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for item in overrides:
        if "=" not in item:
            sys.exit(f"--set expects KEY=VALUE, got {item!r}")

        key, _, raw = item.partition("=")
        config[key.strip()] = yaml.safe_load(raw)

    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)

    # Relative dataset_dir in the config is relative to the repo, not to cwd.
    if not Path(config.get("dataset_dir", "data")).is_absolute():
        config["dataset_dir"] = str(REPO / config.get("dataset_dir", "data"))

    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    with tempfile.TemporaryDirectory() as tmp:
        # Nothing is written here, but LLaMA Factory validates the path.
        config["output_dir"] = tmp
        config["report_to"] = "none"

        try:
            model_args, data_args, training_args, *_ = get_train_args(config)
        except ValueError as exc:
            if "bf16" not in str(exc) and "fp16" not in str(exc):
                raise

            # No accelerator here; the mask does not depend on compute dtype.
            print(f"[note] {exc}\n[note] retrying with bf16/fp16 off -- the loss mask is unaffected.\n")
            config["bf16"] = False
            config["fp16"] = False
            model_args, data_args, training_args, *_ = get_train_args(config)

        tokenizer_module = load_tokenizer(model_args)
        template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)

        print(f"template class : {type(template).__name__}")
        print(f"thought_words  : {template.thought_words!r}\n")

        # get_dataset prints the first example through LLaMA Factory's own printer.
        dataset_module = get_dataset(
            template, model_args, data_args, training_args, stage="sft", **tokenizer_module
        )

    dataset = dataset_module.get("train_dataset")
    if dataset is None:
        print("no train_dataset in this config", file=sys.stderr)
        return 1

    example = next(iter(dataset))
    tokenizer = tokenizer_module["tokenizer"]
    trained = [t for t in example["labels"] if t != -100]
    decoded = tokenizer.decode(trained, skip_special_tokens=False)

    print(f"\nprompt tokens  : {len(example['input_ids']) - len(trained)}")
    print(f"trained tokens : {len(trained)}")
    print(f"total          : {len(example['input_ids'])} (cutoff_len={data_args.cutoff_len})")

    open_tag, close_tag = template.thought_words
    in_loss = decoded.lstrip().startswith(open_tag) and close_tag in decoded
    print(f"reasoning in loss: {in_loss}")
    if not in_loss:
        print(
            "\nThe trained span does not open with a reasoning block. Either the targets "
            f"carry no {open_tag} block, or enable_thinking is false.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
