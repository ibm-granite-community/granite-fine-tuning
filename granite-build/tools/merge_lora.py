"""Fold a LoRA adapter into its base model and save the result, so fm-eval has a plain
model to load.

Run by the `merge` target of builds/triage-tune-eval.yaml, from the granite-build/
directory of a fresh clone of this repo:

    python -u tools/merge_lora.py --lora_model_name_or_path <adapter> --output_dir <dir>

The base model is read from the adapter's own PeftConfig, and the tokenizer from the
adapter directory. The base's embeddings are resized to the tokenizer before the adapter
is loaded, because the adapter's modules_to_save carry embedding and head tables sized to
the tokenizer it was trained with.

CPU-only on purpose: merging is a load, a weight fold and a save.
"""

import argparse
import os

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lora_model_name_or_path", type=str, required=True)
    parser.add_argument(
        "--output_dir",
        type=str,
        required=False,
        help="defaults to <adapter path>_merged/",
    )
    parser.add_argument("--pad_to_multiple_of", type=int, required=False, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    print(args)
    path = args.lora_model_name_or_path
    output_dir = args.output_dir or path.rstrip("/") + "_merged/"

    peft_config = PeftConfig.from_pretrained(path)
    base_model = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path, torch_dtype=torch.bfloat16
    )
    print(f"Base model parameters {base_model.num_parameters()}")

    tokenizer = AutoTokenizer.from_pretrained(path)
    embedding_size = base_model.get_input_embeddings().weight.shape[0]
    print(f"embedding_size={embedding_size} len(tokenizer)={len(tokenizer)}")
    base_model.resize_token_embeddings(
        len(tokenizer), pad_to_multiple_of=args.pad_to_multiple_of, mean_resizing=False
    )

    merged = PeftModel.from_pretrained(base_model, path).merge_and_unload()
    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Files in {output_dir}:", " ".join(os.listdir(output_dir)))


if __name__ == "__main__":
    main()
