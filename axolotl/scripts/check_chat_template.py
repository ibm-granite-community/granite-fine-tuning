#!/usr/bin/env python3
"""Verify a model's chat template tokenizes its markers as single tokens.

Axolotl ships no Granite chat template (37 options, none of them granite),
so Granite 4.x must use `chat_template: tokenizer_default`. If a mismatched
template is used instead, its role markers tokenize into meaningless
sub-word fragments: training completes, loss falls, and the resulting
adapter is quietly corrupted. Nothing errors.

This makes that failure visible in seconds, before any GPU time is spent.
Exits non-zero if any marker fragments.

Usage: python scripts/check_chat_template.py [model_id]
"""

import sys

from transformers import AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "ibm-granite/granite-4.2-3b"
MARKERS = ["<|im_start|>", "<|im_end|>"]

tok = AutoTokenizer.from_pretrained(MODEL)

messages = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"},
]

print(f"model: {MODEL}")
print("=== rendered prompt ===")
rendered = tok.apply_chat_template(messages, tokenize=False)
print(rendered)

print("=== token accounting ===")
print(f"eos_token: {tok.eos_token!r} -> {tok.eos_token_id}")
print(f"pad_token: {tok.pad_token!r} -> {tok.pad_token_id}")
print(f"vocab_size: {len(tok)}")

ok = True
for marker in MARKERS:
    ids = tok.encode(marker, add_special_tokens=False)
    single = len(ids) == 1
    ok = ok and single
    verdict = "OK (single token)" if single else "FRAGMENTED -- TEMPLATE MISMATCH"
    print(f"{marker:>14s} -> ids={ids}  {verdict}")

# Encode the rendered string directly. apply_chat_template(tokenize=True)
# returns a dict of tensors in transformers 5.x, so len() on it counts keys
# rather than tokens -- which reported a meaningless "2" here before.
ids = tok.encode(rendered, add_special_tokens=False)
print(f"tokenized length: {len(ids)} tokens")
print(f"round-trip identical: {tok.decode(ids) == rendered}")

if "<think>" in rendered:
    print(
        "NOTE: this template injects <think></think> into the assistant turn. "
        "Every assistant response trained through it carries that prefix."
    )

print(f"RESULT: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
