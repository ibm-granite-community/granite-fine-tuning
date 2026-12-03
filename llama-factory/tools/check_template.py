"""Prove the `granite42` template matches Granite 4.2's own chat template.

No GPU, no model weights -- downloads the tokenizer only (a few MB). Run it after
installing the template, after upgrading LLaMA Factory or transformers, and before
spending any compute on a run.

    python tools/check_template.py
    python tools/check_template.py --model ibm-granite/granite-4.2-8b

What it checks, and why each one matters:

1. The ChatML control tokens are single tokens in this vocabulary, and Granite 3.x
   role markup is absent from it -- which is why the stock `granite3`/`granite4`
   templates train on BPE noise rather than control tokens.
2. Training text equals what the tokenizer's own template produces. If these differ,
   the model is trained on one sequence and prompted with another.
3. The thinking-on generation prompt is a prefix of the training text, and the
   `<think>` tag falls inside the loss-bearing span rather than the prompt.
4. The thinking-off generation prompt is byte-exact against the tokenizer's, which is
   what `thought_words=("<think>", "</think>")` buys.
5. LLaMA Factory's own template auto-parse is still broken for this checkpoint. If
   this check ever fails, the custom template is no longer needed.

Exits nonzero on the first mismatch, and prints both strings when it does.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "template"))

DEFAULT_MODEL = "ibm-granite/granite-4.2-3b"

SYSTEM = "You are a triage assistant."
USER = "Patient presentation: chest pain, diaphoresis."
REASONING = "1. Salient findings.\n2. System involved."
ANSWER = '```json\n{"triage_level": "CRITICAL_EMERGENCY"}\n```'

GRANITE3_TOKENS = ("<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>")
CHATML_TOKENS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")


class Failure(Exception):
    pass


def compare(label: str, got: str, want: str) -> None:
    if got != want:
        raise Failure(f"{label}\n  llamafactory: {got!r}\n  tokenizer:    {want!r}")

    print(f"  ok  {label}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    from granite42 import GRANITE42, THOUGHT_WORDS, register_granite42
    from llamafactory.data.template import TEMPLATES, ReasoningTemplate, parse_template

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    register_granite42()
    template = TEMPLATES[GRANITE42]
    template.fix_special_tokens(tokenizer)

    target = f"{THOUGHT_WORDS[0]}\n{REASONING}\n{THOUGHT_WORDS[1]}\n\n{ANSWER}"
    messages = [{"role": "user", "content": USER}, {"role": "assistant", "content": target}]

    def render(enable_thinking: bool) -> tuple[str, str]:
        template.enable_thinking = enable_thinking
        template.preserve_thinking = False
        prompt_ids, response_ids = template.encode_oneturn(tokenizer, messages, system=SYSTEM)
        return tokenizer.decode(prompt_ids), tokenizer.decode(response_ids)

    def official(enable_thinking: bool, *, with_answer: bool = False) -> str:
        turns = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
        if with_answer:
            turns.append({"role": "assistant", "content": target})

        return tokenizer.apply_chat_template(
            turns,
            add_generation_prompt=not with_answer,
            tokenize=False,
            enable_thinking=enable_thinking,
        )

    print(f"model: {args.model}")
    print(f"template: {GRANITE42} ({type(template).__name__})")
    print(f"thought_words: {THOUGHT_WORDS!r}\n")

    try:
        print("vocabulary")
        for token in CHATML_TOKENS:
            ids = tokenizer.encode(token, add_special_tokens=False)
            if len(ids) != 1:
                raise Failure(f"{token} is {len(ids)} tokens, expected 1")

            print(f"  ok  {token} = {ids[0]}")

        for token in GRANITE3_TOKENS:
            n = len(tokenizer.encode(token, add_special_tokens=False))
            if n == 1:
                raise Failure(f"{token} is a single token -- Granite 3.x markup is in this vocab?")

            print(f"  ok  {token} absent ({n} BPE pieces)")

        if tokenizer.eos_token != "<|im_end|>":
            raise Failure(f"eos_token is {tokenizer.eos_token!r}, expected '<|im_end|>'")

        print("  ok  eos_token is <|im_end|> (no replace_eos needed)")

        print("\nthinking enabled")
        prompt, response = render(True)
        compare("training text == tokenizer's own render", prompt + response, official(True, with_answer=True))

        want_prompt = official(True)
        if not (prompt + response).startswith(want_prompt):
            raise Failure(
                "generation prompt is not a prefix of the training text\n"
                f"  training:   {(prompt + response)[: len(want_prompt)]!r}\n"
                f"  generation: {want_prompt!r}"
            )

        print("  ok  generation prompt is a prefix of the training text")

        if THOUGHT_WORDS[0] in prompt:
            raise Failure("the opening think tag is in the prompt, so reasoning is masked out of the loss")

        if THOUGHT_WORDS[0] not in response:
            raise Failure("the opening think tag is missing from the loss-bearing span")

        print("  ok  reasoning falls inside the loss-bearing span")

        print("\nthinking suppressed")
        prompt, response = render(False)
        compare("generation prompt", prompt, official(False))
        if THOUGHT_WORDS[1] in response:
            raise Failure(f"the closing tag leaked into the trained span: {response!r}")

        print("  ok  the empty block is in the prompt, not the loss-bearing span")

        print("\nauto-parse (why this template exists)")
        derived = parse_template(tokenizer)
        if isinstance(derived, ReasoningTemplate):
            print("  !!  LLaMA Factory now derives a ReasoningTemplate for this checkpoint.")
            print("      The custom template may no longer be necessary -- re-check §3 of TRAPS.md.")
        else:
            slot = derived.format_assistant.slots[0]
            print(f"  ok  auto-parse still yields {type(derived).__name__} with assistant slot {slot!r}")
            print("      (thinking control would be silently ignored)")

    except Failure as exc:
        print(f"\nFAIL {exc}", file=sys.stderr)
        return 1

    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
