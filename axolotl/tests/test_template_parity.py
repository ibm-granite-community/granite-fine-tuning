"""Pin the template and loss-mask contract against the real Granite 4.2 tokenizer.

Needs `transformers` and the tokenizer (a few MB, no model weights, no GPU). Skips
cleanly when either is unavailable.

Two things get pinned here, and both are load-bearing:

1. **Template parity.** The text we train on must be a prefix-extension of the text we
   prompt with at inference. Under Axolotl this comes free from
   `chat_template: tokenizer_default`, but "free" is not "guaranteed" -- a Granite
   template revision could break it, and this is where that surfaces.

2. **The mask.** Axolotl finds turn boundaries by diffing a `[[dummy_message]]` render
   against the real one. Granite 4.2's template prepends `<think></think>` to content
   with no think tags, which is what keeps the prefilled `<think>` out of the loss while
   leaving the reasoning in it. That behaviour is upstream's, not ours, so it is worth a
   test: if either side changes, the adapter silently learns something different.

The `chatml` comparison tests are not aspirational -- they document why the obvious
alternative is worse, and they fail if that stops being true.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.triage.ax_template import (
    DUMMY_MESSAGE,
    IGNORE_INDEX,
    THOUGHT_WORDS,
    compute_labels,
    encode,
    find_turn,
    render,
)
from src.triage.prompts import TRIAGE_SYSTEM_PROMPT, build_user_prompt, render_assistant_turn

MODEL = "ibm-granite/granite-4.2-3b"

pytest.importorskip("transformers", reason="transformers not installed")

PAYLOAD = {
    "triage_level": "CRITICAL_EMERGENCY",
    "primary_system": "Cardiovascular",
    "recommended_action": "Call emergency services immediately.",
    "specialty": "Emergency Medicine",
}
SYS = "You are a clinical triage assistant."
USR = "A 58-year-old man with crushing chest pain radiating to the left arm."
REASONING = "1. Chest pain with radiation.\n2. Cardiovascular.\n3. Diaphoresis.\n4. CRITICAL_EMERGENCY."

# Axolotl's bundled bare-ChatML template, reproduced here so the comparison tests run
# without Axolotl installed. Kept byte-for-byte from
# axolotl/utils/chat_templates/templates/chatml.jinja (0.18.0).
CHATML_TEMPLATE = (
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}"
    "{% endif %}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + "
    "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}{% endif %}"
)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL)
    except Exception as exc:  # offline, rate-limited, gated
        pytest.skip(f"could not load {MODEL} tokenizer: {exc}")


@pytest.fixture(scope="module")
def turns():
    return [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(USR)},
        {"role": "assistant", "content": render_assistant_turn(REASONING, PAYLOAD)},
    ]


# ----------------------------------------------------------------- tokenizer facts


def test_chatml_control_tokens_are_single_tokens(tokenizer):
    for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        assert len(tokenizer.encode(tok, add_special_tokens=False)) == 1, tok


def test_granite3_tokens_are_absent_from_vocab(tokenizer):
    """Granite 3.x markup is not in this vocabulary -- 4.2 moved to ChatML."""
    for tok in ("<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"):
        assert len(tokenizer.encode(tok, add_special_tokens=False)) > 1, tok


def test_eos_is_im_end(tokenizer):
    assert tokenizer.eos_token == "<|im_end|>"


def test_no_bos_or_eos_is_auto_added(tokenizer):
    """Why `add_special_tokens=False` is safe -- and why nothing needs a prefix slot."""
    assert tokenizer.encode("") == []


# --------------------------------------------------------------- template parity


def test_generation_prompt_is_a_prefix_of_the_training_text(tokenizer, turns):
    """The invariant that makes the adapter transfer to inference."""
    prompt_on = render(
        tokenizer, turns[:2], add_generation_prompt=True, enable_thinking=True
    )
    assert prompt_on.endswith("<|im_start|>assistant\n<think>\n")
    assert render(tokenizer, turns).startswith(prompt_on)


def test_thinking_suppressed_prompt_closes_the_block(tokenizer, turns):
    """Why the nothink arm passes think_prefilled=False."""
    prompt_off = render(
        tokenizer, turns[:2], add_generation_prompt=True, enable_thinking=False
    )
    assert prompt_off.endswith("<think></think>")


def test_assistant_content_is_passed_through_verbatim(tokenizer):
    """Granite's template only trims assistant content -- our delimiters survive intact."""
    content = render_assistant_turn(REASONING, PAYLOAD)
    text = render(tokenizer, [{"role": "user", "content": USR}, {"role": "assistant", "content": content}])
    assert f"<|im_start|>assistant\n{content}<|im_end|>\n" in text


def test_evaluate_build_prompt_toggles_thinking(tokenizer):
    """The eval harness's thinking switch must land on the right prompt suffix."""
    from src.triage.evaluate import build_prompt

    vignette = "A 58-year-old man with crushing chest pain."
    on = build_prompt(tokenizer, vignette, thinking=True)
    off = build_prompt(tokenizer, vignette, thinking=False)

    assert on.endswith("<|im_start|>assistant\n<think>\n")
    assert off.endswith("<|im_start|>assistant\n<think></think>")
    # Same prompt body; only the assistant-turn opening differs.
    assert on[: on.rindex("<think>")] == off[: off.rindex("<think>")]
    assert vignette in on


def test_eval_prompt_matches_training_prompt(tokenizer, turns):
    """A train/eval prompt mismatch is the classic 'adapter did nothing' cause."""
    from src.triage.evaluate import build_prompt

    vignette = "A 58-year-old man with crushing chest pain."
    eval_turns = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(vignette)},
    ]
    expected = render(
        tokenizer, eval_turns, add_generation_prompt=True, enable_thinking=True
    )
    assert build_prompt(tokenizer, vignette, thinking=True) == expected


# ------------------------------------------------------------------- the loss mask


def test_dummy_probe_render_gets_an_empty_think_block(tokenizer):
    """The upstream behaviour the whole mask depends on.

    Granite's template prepends `<think></think>` to assistant content that contains
    neither tag. Axolotl's boundary probe substitutes exactly `[[dummy_message]]`, which
    contains neither -- so the probe render and the real render share the `<think>`
    token and diverge immediately after it.
    """
    probe = render(tokenizer, [{"role": "assistant", "content": DUMMY_MESSAGE}])
    assert f"<think></think>{DUMMY_MESSAGE}" in probe


def test_assistant_span_excludes_the_prefilled_think_open(tokenizer, turns):
    start, end = find_turn(tokenizer, turns, 2)
    assert start != -1 and end != -1
    ids = encode(tokenizer, turns)
    span = tokenizer.decode(ids[start:end])
    assert "<think>" not in span, "the prefilled opening tag must not carry loss"
    assert "</think>" in span, "the closing tag must carry loss -- the model emits it"


def test_reasoning_and_payload_are_both_in_the_loss(tokenizer, turns):
    input_ids, labels = compute_labels(tokenizer, turns)
    trained = tokenizer.decode([t for t, l in zip(input_ids, labels) if l != IGNORE_INDEX])
    assert REASONING.splitlines()[0] in trained
    assert PAYLOAD["specialty"] in trained
    assert "</think>" in trained


def test_system_and_user_turns_are_masked(tokenizer, turns):
    input_ids, labels = compute_labels(tokenizer, turns)
    trained = tokenizer.decode([t for t, l in zip(input_ids, labels) if l != IGNORE_INDEX])
    assert "clinical triage assistant" not in trained  # system prompt
    assert "Assign the triage disposition" not in trained  # user turn


def test_eos_is_trained_so_the_model_learns_to_stop(tokenizer, turns):
    input_ids, labels = compute_labels(tokenizer, turns, train_on_eos="turn")
    trained_ids = [t for t, l in zip(input_ids, labels) if l != IGNORE_INDEX]
    assert tokenizer.eos_token_id in trained_ids

    _, labels_none = compute_labels(tokenizer, turns, train_on_eos="none")
    trained_none = [t for t, l in zip(input_ids, labels_none) if l != IGNORE_INDEX]
    assert tokenizer.eos_token_id not in trained_none


def test_trained_span_is_contiguous(tokenizer, turns):
    """Single-turn data should give one unbroken span; gaps mean the diff went wrong."""
    _, labels = compute_labels(tokenizer, turns)
    idx = [i for i, l in enumerate(labels) if l != IGNORE_INDEX]
    assert idx == list(range(idx[0], idx[-1] + 1))


def test_span_starts_on_the_newline_after_think(tokenizer, turns):
    """Documents the one-token overshoot, so nobody hunts for it as a bug.

    The probe render's `<think></think>` and the real render's `<think>\\n` share only
    the `<think>` token, so the diff starts on the newline -- which is also prefilled at
    inference. Harmless, but it is the reason `trained tokens` is one more than you would
    derive by hand.
    """
    start, _ = find_turn(tokenizer, turns, 2)
    ids = encode(tokenizer, turns)
    assert tokenizer.decode([ids[start]]) == "\n"
    assert tokenizer.decode([ids[start - 1]]) == "<think>"


# ------------------------------------------------- why not chat_template: chatml


def test_chatml_produces_identical_training_text(tokenizer, turns):
    """The reason `chatml` is tempting: for single-turn data the text is the same."""
    assert render(tokenizer, turns) == tokenizer.apply_chat_template(
        turns, chat_template=CHATML_TEMPLATE, add_generation_prompt=False, tokenize=False
    )


def test_chatml_pulls_the_prefilled_think_into_the_loss(tokenizer, turns):
    """...and the reason it is still wrong: the boundary probe injects nothing."""
    def enc(msgs):
        return tokenizer.apply_chat_template(
            msgs, chat_template=CHATML_TEMPLATE, tokenize=True, return_dict=False
        )

    dummy = enc(turns[:2] + [{"role": "assistant", "content": DUMMY_MESSAGE}])
    full = enc(turns)
    start = next(i for i in range(min(len(dummy), len(full))) if dummy[i] != full[i])
    assert tokenizer.decode([full[start]]) == "<think>"


def test_chatml_generation_prompt_drops_the_think_prefill(tokenizer, turns):
    """Axolotl saves the selected template beside the adapter, so this ships to serving."""
    prompt = tokenizer.apply_chat_template(
        turns[:2], chat_template=CHATML_TEMPLATE, add_generation_prompt=True, tokenize=False
    )
    assert prompt.endswith("<|im_start|>assistant\n")
    assert "<think>" not in prompt


# ------------------------------------------------- reasoning_content is a different target


def test_reasoning_content_field_changes_the_separator(tokenizer):
    """Why this project keeps the think block inside `content`.

    Axolotl can read reasoning from a separate `reasoning_content` field. Granite's
    template then emits a single `\\n` after `</think>` instead of the `\\n\\n` produced by
    embedding it in `content` -- the same data, a different training target. Either is
    self-consistent; mixing them is not.
    """
    in_content = render(
        tokenizer,
        [{"role": "assistant", "content": render_assistant_turn(REASONING, PAYLOAD)}],
    )
    separate = render(
        tokenizer,
        [
            {
                "role": "assistant",
                "content": "```json\n" + json.dumps(PAYLOAD, indent=2) + "\n```",
                "reasoning_content": REASONING,
            }
        ],
    )
    assert THOUGHT_WORDS[1] in in_content
    assert THOUGHT_WORDS[1] not in separate
    assert "\n</think>\n" in separate
    assert in_content != separate


# ------------------------------------------------------------- corpus round-trip


def test_shipped_corpus_masks_correctly(tokenizer):
    """The real first training record, through the real mask computation."""
    path = Path(__file__).resolve().parent.parent / "data" / "med_triage_train.jsonl"
    if not path.is_file():
        pytest.skip("run `python -m src.triage.build_dataset` first")

    with path.open("r", encoding="utf-8") as fh:
        record = json.loads(fh.readline())

    input_ids, labels = compute_labels(tokenizer, record["messages"])
    trained = tokenizer.decode([t for t, l in zip(input_ids, labels) if l != IGNORE_INDEX])
    assert "</think>" in trained
    assert "<think>" not in trained
    assert trained.rstrip().endswith("<|im_end|>")
