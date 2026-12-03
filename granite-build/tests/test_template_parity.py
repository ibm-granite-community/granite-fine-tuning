"""Pin the masking contract against the real Granite 4.2 tokenizer.

Needs `transformers` and the tokenizer (a few MB, no model weights, no GPU). Skips
cleanly when either is unavailable.

These tests encode the single most load-bearing fact in the project: the granite.build
tuning step decides which tokens carry loss by *measuring the length* of shorter renders
of the same conversation, so every shorter render has to be a token-exact prefix of the
full one. If a future Granite release breaks that, this is where it surfaces -- long
before anyone wonders why a fine-tuned adapter got *worse*.

When `fms_hf_tuning` is importable the parity test compares our reimplementation against
the step's actual handler, token for token.
"""

from __future__ import annotations

import pytest

from src.triage.gb_masking import (
    GENERATION_PROMPT_NO_THINKING,
    GENERATION_PROMPT_THINKING,
    IGNORE_INDEX,
    check_prefix_property,
    encode_chat,
    mask_chat_example,
    patch_chat_template,
    patched_chat_template,
    render_chat,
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
REASONING = "1. Chest pain with radiation.\n2. Cardiovascular.\n3. Diaphoresis.\n4. ACS."


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL)
    except Exception as exc:  # offline, rate-limited, gated
        pytest.skip(f"could not load {MODEL} tokenizer: {exc}")


@pytest.fixture(scope="module")
def patched_tokenizer(tokenizer):
    from transformers import AutoTokenizer

    other = AutoTokenizer.from_pretrained(MODEL)
    other.chat_template = patched_chat_template(tokenizer)
    return other


def single_turn(assistant_content: str | None = None) -> list[dict[str, str]]:
    content = assistant_content if assistant_content is not None else render_assistant_turn(REASONING, PAYLOAD)
    return [
        {"role": "system", "content": SYS},
        {"role": "user", "content": USR},
        {"role": "assistant", "content": content},
    ]


def multi_turn() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYS},
        {"role": "user", "content": "First presentation."},
        {"role": "assistant", "content": render_assistant_turn("first reasoning", PAYLOAD)},
        {"role": "user", "content": "Second presentation."},
        {"role": "assistant", "content": render_assistant_turn("second reasoning", PAYLOAD)},
    ]


# --------------------------------------------------------------------------------------
# Vocabulary facts
# --------------------------------------------------------------------------------------


def test_chatml_control_tokens_are_single_tokens(tokenizer):
    for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        assert len(tokenizer.encode(tok, add_special_tokens=False)) == 1, tok


def test_granite3_tokens_are_absent_from_vocab(tokenizer):
    """Why a hand-written Granite 3.x style template would be wrong for this vocab."""
    for tok in ("<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"):
        assert len(tokenizer.encode(tok, add_special_tokens=False)) > 1, tok


def test_eos_is_im_end(tokenizer):
    assert tokenizer.eos_token == "<|im_end|>"


# --------------------------------------------------------------------------------------
# The prefix property the masking arithmetic depends on
# --------------------------------------------------------------------------------------


def test_generation_prompt_ends_with_prefilled_think(tokenizer):
    prompt = render_chat(tokenizer, single_turn()[:2], add_generation_prompt=True)
    assert prompt.endswith(GENERATION_PROMPT_THINKING)


def test_thinking_suppressed_prompt_closes_the_block(tokenizer):
    """Why the nothink arm passes think_prefilled=False."""
    prompt = tokenizer.apply_chat_template(
        single_turn()[:2], add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    assert prompt.endswith(GENERATION_PROMPT_NO_THINKING)


def test_generation_prompt_is_a_token_prefix_of_the_training_text(tokenizer):
    """The invariant that makes both the loss mask and inference transfer work."""
    messages = single_turn()
    full = encode_chat(tokenizer, messages)
    prompt = encode_chat(tokenizer, messages[:2], add_generation_prompt=True)
    assert full[: len(prompt)] == prompt


def test_single_turn_prefix_property_holds(tokenizer):
    assert check_prefix_property(tokenizer, single_turn()) == []


def test_multi_turn_prefix_property_is_broken_on_the_stock_template(tokenizer):
    """The finding that shaped this repo.

    `truncate_history_thinking` (default True) rewrites an earlier assistant turn once a
    later user turn exists, so a prefix render is longer than the same span inside the
    full render. If a future Granite template stops doing that, this test fails and
    `patch_chat_template` can be retired.
    """
    problems = check_prefix_property(tokenizer, multi_turn())
    assert problems, "expected the stock template to violate the prefix property"


def test_patched_template_restores_the_prefix_property(patched_tokenizer):
    assert check_prefix_property(patched_tokenizer, multi_turn()) == []


def test_patch_is_a_single_targeted_change(tokenizer):
    original = tokenizer.chat_template
    patched = patch_chat_template(original)
    assert patched != original
    # `True` -> `False` is the only edit, so the template grows by exactly one character.
    assert len(patched) == len(original) + 1
    assert patched.count("truncate_history_thinking") == original.count("truncate_history_thinking")


def test_patch_rejects_an_unrecognised_template():
    with pytest.raises(ValueError, match="truncate_history_thinking"):
        patch_chat_template("{{ messages }}")


# --------------------------------------------------------------------------------------
# What actually ends up in the loss
# --------------------------------------------------------------------------------------


def test_single_turn_masks_exactly_the_generation_prompt(tokenizer):
    messages = single_turn()
    example = mask_chat_example(tokenizer, messages, max_seq_length=4096)
    expected = len(encode_chat(tokenizer, messages[:2], add_generation_prompt=True))
    assert example.n_masked == expected
    assert example.contiguous


def test_reasoning_is_inside_the_loss_span(tokenizer):
    """Reasoning carries loss by default here -- no flag turns it on."""
    example = mask_chat_example(tokenizer, single_turn(), max_seq_length=4096)
    loss_text = tokenizer.decode(example.loss_ids)
    prompt_text = tokenizer.decode(example.input_ids[: example.n_masked])

    # The opening tag is prefilled by the template, so it is masked; the body and the
    # closing tag carry loss. A naive check for '<think>' in the loss span would fail.
    assert prompt_text.endswith(GENERATION_PROMPT_THINKING)
    assert "</think>" in loss_text
    assert REASONING.splitlines()[0] in loss_text
    assert "<|im_end|>" in loss_text  # the model must learn to stop


def test_payload_is_inside_the_loss_span(tokenizer):
    example = mask_chat_example(tokenizer, single_turn(), max_seq_length=4096)
    loss_text = tokenizer.decode(example.loss_ids)
    assert '"triage_level"' in loss_text
    assert PAYLOAD["specialty"] in loss_text


def test_system_and_user_turns_are_fully_masked(tokenizer):
    example = mask_chat_example(tokenizer, single_turn(), max_seq_length=4096)
    loss_text = tokenizer.decode(example.loss_ids)
    assert SYS not in loss_text
    assert USR not in loss_text


def test_multi_turn_mask_is_wrong_on_the_stock_template(tokenizer):
    """The consequence of the broken prefix property, stated as facts about the labels.

    Two distinct kinds of damage, both silent: turn-boundary control tokens land inside
    the loss span, and the first turn's reasoning is masked out of it.
    """
    example = mask_chat_example(tokenizer, multi_turn(), max_seq_length=4096)
    loss_text = tokenizer.decode(example.loss_ids)

    assert "<|im_start|>" in loss_text, "expected turn-boundary tokens to leak into the loss"
    assert "first reasoning" not in loss_text, "expected the first turn's reasoning to be masked out"


def test_patched_template_masks_multi_turn_correctly(patched_tokenizer):
    example = mask_chat_example(patched_tokenizer, multi_turn(), max_seq_length=4096)
    loss_text = patched_tokenizer.decode(example.loss_ids)

    assert "<|im_start|>" not in loss_text
    assert "First presentation." not in loss_text
    assert "Second presentation." not in loss_text
    # Both turns' reasoning survives -- thinking in history is preserved, not collapsed.
    assert "first reasoning" in loss_text
    assert "second reasoning" in loss_text


def test_targets_without_think_tags_get_the_block_injected(tokenizer):
    """Why the corpus always emits explicit tags.

    Granite 4.2's template injects `<think></think>` when the assistant content has no
    tags at all. The mask still lands correctly -- `<think>\\n` and `<think></think>` are
    both two tokens -- but the loss then contains no reasoning to learn.
    """
    example = mask_chat_example(tokenizer, single_turn("Call emergency services."), max_seq_length=4096)
    prompt_text = tokenizer.decode(example.input_ids[: example.n_masked])
    loss_text = tokenizer.decode(example.loss_ids)
    assert prompt_text.endswith("<think></think>")
    assert "</think>" not in loss_text


# --------------------------------------------------------------------------------------
# Train/eval prompt agreement
# --------------------------------------------------------------------------------------


def test_evaluate_build_prompt_toggles_thinking(tokenizer):
    from src.triage.evaluate import build_prompt

    vignette = "A 58-year-old man with crushing chest pain."
    on = build_prompt(tokenizer, vignette, thinking=True)
    off = build_prompt(tokenizer, vignette, thinking=False)

    assert on.endswith(GENERATION_PROMPT_THINKING)
    assert off.endswith(GENERATION_PROMPT_NO_THINKING)
    assert on[: on.rindex("<think>")] == off[: off.rindex("<think>")]
    assert vignette in on


def test_eval_prompt_equals_the_masked_training_prefix(tokenizer):
    """A train/eval prompt mismatch is the classic 'adapter did nothing' cause."""
    from src.triage.evaluate import build_prompt

    vignette = "A 58-year-old man with crushing chest pain."
    messages = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(vignette)},
        {"role": "assistant", "content": render_assistant_turn(REASONING, PAYLOAD)},
    ]
    example = mask_chat_example(tokenizer, messages, max_seq_length=4096)
    masked_prefix = tokenizer.decode(example.input_ids[: example.n_masked])
    assert build_prompt(tokenizer, vignette, thinking=True) == masked_prefix


# --------------------------------------------------------------------------------------
# Parity with the real data handler
# --------------------------------------------------------------------------------------


def _real_handler():
    handlers = pytest.importorskip(
        "tuning.data.data_handlers", reason="fms-hf-tuning not installed"
    )
    return handlers.tokenize_and_apply_chat_template_with_masking


@pytest.mark.parametrize("conversation", ["single", "multi"])
def test_our_masking_matches_the_real_handler(tokenizer, conversation):
    """Our reimplementation must be token-identical to the step's own handler."""
    import transformers

    if int(transformers.__version__.split(".")[0]) >= 5:
        pytest.skip(
            "fms-hf-tuning's handler assumes apply_chat_template(tokenize=True) returns a "
            "tensor; transformers 5.x returns a BatchEncoding and the handler raises "
            "AttributeError. See requirements.txt for the pin."
        )
    handler = _real_handler()
    messages = single_turn() if conversation == "single" else multi_turn()

    theirs = handler(
        {"messages": messages},
        max_seq_length=4096,
        conversation_column="messages",
        tokenizer=tokenizer,
    )
    ours = mask_chat_example(tokenizer, messages, max_seq_length=4096)

    assert theirs["input_ids"].tolist() == ours.input_ids
    assert theirs["labels"].tolist() == ours.labels
    assert int((theirs["labels"] == IGNORE_INDEX).sum()) == ours.n_masked
