"""The Granite 4.2 masking contract used by the granite.build tuning step.

The tuning step does not own a chat-template registry. Its
`tokenize_and_apply_chat_template_with_masking` data handler calls
`tokenizer.apply_chat_template` and then decides which tokens carry loss purely by
*measuring lengths* of shorter renders:

    labels = input_ids.clone()
    for each non-assistant message i:
        start = len(apply_chat_template(messages[:i],   add_generation_prompt=False))
        end   = len(apply_chat_template(messages[:i+1], add_generation_prompt=True))
        labels[start:end] = -100

That is elegant -- the model's own template is the single source of truth, so there is
no hand-rolled ChatML to get wrong -- but it rests on one unstated assumption:

    every shorter render must be a *token-exact prefix* of the full render.

For Granite 4.2 that assumption holds for single-turn data and **breaks for multi-turn
data**, because the template's `truncate_history_thinking` flag (default `True`)
rewrites earlier assistant turns down to `<think></think>` once a later user turn
exists. A prefix render has no later user turn, so it keeps the reasoning and comes out
*longer* than the same span inside the full render. Every subsequent index is then
shifted and the mask lands in the wrong place: prompt tokens end up unmasked and
earn a gradient. `check_prefix_property` detects exactly this, and
`patch_chat_template` fixes it by flipping that one default.

This module is a faithful, dependency-light reimplementation of the handler so the
contract can be inspected on a laptop before any GPU is booked.
`tests/test_template_parity.py` asserts it is token-identical to the real handler
whenever `fms_hf_tuning` is importable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

__all__ = [
    "IGNORE_INDEX",
    "GENERATION_PROMPT_THINKING",
    "GENERATION_PROMPT_NO_THINKING",
    "TRUNCATE_HISTORY_ANCHOR",
    "CONVERSATION_COLUMN",
    "DATA_HANDLER",
    "encode_chat",
    "render_chat",
    "MaskedExample",
    "mask_chat_example",
    "check_prefix_property",
    "patch_chat_template",
    "patched_chat_template",
]

IGNORE_INDEX = -100

#: Name of the data handler in the tuning step's `data_handlers` list. Chosen because
#: it is the only stock handler that both templates *and* masks in one pass; the
#: `response_template` handlers cannot express "mask up to the prefilled think tag".
DATA_HANDLER = "tokenize_and_apply_chat_template_with_masking"

#: The column the handler reads. Must match what `build_dataset.py` writes.
CONVERSATION_COLUMN = "messages"

#: How Granite 4.2 terminates a generation prompt. The opening think tag is
#: *prefilled* by the template, which is why it lands on the masked side of the
#: boundary while the reasoning body and the closing tag stay in the loss.
GENERATION_PROMPT_THINKING = "<|im_start|>assistant\n<think>\n"
GENERATION_PROMPT_NO_THINKING = "<|im_start|>assistant\n<think></think>"

#: The exact line in Granite 4.2's Jinja template that `patch_chat_template` rewrites.
TRUNCATE_HISTORY_ANCHOR = (
    "{%- set truncate_history_thinking = truncate_history_thinking "
    "if truncate_history_thinking is defined else True %}"
)


def _as_ids(result: Any) -> list[int]:
    """Normalise whatever `apply_chat_template(tokenize=True)` returned into ids.

    transformers 4.x returns `list[int]`; transformers 5.x returns a `BatchEncoding`.
    The real handler assumes a torch tensor and therefore raises `AttributeError` on
    transformers 5.x -- see `tests/test_template_parity.py`. We accept all three so
    that preflight works regardless of which transformers the caller happens to have.
    """
    if hasattr(result, "input_ids"):  # BatchEncoding / ModelOutput
        result = result.input_ids
    elif isinstance(result, dict) and "input_ids" in result:
        result = result["input_ids"]
    if hasattr(result, "tolist"):  # torch.Tensor / np.ndarray
        result = result.tolist()
    if result and isinstance(result[0], (list, tuple)):  # batch of one
        result = result[0]
    return [int(i) for i in result]


def encode_chat(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    max_seq_length: int | None = None,
) -> list[int]:
    """Token ids for `messages` under the tokenizer's own chat template."""
    return _as_ids(
        tokenizer.apply_chat_template(
            conversation=list(messages),
            tokenize=True,
            padding=False,
            truncation=max_seq_length is not None,
            max_length=max_seq_length,
            add_generation_prompt=add_generation_prompt,
        )
    )


def render_chat(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """The same render as `encode_chat`, as text. Handy in reports and tests."""
    return tokenizer.apply_chat_template(
        conversation=list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


@dataclass
class MaskedExample:
    """One tokenized training example with its loss mask."""

    input_ids: list[int]
    labels: list[int]
    """`IGNORE_INDEX` wherever no loss is computed."""

    @property
    def n_masked(self) -> int:
        return sum(1 for l in self.labels if l == IGNORE_INDEX)

    @property
    def loss_ids(self) -> list[int]:
        return [i for i, l in zip(self.input_ids, self.labels) if l != IGNORE_INDEX]

    @property
    def contiguous(self) -> bool:
        """True when the mask is one leading block, i.e. a clean prompt/response split.

        A False here on single-turn data means the prefix assumption broke and the
        handler masked a hole in the middle of the sequence.
        """
        seen_loss = False
        for label in self.labels:
            if label != IGNORE_INDEX:
                seen_loss = True
            elif seen_loss:
                return False
        return True


def mask_chat_example(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    max_seq_length: int | None = None,
) -> MaskedExample:
    """Reimplementation of the tuning step's chat-template masking handler.

    Deliberately mirrors the upstream control flow, including the `break` once the
    boundary passes `max_seq_length`, so that a disagreement between this and the real
    handler is a real finding rather than an artefact of a tidier rewrite.
    """
    messages = list(messages)
    if not messages:
        raise ValueError(f"column {CONVERSATION_COLUMN!r} must not be empty")

    input_ids = encode_chat(tokenizer, messages, max_seq_length=max_seq_length)
    labels = list(input_ids)

    for idx, message in enumerate(messages):
        if message.get("role") == "assistant":
            continue

        start = (
            0
            if idx == 0
            else len(encode_chat(tokenizer, messages[:idx], max_seq_length=max_seq_length))
        )
        # A generation prompt is appended only when an assistant turn follows, so that
        # the prefilled `<|im_start|>assistant\n<think>\n` is masked rather than learned.
        next_is_assistant = (
            idx < len(messages) - 1 and messages[idx + 1].get("role") == "assistant"
        )
        end = len(
            encode_chat(
                tokenizer,
                messages[: idx + 1],
                add_generation_prompt=next_is_assistant,
                max_seq_length=max_seq_length,
            )
        )
        for position in range(start, min(end, len(labels))):
            labels[position] = IGNORE_INDEX
        if max_seq_length and end >= max_seq_length:
            break

    return MaskedExample(input_ids=input_ids, labels=labels)


def check_prefix_property(
    tokenizer: Any, messages: Sequence[dict[str, Any]]
) -> list[str]:
    """Report every render whose tokens are not a prefix of the full render.

    This is the assumption the length-arithmetic masking depends on. An empty list
    means the loss mask is trustworthy for these messages; anything else means the
    handler is measuring one string and slicing another.
    """
    messages = list(messages)
    full = encode_chat(tokenizer, messages)
    problems: list[str] = []

    for idx in range(1, len(messages) + 1):
        for add_gen in (False, True):
            if add_gen and (idx >= len(messages) or messages[idx].get("role") != "assistant"):
                continue
            partial = encode_chat(tokenizer, messages[:idx], add_generation_prompt=add_gen)
            if full[: len(partial)] != partial:
                problems.append(
                    f"messages[:{idx}] (add_generation_prompt={add_gen}) is not a token "
                    f"prefix of the full render; {len(partial)} tokens measured against "
                    f"{len(full)} total"
                )
    return problems


def patch_chat_template(template: str) -> str:
    """Return `template` with `truncate_history_thinking` defaulting to False.

    One-line change, and the only one needed: it stops the template from rewriting
    historical assistant turns based on messages that come *after* them, which is what
    restores the prefix property for multi-turn conversations. It also preserves
    thinking -- reasoning in earlier turns stays in the training text instead of
    collapsing to `<think></think>`.
    """
    if TRUNCATE_HISTORY_ANCHOR not in template:
        raise ValueError(
            "chat template does not contain the expected truncate_history_thinking "
            "default. Granite 4.2's template has changed shape; re-derive the patch "
            "before trusting the loss mask on multi-turn data."
        )
    return template.replace(
        TRUNCATE_HISTORY_ANCHOR, TRUNCATE_HISTORY_ANCHOR.replace("else True", "else False")
    )


def patched_chat_template(tokenizer: Any) -> str:
    """`patch_chat_template` applied to a loaded tokenizer's own template."""
    template = tokenizer.chat_template
    if not template:
        raise ValueError("tokenizer has no chat_template")
    return patch_chat_template(template)
