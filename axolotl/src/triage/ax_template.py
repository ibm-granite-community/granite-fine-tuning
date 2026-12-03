"""The chat-template contract for Granite 4.2 under Axolotl, and the loss mask it implies.

Axolotl does **not** need a custom template registered for Granite 4.2. Its default,
``chat_template: tokenizer_default``, hands the tokenizer's own Jinja template to the
prompt strategy -- so template parity with inference is free rather than something you
have to reconstruct. What replaces the registration problem is a *masking* problem, and
that is what this module exists to make visible.

Axolotl's ``ChatTemplateStrategy`` does not know where a message begins in the token
stream. It finds out by **rendering the conversation twice** -- once with the real
assistant content, once with that content replaced by the literal string
``[[dummy_message]]`` -- and diffing the two token sequences from both ends. The span
between the first and last difference is the trainable region.

Granite 4.2 interacts with that trick in a specific way. Its template prepends
``<think></think>`` to any assistant content that contains neither think tag, so the
dummy render is::

    <|im_start|>assistant\\n<think></think>[[dummy_message]]<|im_end|>\\n

while the real one is::

    <|im_start|>assistant\\n<think>\\n{reasoning}\\n</think>\\n\\n{answer}<|im_end|>\\n

The common prefix therefore ends immediately after ``<think>``, and the common suffix
begins at ``<|im_end|>``. Three consequences, all verified in
``tests/test_template_parity.py``:

1. The prefilled ``<think>`` token is **excluded** from the loss -- which is right,
   since at inference it comes from the prompt and the model never emits it.
2. The reasoning and its closing ``</think>`` **are** in the loss. That is the whole
   point of the fine-tune, and it happens without any configuration.
3. The span starts one token early, on the ``\\n`` that follows ``<think>``. Harmless
   (that newline is also prefilled, so the extra supervision is never exercised) but
   worth knowing before you go looking for an off-by-one somewhere else.

Choosing ``chat_template: chatml`` instead -- tempting, because Granite 4.2 *is*
ChatML -- silently loses (1) and (3): the bare ChatML template injects nothing, so
``<think>`` lands inside the trained span. Worse, Axolotl writes the selected template
into the saved ``tokenizer_config.json``, so an adapter trained that way ships a
tokenizer whose template no longer prefills anything and no longer honours
``enable_thinking``. See ``GRANITE-4.2-AXOLOTL-TIPS.md`` §3.

The functions below reimplement Axolotl's boundary search on top of plain
``transformers`` so ``train.py --preflight`` can show the mask on a CPU-only box with
Axolotl absent. When Axolotl *is* importable, ``labels_via_axolotl`` runs the real
strategy instead; ``preflight`` prefers it and says which path it took.
"""

from __future__ import annotations

from typing import Any, Sequence

__all__ = [
    "CHAT_TEMPLATE",
    "DUMMY_MESSAGE",
    "THOUGHT_WORDS",
    "IGNORE_INDEX",
    "ROLES_TO_TRAIN",
    "TRAIN_ON_EOS",
    "render",
    "encode",
    "find_turn",
    "compute_labels",
    "labels_via_axolotl",
    "axolotl_version",
]

# Axolotl's default and the only correct choice for this checkpoint. Passed through to
# `apply_chat_template(chat_template=...)`; `tokenizer_default` means "use the one
# shipped with the tokenizer", which for Granite 4.2 is the authoritative template.
CHAT_TEMPLATE = "tokenizer_default"

# The sentinel Axolotl substitutes for real content when locating turn boundaries.
# Hard-coded in axolotl.prompt_strategies.chat_template.ChatTemplateStrategy.find_turn;
# it must match, or the mask computed here would not be the mask Axolotl computes.
DUMMY_MESSAGE = "[[dummy_message]]"

# The delimiters that wrap reasoning inside the assistant turn. These are *ours* --
# Granite's template passes assistant content through verbatim (modulo `| trim`), so
# the target string in prompts.py is the only definition of them. The trailing "\n\n"
# is part of the contract: switching to Axolotl's `reasoning_content` field instead
# would make the template emit a single "\n" there. Pick one and stay with it.
THOUGHT_WORDS = ("<think>\n", "\n</think>\n\n")

# torch's cross-entropy ignore_index, and what Axolotl uses for masked positions.
IGNORE_INDEX = -100

ROLES_TO_TRAIN = ("assistant",)
TRAIN_ON_EOS = "turn"


def render(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    **kwargs: Any,
) -> str:
    """Render a conversation to text with the tokenizer's own chat template."""
    return tokenizer.apply_chat_template(
        list(messages),
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
        **kwargs,
    )


def encode(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    **kwargs: Any,
) -> list[int]:
    """Tokenize a conversation the way Axolotl's prompter does.

    Note this goes through ``apply_chat_template(tokenize=True)`` rather than
    tokenizing the rendered string: Granite 4.2 adds no BOS/EOS
    (``tokenizer.encode("") == []``), but relying on that is how off-by-one prefix
    bugs get in.
    """
    return tokenizer.apply_chat_template(
        list(messages),
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_dict=False,
        **kwargs,
    )


def find_turn(
    tokenizer: Any, turns: Sequence[dict[str, Any]], turn_idx: int
) -> tuple[int, int]:
    """Locate ``turns[turn_idx]``'s content span, the way Axolotl does.

    A port of ``ChatTemplateStrategy.find_turn`` (Axolotl 0.18.0) for the single-turn,
    no-tools, no-``training_detail`` case this project uses. Returns ``(-1, -1)`` when
    the boundary cannot be established, matching Axolotl's own failure signal.
    """
    if turn_idx >= len(turns):
        raise ValueError(f"turn index {turn_idx} out of range")

    empty_turn = {"role": turns[turn_idx].get("role"), "content": DUMMY_MESSAGE}
    dummy_ids = encode(tokenizer, list(turns[:turn_idx]) + [empty_turn])
    full_ids = encode(tokenizer, turns[: turn_idx + 1])
    if not dummy_ids or not full_ids:
        return -1, -1

    min_len = min(len(dummy_ids), len(full_ids))

    start_idx = None
    for i in range(min_len):
        if dummy_ids[i] != full_ids[i]:
            start_idx = i
            break
    if start_idx is None:
        return -1, -1

    end_idx = None
    for i in range(min_len):
        if dummy_ids[len(dummy_ids) - 1 - i] != full_ids[len(full_ids) - 1 - i]:
            # +1 so the index is an exclusive slice bound.
            end_idx = len(full_ids) - 1 - i + 1
            break
    if end_idx is None or end_idx <= start_idx:
        return -1, -1

    return start_idx, end_idx


def compute_labels(
    tokenizer: Any,
    turns: Sequence[dict[str, Any]],
    *,
    roles_to_train: Sequence[str] = ROLES_TO_TRAIN,
    train_on_eos: str = TRAIN_ON_EOS,
) -> tuple[list[int], list[int]]:
    """Reproduce Axolotl's ``(input_ids, labels)`` for one conversation.

    Covers the subset of ``ChatTemplateStrategy._tokenize_single_prompt`` this project
    exercises: ``train_on_inputs: false``, per-role selection, and ``train_on_eos``.
    Multi-turn ``mask_history``-style behaviour, ``training_detail`` and tool calls are
    deliberately not modelled -- if you add any of those, verify with real Axolotl via
    ``axolotl preprocess --debug`` rather than trusting this function.
    """
    input_ids = encode(tokenizer, turns)
    labels = [IGNORE_INDEX] * len(input_ids)
    eos_id = tokenizer.eos_token_id
    last_eos_idx = -1

    for index, turn in enumerate(turns):
        should_train = turn.get("role") in set(roles_to_train)
        if not should_train and train_on_eos != "all":
            continue

        start_idx, end_idx = find_turn(tokenizer, turns, index)
        if start_idx == -1 or end_idx == -1:
            continue

        if should_train:
            labels[start_idx:end_idx] = input_ids[start_idx:end_idx]

        # Axolotl looks for the turn terminator just past the content and accepts a
        # few tokens of slack for templates that pad the boundary.
        eos_idx = next(
            (i for i in range(end_idx, len(input_ids)) if input_ids[i] == eos_id), -1
        )
        if eos_idx != -1 and abs(eos_idx - end_idx) <= 3:
            last_eos_idx = eos_idx
            if train_on_eos == "all" or (train_on_eos == "turn" and should_train):
                labels[eos_idx] = input_ids[eos_idx]

    if train_on_eos == "last" and last_eos_idx != -1:
        labels[last_eos_idx] = input_ids[last_eos_idx]

    return input_ids, labels


def axolotl_version() -> str | None:
    """Return the installed Axolotl version, or ``None`` if it is not importable."""
    try:
        import axolotl  # noqa: PLC0415
    except Exception:  # pragma: no cover - depends on the environment
        return None
    return getattr(axolotl, "__version__", "unknown")


def labels_via_axolotl(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    sequence_len: int,
    chat_template: str = CHAT_TEMPLATE,
    roles_to_train: Sequence[str] = ROLES_TO_TRAIN,
    train_on_eos: str = TRAIN_ON_EOS,
) -> tuple[list[int], list[int]]:
    """Tokenize one record through the *real* Axolotl strategy.

    Raises ``ImportError`` when Axolotl is absent, so callers can fall back to
    ``compute_labels``. This is the authoritative path: it exercises the same code the
    trainer will, including any behaviour this module's port does not model.
    """
    from axolotl.prompt_strategies.chat_template import load as load_strategy
    from axolotl.utils.dict import DictDefault

    cfg = DictDefault(
        {
            "chat_template": chat_template,
            "sequence_len": sequence_len,
            "train_on_inputs": False,
        }
    )
    ds_cfg = {
        "type": "chat_template",
        "field_messages": "messages",
        "roles_to_train": list(roles_to_train),
        "train_on_eos": train_on_eos,
    }
    strategy = load_strategy(tokenizer, cfg, ds_cfg)
    result = strategy.tokenize_prompt({"messages": list(messages)})
    return list(result["input_ids"]), list(result["labels"])
