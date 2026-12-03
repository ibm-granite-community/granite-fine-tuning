"""The `granite42` chat template for LLaMA Factory.

Granite 4.2 speaks ChatML (`<|im_start|>` / `<|im_end|>`) and *prefills* the opening
think tag: its generation prompt ends `<|im_start|>assistant\\n<think>\\n`. The model
never emits `<think>` -- it emits reasoning, then `</think>`, then the answer.

No stock LLaMA Factory template matches. `granite3` and `granite4` both emit Granite
3.x role markup (`<|start_of_role|>`), which is not in this vocabulary, and omitting
`template` makes LLaMA Factory derive one by slicing rendered strings, which lands
mid-tag and silently downgrades to a non-reasoning template. See TRAPS.md.

This file is the whole fix. `tools/register_template.py` copies it into LLaMA
Factory's own package so that every `llamafactory-cli` subcommand can resolve
`template: granite42`; it is also importable directly for offline checks.
"""

from __future__ import annotations

__all__ = [
    "GRANITE42",
    "SYSTEM_SLOT",
    "USER_SLOT",
    "ASSISTANT_SLOT",
    "OBSERVATION_SLOT",
    "THOUGHT_WORDS",
    "register_granite42",
]

GRANITE42 = "granite42"

SYSTEM_SLOT = "<|im_start|>system\n{{content}}<|im_end|>\n"
USER_SLOT = "<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"
ASSISTANT_SLOT = "{{content}}<|im_end|>\n"
OBSERVATION_SLOT = "<|im_start|>tool\n{{content}}<|im_end|>\n<|im_start|>assistant\n"

# Unpadded, and that is deliberate. LLaMA Factory joins this pair to build the
# empty reasoning block it injects when thinking is suppressed. Unpadded gives
# `<think></think>`, which is byte-exact with Granite 4.2's own template; the
# conventional `("<think>\n", "\n</think>\n\n")` gives `<think>\n\n</think>\n\n`,
# a marker the served model never sees.
#
# The thinking-on path is unaffected: presence detection strips whitespace, so a
# target that already carries the tags is used verbatim either way.
THOUGHT_WORDS = ("<think>", "</think>")


def register_granite42(name: str = GRANITE42) -> str:
    """Register the template in LLaMA Factory's `TEMPLATES` registry.

    Idempotent. Must run before argument parsing, since LLaMA Factory validates
    `template` against the registry -- which is why `tools/register_template.py`
    installs this file into the package rather than importing it at call time.
    """
    from llamafactory.data.formatter import FunctionFormatter, StringFormatter, ToolFormatter
    from llamafactory.data.template import TEMPLATES, ReasoningTemplate, register_template

    if name in TEMPLATES:
        return name

    register_template(
        name=name,
        format_user=StringFormatter(slots=[USER_SLOT]),
        format_assistant=StringFormatter(slots=[ASSISTANT_SLOT]),
        format_system=StringFormatter(slots=[SYSTEM_SLOT]),
        format_observation=StringFormatter(slots=[OBSERVATION_SLOT]),
        format_function=FunctionFormatter(slots=[ASSISTANT_SLOT], tool_format="default"),
        format_tools=ToolFormatter(tool_format="default"),
        # eos_token is already <|im_end|>, so no replace_eos.
        stop_words=["<|im_end|>"],
        thought_words=THOUGHT_WORDS,
        default_system="",
        template_class=ReasoningTemplate,
    )
    return name
