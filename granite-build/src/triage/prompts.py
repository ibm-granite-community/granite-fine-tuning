"""System/user prompts and the exact assistant-turn shape used for training.

`render_assistant_turn` is the single source of truth for the target string. Its
delimiters must match Granite 4.2's own chat template, because that template is what
the granite.build tuning step renders the data through: the generation prompt it
emits ends with `<think>\\n`, and the masking handler uses the *length* of that render
as the loss boundary. If our target opened the block differently, the boundary would
land in the wrong place and the labels would be silently misaligned.

`tests/test_template_parity.py` pins that down against the real tokenizer.
"""

from __future__ import annotations

import json
from typing import Any

from .schema import TRIAGE_JSON_SCHEMA_HINT

__all__ = [
    "TRIAGE_SYSTEM_PROMPT",
    "build_user_prompt",
    "render_assistant_turn",
    "THINK_OPEN",
    "THINK_CLOSE",
]

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

TRIAGE_SYSTEM_PROMPT = f"""You are a clinical triage assistant. You read a patient presentation and assign a triage disposition.

Work in two stages, in this order:

1. Inside your thinking block, reason step by step. Number the steps. Cover, in order:
   (1) the salient findings in the presentation, including vitals;
   (2) which body system is primarily involved;
   (3) which red-flag features are present or explicitly absent;
   (4) the disposition those features imply, and why the adjacent disposition is wrong.

2. After the thinking block, output nothing except one fenced markdown JSON block
   matching this schema exactly:

```json
{TRIAGE_JSON_SCHEMA_HINT}
```

Rules for the JSON block:
- `triage_level` must be exactly one of CRITICAL_EMERGENCY, URGENT_CARE, ROUTINE_VISIT.
- Emit exactly these four keys. Do not add keys such as confidence or rationale.
- `recommended_action` is one concrete next step, phrased for the patient.
- No prose before or after the fenced block.

This is a decision-support aid, not a diagnosis."""


def build_user_prompt(vignette: str) -> str:
    """Wrap a presentation in the fixed instruction used at train and eval time.

    Kept deliberately thin: drift between the training and evaluation user turn is
    a common cause of an adapter that looks worse than it is.
    """
    return f"Patient presentation:\n{vignette.strip()}\n\nAssign the triage disposition."


def render_assistant_turn(reasoning: str, payload: dict[str, Any]) -> str:
    """Build the supervised target: closed think block, then the fenced payload.

    The `\\n\\n` after `</think>` is not cosmetic -- it is the second half of the
    template's `thought_words` pair.
    """
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return f"{THINK_OPEN}\n{reasoning.strip()}\n{THINK_CLOSE}\n\n```json\n{body}\n```"
