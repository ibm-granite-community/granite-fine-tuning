"""Strict Pydantic V2 contract for the triage payload, plus a parser that never raises.

The model is asked to emit a fenced markdown JSON block after its reasoning.
Real generations are messy: truncated fences, prose after the block, trailing
commas, smart quotes, or a plain object with no fence at all. Every one of those
must be *recorded* as a failure mode rather than crashing the evaluation loop,
so `parse_triage_payload` is total: it always returns a `ParseResult`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

__all__ = [
    "TriageLevel",
    "TriageAssessment",
    "ParseStatus",
    "ParseResult",
    "parse_triage_payload",
    "TRIAGE_JSON_SCHEMA_HINT",
]


class TriageLevel(str, Enum):
    """The only three acceptable dispositions."""

    CRITICAL_EMERGENCY = "CRITICAL_EMERGENCY"
    URGENT_CARE = "URGENT_CARE"
    ROUTINE_VISIT = "ROUTINE_VISIT"


# Values that are syntactically strings but semantically non-answers. A model that
# emits `"specialty": "N/A"` has not done the task, and counting it as valid would
# inflate the JSON Validity Rate.
_PLACEHOLDERS = frozenset(
    {"", "n/a", "na", "none", "null", "nil", "string", "todo", "tbd", "...", "unknown", "?", "-"}
)


class TriageAssessment(BaseModel):
    """The strictly enforced output payload.

    `extra="forbid"` matters: a model that invents `"confidence": 0.9` is drifting
    from the contract and we want that surfaced, not silently accepted.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
        use_enum_values=False,
    )

    triage_level: TriageLevel
    primary_system: str = Field(min_length=3, max_length=64)
    recommended_action: str = Field(min_length=8, max_length=600)
    specialty: str = Field(min_length=3, max_length=64)

    @field_validator("primary_system", "recommended_action", "specialty")
    @classmethod
    def _reject_placeholder(cls, value: str) -> str:
        if value.strip().lower() in _PLACEHOLDERS:
            raise ValueError("placeholder text is not an acceptable answer")
        return value


TRIAGE_JSON_SCHEMA_HINT = """{
  "triage_level": "CRITICAL_EMERGENCY" | "URGENT_CARE" | "ROUTINE_VISIT",
  "primary_system": "<affected body system, e.g. Cardiovascular>",
  "recommended_action": "<single concrete next step for the patient>",
  "specialty": "<referral specialty, e.g. Emergency Medicine>"
}"""


class ParseStatus(str, Enum):
    """Why a generation did or did not yield a valid payload."""

    OK = "OK"
    EMPTY_OUTPUT = "EMPTY_OUTPUT"
    NO_JSON_OBJECT = "NO_JSON_OBJECT"
    JSON_DECODE_ERROR = "JSON_DECODE_ERROR"
    SCHEMA_VIOLATION = "SCHEMA_VIOLATION"


# Ranked worst -> best. When every candidate fails we report the *most advanced*
# failure, because "schema violation" is far more diagnostic than "no JSON found".
_STATUS_RANK = {
    ParseStatus.EMPTY_OUTPUT: 0,
    ParseStatus.NO_JSON_OBJECT: 1,
    ParseStatus.JSON_DECODE_ERROR: 2,
    ParseStatus.SCHEMA_VIOLATION: 3,
    ParseStatus.OK: 4,
}


@dataclass
class ParseResult:
    """Outcome of one parse attempt. Never carries an exception."""

    status: ParseStatus
    assessment: TriageAssessment | None = None
    candidate: str | None = None
    """The raw text we tried to parse -- kept even on failure so partial/truncated
    payloads can be inspected after the run."""
    errors: list[str] = field(default_factory=list)
    used_repair: bool = False
    strategy: str = ""
    """Which extraction strategy produced the winning candidate."""

    @property
    def valid(self) -> bool:
        return self.status is ParseStatus.OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "valid": self.valid,
            "strategy": self.strategy,
            "used_repair": self.used_repair,
            "errors": self.errors,
            "candidate": self.candidate,
            "assessment": (
                self.assessment.model_dump(mode="json") if self.assessment is not None else None
            ),
        }


# Tolerates an unterminated fence (`|\Z`) so a generation cut off by max_new_tokens
# still yields its partial body instead of nothing.
_FENCED = re.compile(
    r"```[ \t]*(?P<lang>[A-Za-z0-9_+.-]*)[ \t]*\r?\n(?P<body>.*?)(?:```|\Z)",
    re.DOTALL,
)


def _scan_json_objects(text: str) -> list[str]:
    """Return top-level `{...}` spans, string- and escape-aware.

    A brace inside a JSON string (`"action": "give {drug}"`) must not open a new
    span, so we track quoting rather than counting braces blindly. A span left
    open at end-of-text is returned truncated -- that is the partial capture.
    """
    spans: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(text[start : i + 1])
                    start = None

    if depth > 0 and start is not None:
        spans.append(text[start:])
    return spans


def _repair(raw: str) -> str:
    """Cosmetic fixes only -- never changes which keys or values are present."""
    fixed = (
        raw.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )
    fixed = re.sub(r"/\*.*?\*/", "", fixed, flags=re.DOTALL)
    fixed = re.sub(r"(?m)//[^\n]*$", "", fixed)
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)  # trailing commas
    return fixed.strip()


def _candidates(text: str) -> list[tuple[str, str]]:
    """Ordered `(strategy, candidate_text)` pairs, most trustworthy first.

    Later fences win over earlier ones: the payload follows the reasoning, and a
    model may well have shown an illustrative snippet mid-thought.
    """
    out: list[tuple[str, str]] = []
    fences = list(_FENCED.finditer(text))

    json_fences = [m for m in fences if m.group("lang").lower() == "json"]
    for m in reversed(json_fences):
        out.append(("fenced_json", m.group("body").strip()))

    for m in reversed([m for m in fences if m.group("lang").lower() != "json"]):
        body = m.group("body").strip()
        if body.lstrip().startswith("{"):
            out.append(("fenced_other", body))

    for span in reversed(_scan_json_objects(text)):
        out.append(("brace_scan", span.strip()))

    seen: set[tuple[str, str]] = set()
    deduped = []
    for item in out:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _format_validation_errors(exc: ValidationError) -> list[str]:
    messages = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        messages.append(f"{loc}: {err.get('msg', 'invalid')}")
    return messages


def parse_triage_payload(text: str | None, *, allow_repair: bool = False) -> ParseResult:
    """Extract and validate the triage payload from a raw generation.

    Total function: any input, including `None` or a truncated fence, produces a
    `ParseResult`. `allow_repair` is off by default so the headline JSON Validity
    Rate measures the model, not our repair heuristics; the evaluator reports the
    repaired rate separately.
    """
    if text is None or not text.strip():
        return ParseResult(status=ParseStatus.EMPTY_OUTPUT, errors=["empty generation"])

    candidates = _candidates(text)
    if not candidates:
        return ParseResult(
            status=ParseStatus.NO_JSON_OBJECT,
            candidate=text[-400:],
            errors=["no fenced block or brace-delimited object found"],
        )

    best = ParseResult(status=ParseStatus.NO_JSON_OBJECT, candidate=candidates[0][1])

    for strategy, raw in candidates:
        attempts: list[tuple[str, bool]] = [(raw, False)]
        if allow_repair:
            repaired = _repair(raw)
            if repaired != raw:
                attempts.append((repaired, True))

        for payload_text, used_repair in attempts:
            try:
                decoded = json.loads(payload_text)
            except (json.JSONDecodeError, ValueError) as exc:
                cand = ParseResult(
                    status=ParseStatus.JSON_DECODE_ERROR,
                    candidate=payload_text,
                    errors=[f"json decode: {exc}"],
                    used_repair=used_repair,
                    strategy=strategy,
                )
                if _STATUS_RANK[cand.status] > _STATUS_RANK[best.status]:
                    best = cand
                continue

            if not isinstance(decoded, dict):
                cand = ParseResult(
                    status=ParseStatus.JSON_DECODE_ERROR,
                    candidate=payload_text,
                    errors=[f"expected a JSON object, got {type(decoded).__name__}"],
                    used_repair=used_repair,
                    strategy=strategy,
                )
                if _STATUS_RANK[cand.status] > _STATUS_RANK[best.status]:
                    best = cand
                continue

            try:
                assessment = TriageAssessment.model_validate(decoded)
            except ValidationError as exc:
                cand = ParseResult(
                    status=ParseStatus.SCHEMA_VIOLATION,
                    candidate=payload_text,
                    errors=_format_validation_errors(exc),
                    used_repair=used_repair,
                    strategy=strategy,
                )
                if _STATUS_RANK[cand.status] > _STATUS_RANK[best.status]:
                    best = cand
                continue

            return ParseResult(
                status=ParseStatus.OK,
                assessment=assessment,
                candidate=payload_text,
                used_repair=used_repair,
                strategy=strategy,
            )

    return best
