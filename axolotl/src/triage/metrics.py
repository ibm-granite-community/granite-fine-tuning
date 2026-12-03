"""Reasoning extraction and the four benchmark metrics.

The subtle part is reasoning extraction. Granite 4.2's chat template *prefills* the
opening tag: with thinking enabled the prompt ends with `<|im_start|>assistant\\n<think>\\n`,
and with thinking disabled it ends with `<think></think>`. So the model never emits
`<think>` itself -- it emits reasoning, then `</think>`, then the answer.

A naive `re.search(r"<think>(.*?)</think>", completion)` therefore scores **0%**
reasoning presence even for flawless outputs. `extract_reasoning` handles the
prefilled case explicitly; `think_prefilled=False` is for callers that already
reassembled the full assistant turn.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence

from .prompts import THINK_CLOSE, THINK_OPEN
from .schema import ParseStatus, parse_triage_payload

__all__ = [
    "ReasoningSpan",
    "extract_reasoning",
    "GenerationRecord",
    "MetricSummary",
    "summarize",
]


@dataclass
class ReasoningSpan:
    """Result of locating the thinking block in one completion."""

    present: bool
    """True only for a properly closed, non-empty reasoning block."""
    text: str
    truncated: bool
    """Reasoning began but `</think>` never arrived (usually a token-budget cut)."""

    @property
    def n_chars(self) -> int:
        return len(self.text)


def extract_reasoning(completion: str | None, *, think_prefilled: bool = True) -> ReasoningSpan:
    """Locate the thinking block in a completion.

    `think_prefilled=True` (default) means `completion` holds only the *new* tokens
    and the opening tag came from the prompt.
    """
    if not completion:
        return ReasoningSpan(present=False, text="", truncated=False)

    if think_prefilled:
        body = completion
        # Some checkpoints redundantly re-emit the opening tag; drop one if present.
        stripped = body.lstrip()
        if stripped.startswith(THINK_OPEN):
            body = stripped[len(THINK_OPEN) :]

        if THINK_CLOSE not in body:
            # Opened (by the prompt) but never closed.
            return ReasoningSpan(present=False, text=body.strip(), truncated=True)

        reasoning = body.split(THINK_CLOSE, 1)[0].strip()
        return ReasoningSpan(present=bool(reasoning), text=reasoning, truncated=False)

    # Full assistant turn: both tags must be present, in order.
    if THINK_OPEN not in completion:
        return ReasoningSpan(present=False, text="", truncated=False)

    after_open = completion.split(THINK_OPEN, 1)[1]
    if THINK_CLOSE not in after_open:
        return ReasoningSpan(present=False, text=after_open.strip(), truncated=True)

    reasoning = after_open.split(THINK_CLOSE, 1)[0].strip()
    return ReasoningSpan(present=bool(reasoning), text=reasoning, truncated=False)


@dataclass
class GenerationRecord:
    """One generation plus the wall-clock facts needed for the latency metric."""

    index: int
    vignette: str
    completion: str
    new_tokens: int
    latency_s: float
    thinking: bool
    gold: dict[str, Any] | None = None
    think_prefilled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "vignette": self.vignette,
            "completion": self.completion,
            "new_tokens": self.new_tokens,
            "latency_s": round(self.latency_s, 4),
            "thinking": self.thinking,
            "gold": self.gold,
        }


@dataclass
class MetricSummary:
    """Aggregate metrics for one arm (a model variant at one thinking setting)."""

    arm: str
    n: int
    json_validity_rate: float
    json_validity_rate_after_repair: float
    reasoning_presence_rate: float
    truncated_reasoning_rate: float
    mean_reasoning_chars: float
    median_reasoning_chars: float
    mean_reasoning_tokens: float | None
    tokens_per_second: float
    mean_latency_s: float
    mean_new_tokens: float
    triage_accuracy: float | None
    status_breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "n": self.n,
            "json_validity_rate": round(self.json_validity_rate, 4),
            "json_validity_rate_after_repair": round(self.json_validity_rate_after_repair, 4),
            "reasoning_presence_rate": round(self.reasoning_presence_rate, 4),
            "truncated_reasoning_rate": round(self.truncated_reasoning_rate, 4),
            "mean_reasoning_chars": round(self.mean_reasoning_chars, 1),
            "median_reasoning_chars": round(self.median_reasoning_chars, 1),
            "mean_reasoning_tokens": (
                round(self.mean_reasoning_tokens, 1) if self.mean_reasoning_tokens is not None else None
            ),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "mean_latency_s": round(self.mean_latency_s, 3),
            "mean_new_tokens": round(self.mean_new_tokens, 1),
            "triage_accuracy": (
                round(self.triage_accuracy, 4) if self.triage_accuracy is not None else None
            ),
            "status_breakdown": self.status_breakdown,
        }


def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def summarize(
    arm: str,
    records: Sequence[GenerationRecord],
    *,
    tokenizer: Any | None = None,
) -> tuple[MetricSummary, list[dict[str, Any]]]:
    """Compute the metric summary for one arm and per-sample diagnostics.

    The spec's "Reasoning Character Count" is reported as both characters and, when
    a tokenizer is supplied, tokens -- the two are not interchangeable and the
    token figure is the one that maps to compute cost.
    """
    if not records:
        empty = MetricSummary(
            arm=arm,
            n=0,
            json_validity_rate=0.0,
            json_validity_rate_after_repair=0.0,
            reasoning_presence_rate=0.0,
            truncated_reasoning_rate=0.0,
            mean_reasoning_chars=0.0,
            median_reasoning_chars=0.0,
            mean_reasoning_tokens=None,
            tokens_per_second=0.0,
            mean_latency_s=0.0,
            mean_new_tokens=0.0,
            triage_accuracy=None,
        )
        return empty, []

    per_sample: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    n_valid = n_valid_repaired = 0
    n_present = n_truncated = 0
    reasoning_chars: list[int] = []
    reasoning_tokens: list[int] = []
    n_gold = n_correct = 0

    total_tokens = 0
    total_time = 0.0

    for rec in records:
        strict = parse_triage_payload(rec.completion, allow_repair=False)
        lenient = strict if strict.valid else parse_triage_payload(rec.completion, allow_repair=True)
        span = extract_reasoning(rec.completion, think_prefilled=rec.think_prefilled)

        status_counts[strict.status.value] = status_counts.get(strict.status.value, 0) + 1
        n_valid += int(strict.valid)
        n_valid_repaired += int(lenient.valid)
        n_present += int(span.present)
        n_truncated += int(span.truncated)

        if span.present:
            reasoning_chars.append(span.n_chars)
            if tokenizer is not None:
                reasoning_tokens.append(len(tokenizer.encode(span.text, add_special_tokens=False)))

        if rec.gold is not None and "triage_level" in rec.gold:
            n_gold += 1
            if strict.valid and strict.assessment is not None:
                n_correct += int(strict.assessment.triage_level.value == rec.gold["triage_level"])

        total_tokens += rec.new_tokens
        total_time += rec.latency_s

        per_sample.append(
            {
                **rec.to_dict(),
                "parse": strict.to_dict(),
                "valid_after_repair": lenient.valid,
                "reasoning_present": span.present,
                "reasoning_truncated": span.truncated,
                "reasoning_chars": span.n_chars,
            }
        )

    n = len(records)
    summary = MetricSummary(
        arm=arm,
        n=n,
        json_validity_rate=n_valid / n,
        json_validity_rate_after_repair=n_valid_repaired / n,
        reasoning_presence_rate=n_present / n,
        truncated_reasoning_rate=n_truncated / n,
        mean_reasoning_chars=_mean(reasoning_chars),
        median_reasoning_chars=float(statistics.median(reasoning_chars)) if reasoning_chars else 0.0,
        mean_reasoning_tokens=_mean(reasoning_tokens) if reasoning_tokens else None,
        # Throughput is aggregate (total tokens / total time), not a mean of
        # per-sample rates, which would over-weight very short generations.
        tokens_per_second=(total_tokens / total_time) if total_time > 0 else 0.0,
        mean_latency_s=total_time / n,
        mean_new_tokens=total_tokens / n,
        triage_accuracy=(n_correct / n_gold) if n_gold else None,
        status_breakdown=dict(sorted(status_counts.items())),
    )
    return summary, per_sample
