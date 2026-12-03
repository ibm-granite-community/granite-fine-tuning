r"""`triage_accuracy`'s denominator is every gold-labelled sample, not every parseable one.

This file exists because the documentation said the opposite, in **14 occurrences across 12
files** in all three framework directories -- including three copies of `evaluate.py` that wrote
the wrong sentence into every generated `report.md`. That count is from `git grep` over the tree
before any correction landed, not from memory: an earlier revision of this docstring said "13
places", which was an unchecked numeric claim in documentation, which is the exact failure this
file exists to guard against. The claim was:

    `triage acc` is scored only over parseable outputs

The implementation says otherwise, and has from the start (`src/triage/metrics.py`):

    if rec.gold is not None and "triage_level" in rec.gold:
        n_gold += 1                                   # every gold-labelled sample
        if strict.valid and strict.assessment is not None:
            n_correct += int(... == rec.gold["triage_level"])
    ...
    triage_accuracy=(n_correct / n_gold) if n_gold else None

So an unparseable output counts as **wrong**, not as excluded. Two consequences the wrong
wording inverted:

  * `triage_accuracy` can never exceed the strict JSON validity rate.
  * The two being *equal* means every payload the model did emit was correct.

## Why a test and not a careful proofreader

This repo has now had four facts be wrong or missing in parallel copies across the three
framework directories. Two were propagation failures -- a config key dropped by a merge
(ten days of debugging), and a stdout-buffering fix that never reached two siblings. Two were
*verification* failures -- a `rope_theta` value listed as shared across model sizes when 30b
differs, and this one. The verification failures are the more instructive pair, because
nothing was lost: the claims were simply written and never checked against the code they
described, and in one case sat under a heading reading *(verified)*.

Three directories agreeing is not corroboration when none of them read the implementation.
Redundancy catches a propagation failure and is worthless against a verification failure --
which is why this is a behavioural test against `summarize()` rather than a grep for the
offending phrase. A phrase test pins the wording; this pins the *claim*. If someone changes
the denominator in `metrics.py`, this fails and the documentation gets revisited, which is
the only ordering that keeps the two in agreement.

The wrong reading also concealed a real result. One measured arm reported 43.3% JSON validity
and 43.3% triage accuracy -- 26 of 60 on both. Under "parseable outputs only" a reader
computes 26/26 = 100% and cannot reconcile it with the printed number. Under the real metric
the equality is the finding: everything that arm managed to emit was correct, so its
regression is a failure to emit a well-formed object, not a failure of judgement.

## If you are re-running the phrase sweep, scope it past the tests

This file quotes the refuted wording three times on purpose -- once to state it, once to
explain what it concealed, once in an assertion message. So the obvious sweep for regressions,
`grep -rniE "parseable outputs only|over parseable|scored over parse"` across the repo, is
permanently non-zero and reads like the fix came undone. Exclude the test directories:

    ... --include=*.md --include=*.py . | grep -v '\.venv' | grep -v '/tests/'

That returns nothing. **The gate has to yield here, not the test.** The tempting repair --
laundering the phrase out of the file that pins the claim -- would leave the claim unpinned
while making the sweep look clean, which is strictly worse than the bug it replaced.
"""

from __future__ import annotations

import json

import pytest

from src.triage.metrics import GenerationRecord, summarize

#: A payload that passes strict validation.
VALID_PAYLOAD = {
    "triage_level": "CRITICAL_EMERGENCY",
    "primary_system": "Cardiovascular",
    "recommended_action": "Call emergency services immediately.",
    "specialty": "Emergency Medicine",
}

#: Same shape, a different disposition -- parses strictly but disagrees with the gold label.
WRONG_PAYLOAD = dict(VALID_PAYLOAD, triage_level="ROUTINE_VISIT")

_PREFIX = "1. Reasoning.\n</think>\n\n"


def _completion(payload: dict | None) -> str:
    """A completion carrying a fenced payload, or none at all when `payload` is None."""
    if payload is None:
        return _PREFIX + "sorry, I cannot produce that."
    return _PREFIX + "```json\n" + json.dumps(payload) + "\n```"


def _rec(idx: int, payload: dict | None, gold: str | None = "CRITICAL_EMERGENCY"):
    return GenerationRecord(
        index=idx,
        vignette="v",
        completion=_completion(payload),
        new_tokens=100,
        latency_s=1.0,
        thinking=True,
        gold={"triage_level": gold} if gold else None,
        think_prefilled=True,
    )


def test_unparseable_output_counts_as_wrong_not_excluded():
    """The single assertion that discriminates the two readings.

    Four gold-labelled samples: one correct, one parseable-but-wrong, two unparseable.

      * denominator = all gold-labelled  -> 1/4 = 0.25   (what the code does)
      * denominator = parseable only     -> 1/2 = 0.50   (what the docs used to claim)

    If this ever reads 0.5, the metric changed and every "can never exceed validity"
    sentence in the documentation is now false. Fix the docs in the same commit.
    """
    records = [
        _rec(0, VALID_PAYLOAD),
        _rec(1, WRONG_PAYLOAD),
        _rec(2, None),
        _rec(3, None),
    ]
    summary, _ = summarize("test", records)

    assert summary.json_validity_rate == pytest.approx(2 / 4), (
        "two of four payloads parse strictly"
    )
    assert summary.triage_accuracy == pytest.approx(1 / 4), (
        "accuracy must be 1/4: the two unparseable samples count as WRONG, not as "
        "excluded from the denominator. 1/2 = 0.5 would mean the denominator became "
        "'parseable outputs only', which is what the documentation wrongly claimed."
    )


def test_accuracy_never_exceeds_validity():
    """The invariant the corrected documentation now states.

    Swept across every mix of correct / wrong / unparseable, because the property is what
    readers are told to rely on when interpreting a report -- not just true for one case.
    """
    for n_correct in range(4):
        for n_wrong in range(4 - n_correct):
            n_bad = 3 - n_correct - n_wrong
            records = (
                [_rec(i, VALID_PAYLOAD) for i in range(n_correct)]
                + [_rec(100 + i, WRONG_PAYLOAD) for i in range(n_wrong)]
                + [_rec(200 + i, None) for i in range(n_bad)]
            )
            if not records:
                continue
            summary, _ = summarize("test", records)
            assert summary.triage_accuracy <= summary.json_validity_rate + 1e-9, (
                f"accuracy {summary.triage_accuracy} exceeded validity "
                f"{summary.json_validity_rate} for "
                f"{n_correct} correct / {n_wrong} wrong / {n_bad} unparseable -- the "
                "documented upper bound is violated"
            )


def test_equality_means_every_emitted_payload_was_correct():
    """Accuracy == validity is the case the docs now single out, so pin its meaning.

    This is the shape three measured arms actually produced (70.0/70.0, 43.3/43.3,
    3.3/3.3), and reading it correctly is what turns a confusing report into a finding:
    the model's judgement was fine, its ability to emit a well-formed object was not.
    """
    records = [_rec(0, VALID_PAYLOAD), _rec(1, VALID_PAYLOAD), _rec(2, None)]
    summary, _ = summarize("test", records)

    assert summary.json_validity_rate == pytest.approx(2 / 3)
    assert summary.triage_accuracy == pytest.approx(2 / 3)
    assert summary.triage_accuracy == pytest.approx(summary.json_validity_rate), (
        "when every parseable payload is also correct, the two rates coincide"
    )


def test_accuracy_is_none_without_gold_labels():
    """No gold labels means no denominator, and `None` rather than a misleading 0.0."""
    records = [_rec(0, VALID_PAYLOAD, gold=None), _rec(1, None, gold=None)]
    summary, _ = summarize("test", records)

    assert summary.triage_accuracy is None
    assert summary.json_validity_rate == pytest.approx(1 / 2), (
        "validity is still measurable without gold labels"
    )
