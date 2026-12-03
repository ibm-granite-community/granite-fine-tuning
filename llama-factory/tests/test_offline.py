"""Offline tests: schema parsing, reasoning extraction, metrics, data engine, scoring.

No GPU, no network, no torch. These cover the parts of the pipeline where a bug is
silent -- a parser that counts a malformed payload as valid, or a reasoning regex that
scores 0% because the completion carries no opening tag, would quietly corrupt every
number in the report.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "template"))

from granite42 import THOUGHT_WORDS
from src.triage.data_engine import PATTERNS, generate_examples, to_sharegpt, weak_label_medqa
from src.triage.metrics import GenerationRecord, extract_reasoning, summarize
from src.triage.prompts import render_assistant_turn
from src.triage.schema import (
    ParseStatus,
    TriageAssessment,
    TriageLevel,
    parse_triage_payload,
)

GOOD = {
    "triage_level": "CRITICAL_EMERGENCY",
    "primary_system": "Cardiovascular",
    "recommended_action": "Call emergency services immediately.",
    "specialty": "Emergency Medicine",
}


def fenced(payload: dict | str, lang: str = "json", close: bool = True) -> str:
    body = payload if isinstance(payload, str) else json.dumps(payload)
    return f"```{lang}\n{body}\n" + ("```" if close else "")

# --------------------------------------------------------------------------- schema


def test_valid_payload_parses():
    res = parse_triage_payload(fenced(GOOD))
    assert res.status is ParseStatus.OK
    assert res.assessment is not None
    assert res.assessment.triage_level is TriageLevel.CRITICAL_EMERGENCY
    assert res.strategy == "fenced_json"


def test_prose_around_block_is_tolerated():
    text = "Here is my assessment.\n" + fenced(GOOD) + "\nHope that helps."
    assert parse_triage_payload(text).valid


def test_bad_enum_is_schema_violation():
    bad = {**GOOD, "triage_level": "SUPER_URGENT"}
    res = parse_triage_payload(fenced(bad))
    assert res.status is ParseStatus.SCHEMA_VIOLATION
    assert any("triage_level" in e for e in res.errors)


def test_extra_key_is_rejected():
    res = parse_triage_payload(fenced({**GOOD, "confidence": 0.91}))
    assert res.status is ParseStatus.SCHEMA_VIOLATION


def test_missing_key_is_rejected():
    partial = {k: v for k, v in GOOD.items() if k != "specialty"}
    res = parse_triage_payload(fenced(partial))
    assert res.status is ParseStatus.SCHEMA_VIOLATION


@pytest.mark.parametrize("placeholder", ["N/A", "  none  ", "string", "TODO", "..."])
def test_placeholder_values_are_rejected(placeholder):
    res = parse_triage_payload(fenced({**GOOD, "specialty": placeholder}))
    assert res.status is ParseStatus.SCHEMA_VIOLATION


def test_unterminated_fence_still_yields_payload():
    """A generation cut off by max_new_tokens after the object closed is recoverable."""
    res = parse_triage_payload(fenced(GOOD, close=False))
    assert res.valid


def test_truncated_object_captures_partial_string():
    text = '```json\n{"triage_level": "URGENT_CARE", "primary_system": "Resp'
    res = parse_triage_payload(text)
    assert res.status is ParseStatus.JSON_DECODE_ERROR
    assert res.candidate is not None and "URGENT_CARE" in res.candidate


def test_trailing_comma_strict_vs_repair():
    text = fenced(json.dumps(GOOD)[:-1] + ",}")
    assert parse_triage_payload(text, allow_repair=False).status is ParseStatus.JSON_DECODE_ERROR
    repaired = parse_triage_payload(text, allow_repair=True)
    assert repaired.valid and repaired.used_repair


def test_smart_quotes_need_repair():
    text = fenced(json.dumps(GOOD).replace('"', "“", 1))
    assert not parse_triage_payload(text).valid
    assert parse_triage_payload(text, allow_repair=True).valid


def test_no_json_object():
    res = parse_triage_payload("The patient should go to the emergency department.")
    assert res.status is ParseStatus.NO_JSON_OBJECT


@pytest.mark.parametrize("empty", [None, "", "   \n\t "])
def test_empty_output(empty):
    assert parse_triage_payload(empty).status is ParseStatus.EMPTY_OUTPUT


def test_brace_inside_string_does_not_break_scanner():
    payload = {**GOOD, "recommended_action": "Give aspirin {300 mg} now, then call 999."}
    res = parse_triage_payload(json.dumps(payload))  # unfenced -> brace_scan
    assert res.valid
    assert res.assessment is not None
    assert "{300 mg}" in res.assessment.recommended_action
    assert res.strategy == "brace_scan"


def test_last_fenced_block_wins():
    """Reasoning may contain an illustrative snippet; the real payload comes last."""
    decoy = {**GOOD, "triage_level": "ROUTINE_VISIT"}
    text = fenced(decoy) + "\n\nActually, on reflection:\n" + fenced(GOOD)
    res = parse_triage_payload(text)
    assert res.valid and res.assessment is not None
    assert res.assessment.triage_level is TriageLevel.CRITICAL_EMERGENCY


@pytest.mark.parametrize(
    "junk",
    ["```json\n```", "{", "}", "{{{{", '{"a":', "```json\nnull\n```", "```json\n[1,2]\n```", "\x00\x01"],
)
def test_parser_never_raises(junk):
    res = parse_triage_payload(junk)
    assert res.status in set(ParseStatus)
    assert not res.valid


def test_whitespace_is_stripped_by_model_config():
    res = parse_triage_payload(fenced({**GOOD, "primary_system": "  Cardiovascular  "}))
    assert res.valid and res.assessment is not None
    assert res.assessment.primary_system == "Cardiovascular"


# ------------------------------------------------------------------ reasoning tags


def test_prefilled_think_is_extracted():
    """The opening tag lives in the prompt, so the completion starts mid-thought."""
    completion = "1. Chest pain with radiation.\n2. Cardiovascular.\n</think>\n\n" + fenced(GOOD)
    span = extract_reasoning(completion, think_prefilled=True)
    assert span.present and not span.truncated
    assert span.text.startswith("1. Chest pain")
    assert "</think>" not in span.text


def test_naive_regex_would_have_scored_zero():
    """Guards the reason this module exists at all."""
    import re

    completion = "1. Reasoning here.\n</think>\n\n" + fenced(GOOD)
    assert re.search(r"<think>(.*?)</think>", completion, re.DOTALL) is None
    assert extract_reasoning(completion, think_prefilled=True).present


def test_unclosed_think_is_truncated_not_present():
    span = extract_reasoning("1. Still reasoning and then the budget ran", think_prefilled=True)
    assert span.truncated and not span.present


def test_redundant_open_tag_is_stripped():
    span = extract_reasoning("<think>1. Reasoning.\n</think>\n\nanswer", think_prefilled=True)
    assert span.present and span.text == "1. Reasoning."


def test_empty_reasoning_is_not_present():
    span = extract_reasoning("</think>\n\n" + fenced(GOOD), think_prefilled=True)
    assert not span.present and not span.truncated and span.n_chars == 0


def test_thinking_suppressed_arm_reports_no_reasoning():
    """With thinking off the prompt closes the block, so no tags in the completion."""
    span = extract_reasoning(fenced(GOOD), think_prefilled=False)
    assert not span.present and not span.truncated


def test_full_turn_extraction():
    turn = render_assistant_turn("1. A.\n2. B.", GOOD)
    span = extract_reasoning(turn, think_prefilled=False)
    assert span.present and span.text == "1. A.\n2. B."


# ---------------------------------------------------------------------- metrics


def _rec(idx, completion, *, tokens=100, latency=2.0, thinking=True, gold=None, prefilled=True):
    return GenerationRecord(
        index=idx,
        vignette="v",
        completion=completion,
        new_tokens=tokens,
        latency_s=latency,
        thinking=thinking,
        gold=gold,
        think_prefilled=prefilled,
    )


def test_summary_rates_and_throughput():
    good = "1. Reasoning.\n</think>\n\n" + fenced(GOOD)
    bad = "1. Reasoning.\n</think>\n\nno json here"
    records = [
        _rec(0, good, tokens=100, latency=2.0, gold={"triage_level": "CRITICAL_EMERGENCY"}),
        _rec(1, good, tokens=200, latency=2.0, gold={"triage_level": "ROUTINE_VISIT"}),
        _rec(2, bad, tokens=300, latency=6.0, gold={"triage_level": "URGENT_CARE"}),
    ]
    summary, per_sample = summarize("test", records)

    assert summary.n == 3
    assert summary.json_validity_rate == pytest.approx(2 / 3)
    assert summary.reasoning_presence_rate == 1.0
    assert summary.truncated_reasoning_rate == 0.0
    # Aggregate throughput: 600 tokens / 10.0 s, not the mean of per-sample rates.
    assert summary.tokens_per_second == pytest.approx(60.0)
    assert summary.mean_latency_s == pytest.approx(10.0 / 3)
    # Accuracy is over all gold rows; row 1 parses but predicts the wrong level.
    assert summary.triage_accuracy == pytest.approx(1 / 3)
    assert summary.status_breakdown == {"NO_JSON_OBJECT": 1, "OK": 2}
    assert len(per_sample) == 3


def test_summary_handles_empty_records():
    summary, per_sample = summarize("empty", [])
    assert summary.n == 0 and per_sample == []
    assert summary.triage_accuracy is None


def test_repair_rate_exceeds_strict_rate():
    sloppy = "1. R.\n</think>\n\n" + fenced(json.dumps(GOOD)[:-1] + ",}")
    summary, _ = summarize("sloppy", [_rec(0, sloppy)])
    assert summary.json_validity_rate == 0.0
    assert summary.json_validity_rate_after_repair == 1.0


def test_reasoning_token_count_uses_tokenizer():
    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    good = "one two three four\n</think>\n\n" + fenced(GOOD)
    summary, _ = summarize("tok", [_rec(0, good)], tokenizer=FakeTok())
    assert summary.mean_reasoning_tokens == pytest.approx(4.0)


# ------------------------------------------------------------------- data engine


def test_generation_is_deterministic():
    a = generate_examples(24, seed=3)
    b = generate_examples(24, seed=3)
    assert [x.vignette for x in a] == [x.vignette for x in b]
    assert [x.reasoning for x in a] == [x.reasoning for x in b]
    assert generate_examples(24, seed=4)[0].vignette != a[0].vignette


def test_every_target_round_trips_through_the_validator():
    """The supervised target must itself satisfy the schema we grade against."""
    for ex in generate_examples(len(PATTERNS) * 3, seed=11):
        res = parse_triage_payload(ex.assistant_turn())
        assert res.valid, res.errors
        assert res.assessment is not None
        assert res.assessment.model_dump(mode="json") == ex.payload

        span = extract_reasoning(ex.assistant_turn(), think_prefilled=False)
        assert span.present and span.n_chars > 80


def test_all_three_levels_are_represented():
    levels = {ex.payload["triage_level"] for ex in generate_examples(len(PATTERNS), seed=5)}
    assert levels == {level.value for level in TriageLevel}


def test_class_balance_is_reasonable():
    counts: dict[str, int] = {}
    for ex in generate_examples(len(PATTERNS) * 6, seed=5):
        counts[ex.payload["triage_level"]] = counts.get(ex.payload["triage_level"], 0) + 1
    assert min(counts.values()) / max(counts.values()) > 0.5


def test_reasoning_has_four_numbered_steps():
    for ex in generate_examples(9, seed=2):
        for marker in ("1.", "2.", "3.", "4."):
            assert marker in ex.reasoning


def test_target_delimiters_match_registered_thought_words():
    """If these drift, training and inference see different sequences.

    The target carries both tags itself, which is what stops LLaMA Factory injecting
    an empty block of its own -- so the tags in the data and the template's
    `thought_words` have to be the same strings.
    """
    turn = render_assistant_turn("1. R.", GOOD)
    open_tag, close_tag = THOUGHT_WORDS
    assert turn.startswith(open_tag)
    assert close_tag in turn
    assert turn.index(open_tag) < turn.index(close_tag)


def test_thought_words_are_unpadded():
    """Unpadded is what makes the suppressed-thinking prompt match Granite's own.

    LLaMA Factory joins the pair to build the empty block it injects when thinking is
    off: unpadded gives `<think></think>`, which is what the model sees in production.
    tests/test_template_parity.py checks that against the real tokenizer.
    """
    assert THOUGHT_WORDS == ("<think>", "</think>")
    assert "".join(THOUGHT_WORDS) == "<think></think>"


def test_sharegpt_shape():
    rows = to_sharegpt(generate_examples(2, seed=1))
    assert rows[0]["conversations"][0]["from"] == "human"
    assert rows[0]["conversations"][1]["from"] == "gpt"
    assert "system" in rows[0]
    assert "<think>" in rows[0]["conversations"][1]["value"]


def test_generate_examples_edge_counts():
    assert generate_examples(0) == []
    assert generate_examples(-5) == []
    assert len(generate_examples(1, seed=0)) == 1


def test_nothink_arm_is_not_counted_as_truncated():
    """The bug this guards: scoring a suppressed-thinking arm as 100% truncated."""
    nothink = [_rec(i, fenced(GOOD), thinking=False, prefilled=False) for i in range(3)]
    summary, _ = summarize("base/nothink", nothink)
    assert summary.reasoning_presence_rate == 0.0
    assert summary.truncated_reasoning_rate == 0.0
    assert summary.json_validity_rate == 1.0


def test_dataset_info_registers_all_three_splits():
    """The held-out split has to be registered too -- `do_predict` reads an eval_dataset."""
    from src.triage.build_dataset import DATASETS, build_dataset_info

    info = build_dataset_info(*DATASETS)
    assert set(info) == set(DATASETS)
    assert "med_triage_eval" in info

    for name, entry in info.items():
        assert entry["file_name"] == f"{name}.json"
        assert entry["formatting"] == "sharegpt"
        # The system prompt lives in its own column rather than in turn one.
        assert entry["columns"] == {"messages": "conversations", "system": "system"}
        assert entry["tags"]["role_tag"] == "from"
        assert entry["tags"]["assistant_tag"] == "gpt"


# ------------------------------------------------------------------------- scoring
#
# These cover the reading of LLaMA Factory's `generated_predictions.jsonl`: gold labels
# arrive in the `label` field rather than a separate answer key, and the completion
# carries its own opening think tag because LLaMA Factory's prompt stops at the
# assistant header.


def _predictions(tmp_path, arm, rows, runtime=40.0):
    directory = tmp_path / arm
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "generated_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (directory / "predict_results.json").write_text(
        json.dumps({"predict_runtime": runtime}), encoding="utf-8"
    )
    return directory


THINK_PROMPT = "<|im_start|>user\nv<|im_end|>\n<|im_start|>assistant\n"
NOTHINK_PROMPT = THINK_PROMPT + "<think></think>"
REFERENCE = render_assistant_turn("1. R.\n2. S.\n3. T.\n4. U.", GOOD)


def test_gold_comes_from_the_label_field(tmp_path):
    """No separate answer key: `label` is the reference response LLaMA Factory kept."""
    from tools.score import load_arm

    directory = _predictions(
        tmp_path, "arm", [{"prompt": THINK_PROMPT, "predict": REFERENCE, "label": REFERENCE}]
    )
    records, metrics = load_arm(directory)
    assert records[0].gold == {"triage_level": GOOD["triage_level"]}
    assert metrics["predict_runtime"] == 40.0

    summary, _ = summarize("arm", records)
    assert summary.triage_accuracy == 1.0
    assert summary.json_validity_rate == 1.0


def test_reasoning_is_found_in_a_self_opened_completion(tmp_path):
    """The completion opens its own `<think>`, so think_prefilled must be False.

    Reading it as prefilled would treat the leading tag as reasoning text and, on the
    suppressed arm, score correct output as truncated.
    """
    from tools.score import load_arm

    directory = _predictions(
        tmp_path,
        "arm",
        [
            {"prompt": THINK_PROMPT, "predict": REFERENCE, "label": REFERENCE},
            {"prompt": NOTHINK_PROMPT, "predict": fenced(GOOD), "label": fenced(GOOD)},
        ],
    )
    records, _ = load_arm(directory)

    assert all(r.think_prefilled is False for r in records)
    assert extract_reasoning(records[0].completion, think_prefilled=False).present
    assert records[0].thinking is True

    suppressed = extract_reasoning(records[1].completion, think_prefilled=False)
    assert not suppressed.present
    assert not suppressed.truncated
    assert records[1].thinking is False


def test_latency_is_derived_from_llamafactory_runtime(tmp_path):
    """LLaMA Factory records total runtime, not per-sample latency."""
    from tools.score import load_arm

    rows = [{"prompt": THINK_PROMPT, "predict": REFERENCE, "label": REFERENCE} for _ in range(4)]
    records, _ = load_arm(_predictions(tmp_path, "arm", rows, runtime=48.0))
    assert all(r.latency_s == 12.0 for r in records)

    summary, _ = summarize("arm", records)
    assert summary.mean_latency_s == 12.0


def test_report_pairs_think_and_nothink_arms(tmp_path):
    from tools.score import load_arm, render

    on = _predictions(
        tmp_path,
        "predict-tuned-think",
        [{"prompt": THINK_PROMPT, "predict": REFERENCE, "label": REFERENCE}],
        runtime=12.0,
    )
    off = _predictions(
        tmp_path,
        "predict-tuned-nothink",
        [{"prompt": NOTHINK_PROMPT, "predict": "no json at all", "label": fenced(GOOD)}],
        runtime=2.0,
    )
    summaries = [summarize(d.name, load_arm(d)[0])[0] for d in (on, off)]
    report = render(summaries)

    assert "predict-tuned-think" in report and "predict-tuned-nothink" in report
    assert "Cost of thinking" in report
    assert "6.0x latency" in report            # 12.0 / 2.0
    assert "NO_JSON_OBJECT" in report
    # The regression this arm exists to expose must be visible as a sign.
    assert "+100.0% JSON validity" in report


def test_accuracy_never_exceeds_validity_on_unparseable_output(tmp_path):
    """An unparseable generation is wrong, not excluded from the denominator."""
    from tools.score import load_arm

    rows = [
        {"prompt": THINK_PROMPT, "predict": REFERENCE, "label": REFERENCE},
        {"prompt": THINK_PROMPT, "predict": "1. R.\n</think>\n\nnothing parseable", "label": REFERENCE},
    ]
    records, _ = load_arm(_predictions(tmp_path, "arm", rows))
    summary, _ = summarize("arm", records)

    assert summary.json_validity_rate == 0.5
    assert summary.triage_accuracy == 0.5
    assert summary.triage_accuracy <= summary.json_validity_rate


