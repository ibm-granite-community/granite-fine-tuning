"""Offline tests: schema parsing, reasoning extraction, metrics, data engine.

No GPU, no network, no torch. These cover the parts of the pipeline where a bug is
silent -- a parser that counts a malformed payload as valid, or a reasoning regex
that scores 0% because of the prefilled `<think>` tag, would quietly corrupt every
number in the benchmark report.
"""

from __future__ import annotations

import json

import pytest

from src.triage.ax_template import THOUGHT_WORDS
from src.triage.data_engine import PATTERNS, generate_examples, to_messages, weak_label_medqa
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


def test_target_delimiters_match_the_thought_word_contract():
    """If these drift, training and inference see different sequences."""
    turn = render_assistant_turn("1. R.", GOOD)
    assert turn.startswith(THOUGHT_WORDS[0])
    assert THOUGHT_WORDS[1] in turn


def test_messages_shape():
    rows = to_messages(generate_examples(2, seed=1))
    roles = [m["role"] for m in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert "<think>" in rows[0]["messages"][2]["content"]
    # No `system` sibling column: the system prompt is a turn, exactly as at inference.
    assert set(rows[0]) == {"messages"}


def test_generate_examples_edge_counts():
    assert generate_examples(0) == []
    assert generate_examples(-5) == []
    assert len(generate_examples(1, seed=0)) == 1


# ------------------------------------------------------------- report / eval io


def test_report_renders_all_arms_and_thinking_cost():
    """`evaluate` imports no torch at module level, so this runs on CPU."""
    from src.triage.evaluate import render_report

    good = "1. Reasoning here.\n</think>\n\n" + fenced(GOOD)
    thinking = [_rec(i, good, tokens=380, latency=6.0) for i in range(4)]
    nothink = [_rec(i, fenced(GOOD), tokens=90, latency=1.6, thinking=False, prefilled=False) for i in range(4)]

    summaries = [
        summarize("base/thinking", thinking)[0],
        summarize("base/nothink", nothink)[0],
    ]
    report = render_report(summaries)

    assert "base/thinking" in report and "base/nothink" in report
    # 6.0 / 1.6 = 3.75x
    assert "3.75x" in report
    assert "Cost of thinking" in report
    assert "Failure modes" in report


def test_nothink_arm_is_not_counted_as_truncated():
    """The bug this guards: scoring a suppressed-thinking arm as 100% truncated."""
    nothink = [_rec(i, fenced(GOOD), thinking=False, prefilled=False) for i in range(3)]
    summary, _ = summarize("base/nothink", nothink)
    assert summary.reasoning_presence_rate == 0.0
    assert summary.truncated_reasoning_rate == 0.0
    assert summary.json_validity_rate == 1.0


def test_load_eval_set_respects_limit(tmp_path):
    from src.triage.evaluate import load_eval_set

    path = tmp_path / "eval.jsonl"
    path.write_text(
        "\n".join(json.dumps({"index": i, "vignette": f"v{i}", "gold": GOOD}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    assert len(load_eval_set(path)) == 10
    assert len(load_eval_set(path, limit=3)) == 3
    assert load_eval_set(path, limit=3)[0]["vignette"] == "v0"


def test_build_dataset_writes_jsonl(tmp_path):
    """Axolotl needs no registry file -- one JSONL per split is the whole contract."""
    from src.triage.build_dataset import EVAL_FILE, TRAIN_FILE, VAL_FILE, main as build_main

    assert build_main(["--out-dir", str(tmp_path), "--n-train", "6", "--n-val", "3", "--n-eval", "3"]) == 0
    for name in (TRAIN_FILE, VAL_FILE, EVAL_FILE):
        assert (tmp_path / name).is_file(), name
    rows = [json.loads(l) for l in (tmp_path / TRAIN_FILE).read_text().splitlines() if l.strip()]
    assert len(rows) == 6
    assert rows[0]["messages"][0]["role"] == "system"
    # The gold eval set is ours, not Axolotl's: it carries labels, not messages.
    gold = json.loads((tmp_path / EVAL_FILE).read_text().splitlines()[0])
    assert set(gold) >= {"index", "vignette", "gold"}


BASE_CONFIG = {
    "base_model": "ibm-granite/granite-4.2-3b",
    "chat_template": "tokenizer_default",
    "train_on_inputs": False,
    "load_in_4bit": True,
    "adapter": "qlora",
    "bf16": True,
    "datasets": [
        {
            "path": "data/med_triage_train.jsonl",
            "type": "chat_template",
            "roles_to_train": ["assistant"],
            "train_on_eos": "turn",
        }
    ],
}


def test_config_check_accepts_the_reference_shape():
    from src.triage.train import check_config

    assert check_config(BASE_CONFIG) == []


@pytest.mark.parametrize(
    "override",
    [
        {"chat_template": "chatml"},          # overwrites the saved template
        {"train_on_inputs": True},            # trains on the prompt
        {"adapter": "lora"},                  # load_in_4bit silently ignored
        {"load_in_4bit": False},              # qlora without 4-bit
        {"bf16": False},                      # fp32 compute under 4-bit weights
        {"val_set_size": 0.1, "test_datasets": [{"path": "x"}]},  # mutually exclusive
        {"datasets": []},                     # nothing to train on
    ],
)
def test_config_check_rejects_silent_failures(override):
    from src.triage.train import check_config

    assert check_config({**BASE_CONFIG, **override})


@pytest.mark.parametrize(
    "ds_override",
    [
        {"type": "sharegpt"},                 # wrong strategy for this data
        {"train_on_eos": "none"},             # model never learns to stop
        {"roles_to_train": ["user"]},         # assistant turn never trained
    ],
)
def test_config_check_rejects_bad_dataset_entries(ds_override):
    from src.triage.train import check_config

    entry = {**BASE_CONFIG["datasets"][0], **ds_override}
    assert check_config({**BASE_CONFIG, "datasets": [entry]})


def test_shipped_config_passes_its_own_checks():
    """The YAML in configs/ must satisfy the trainer's preconditions."""
    from pathlib import Path

    from src.triage.train import check_config, load_config

    repo_root = Path(__file__).resolve().parent.parent
    config = load_config(repo_root / "configs" / "granite42_3b_qlora_triage.yaml")
    assert check_config(config) == []
    assert config["lora_r"] == 32 and config["lora_alpha"] == 64
    assert config["lora_dropout"] == 0.05
    assert config["sequence_len"] == 4096
    assert config["chat_template"] == "tokenizer_default"
    assert config["adapter"] == "qlora" and config["load_in_4bit"] is True
    assert set(config["lora_target_modules"]) == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    }
    # Effective batch size 8, as the README claims.
    assert config["micro_batch_size"] * config["gradient_accumulation_steps"] == 8
    # The eval split must be a held-out file, not a slice of train.
    assert config["test_datasets"] and not config.get("val_set_size")


def test_weak_medqa_labels_satisfy_schema():
    stems = [
        "A 62-year-old man is brought in unresponsive after collapsing at home with chest pain.",
        "A 24-year-old woman presents with fever and dysuria for two days.",
        "A 40-year-old man asks about routine cholesterol screening at his annual visit.",
    ]
    levels = set()
    for stem in stems:
        payload = weak_label_medqa(stem)
        TriageAssessment.model_validate(payload)
        levels.add(payload["triage_level"])
    assert len(levels) == 3
