"""Pin the template contract against the real Granite 4.2 tokenizer.

Needs `transformers` and the tokenizer (a few MB, no model weights, no GPU). Skips
cleanly when either is unavailable.

These tests encode the single most load-bearing fact in the project: the text we train
on must be what Granite's own chat template produces, and the prompt we generate from
must be a prefix of it. If a future LLaMA Factory or Granite release breaks that, this
is where it surfaces -- long before anyone wonders why a fine-tuned adapter got
*worse*.

`tools/check_template.py` is the same contract as a command you can run by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "template"))

from granite42 import (  # noqa: E402
    ASSISTANT_SLOT,
    GRANITE42,
    SYSTEM_SLOT,
    THOUGHT_WORDS,
    USER_SLOT,
    register_granite42,
)
from src.triage.prompts import render_assistant_turn  # noqa: E402

MODEL = "ibm-granite/granite-4.2-3b"
REPO = Path(__file__).resolve().parent.parent

pytest.importorskip("transformers", reason="transformers not installed")
pytest.importorskip("llamafactory", reason="LLaMA Factory not installed")

PAYLOAD = {
    "triage_level": "CRITICAL_EMERGENCY",
    "primary_system": "Cardiovascular",
    "recommended_action": "Call emergency services immediately.",
    "specialty": "Emergency Medicine",
}
SYS = "You are a clinical triage assistant."
USR = "A 58-year-old man with crushing chest pain radiating to the left arm."
TARGET = render_assistant_turn("1. Salient findings.\n2. System.\n3. Red flags.\n4. Disposition.", PAYLOAD)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL)
    except Exception as exc:  # offline, rate-limited, gated
        pytest.skip(f"could not load {MODEL} tokenizer: {exc}")


@pytest.fixture(scope="module")
def template(tokenizer):
    from llamafactory.data.template import TEMPLATES

    register_granite42()
    tpl = TEMPLATES[GRANITE42]
    tpl.fix_special_tokens(tokenizer)
    return tpl


def _fill(slot: str, content: str) -> str:
    return slot.replace("{{content}}", content)


def _official(tokenizer, *, enable_thinking: bool, with_answer: bool) -> str:
    turns = [{"role": "system", "content": SYS}, {"role": "user", "content": USR}]
    if with_answer:
        turns.append({"role": "assistant", "content": TARGET})

    return tokenizer.apply_chat_template(
        turns, add_generation_prompt=not with_answer, tokenize=False, enable_thinking=enable_thinking
    )


def _encode(template, tokenizer, *, enable_thinking: bool) -> tuple[str, str]:
    template.enable_thinking = enable_thinking
    template.preserve_thinking = False
    prompt_ids, response_ids = template.encode_oneturn(
        tokenizer,
        [{"role": "user", "content": USR}, {"role": "assistant", "content": TARGET}],
        system=SYS,
    )
    return tokenizer.decode(prompt_ids), tokenizer.decode(response_ids)


# ------------------------------------------------------------------------ vocabulary


@pytest.mark.parametrize("token", ["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
def test_chatml_and_think_tags_are_single_tokens(tokenizer, token):
    assert len(tokenizer.encode(token, add_special_tokens=False)) == 1


@pytest.mark.parametrize("token", ["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"])
def test_granite3_markup_is_absent_from_this_vocab(tokenizer, token):
    """Why the stock granite3/granite4 templates train on BPE noise instead of tokens."""
    assert len(tokenizer.encode(token, add_special_tokens=False)) > 1


def test_eos_is_im_end_so_replace_eos_is_unnecessary(tokenizer):
    assert tokenizer.eos_token == "<|im_end|>"


def test_tokenizer_adds_no_bos(tokenizer):
    """Keep format_prefix empty and pass add_special_tokens=False when hand-tokenizing."""
    assert tokenizer.encode("") == []


# ----------------------------------------------------------------------- our slots


def test_slots_reproduce_the_official_render(tokenizer):
    ours = _fill(SYSTEM_SLOT, SYS) + _fill(USER_SLOT, USR) + _fill(ASSISTANT_SLOT, TARGET)
    assert ours == _official(tokenizer, enable_thinking=True, with_answer=True)


def test_training_text_equals_the_official_render(template, tokenizer):
    prompt, response = _encode(template, tokenizer, enable_thinking=True)
    assert prompt + response == _official(tokenizer, enable_thinking=True, with_answer=True)


def test_generation_prompt_is_a_prefix_of_the_training_text(template, tokenizer):
    prompt, response = _encode(template, tokenizer, enable_thinking=True)
    assert (prompt + response).startswith(_official(tokenizer, enable_thinking=True, with_answer=False))


def test_reasoning_falls_inside_the_loss_bearing_span(template, tokenizer):
    """The whole point of ReasoningTemplate: <think> in the response, not the prompt."""
    prompt, response = _encode(template, tokenizer, enable_thinking=True)
    assert THOUGHT_WORDS[0] not in prompt
    assert response.startswith(THOUGHT_WORDS[0])
    assert THOUGHT_WORDS[1] in response


# ------------------------------------------------------- the suppressed-thinking path


def test_suppressed_prompt_is_byte_exact_with_the_official_template(template, tokenizer):
    """What unpadded `thought_words` buys.

    LLaMA Factory joins the pair to build the empty block. Unpadded yields
    `<think></think>`, matching Granite's own suppressed prompt exactly; the
    conventional newline-padded pair yields `<think>\\n\\n</think>\\n\\n`, a marker no
    served model ever emits. Training a thinking-off variant against the padded form
    teaches a sequence that never occurs in production.
    """
    prompt, _ = _encode(template, tokenizer, enable_thinking=False)
    assert prompt == _official(tokenizer, enable_thinking=False, with_answer=False)
    assert prompt.endswith("<think></think>")


def test_suppressed_path_trains_no_reasoning(template, tokenizer):
    prompt, response = _encode(template, tokenizer, enable_thinking=False)
    assert THOUGHT_WORDS[1] not in response
    assert response.startswith("```json")


# --------------------------------------------------------------------- config wiring


@pytest.mark.parametrize(
    "config",
    ["granite42_qlora.yaml", "predict_think.yaml", "predict_nothink.yaml", "chat.yaml", "merge.yaml"],
)
def test_shipped_configs_name_the_registered_template(config):
    import yaml

    loaded = yaml.safe_load((REPO / "configs" / config).read_text(encoding="utf-8"))
    assert loaded["template"] == GRANITE42


@pytest.mark.parametrize("config", ["granite42_qlora.yaml", "predict_think.yaml", "predict_nothink.yaml"])
def test_shipped_configs_pass_llamafactory_arg_parser(config, template):
    """Catch what our own reading of the YAML cannot: LLaMA Factory's own validation.

    A key it rejects fails here in a second rather than after a queue wait.
    """
    import yaml
    from llamafactory.hparams import get_train_args

    loaded = yaml.safe_load((REPO / "configs" / config).read_text(encoding="utf-8"))
    loaded["output_dir"] = str(REPO / "outputs" / "_argparse_check")
    loaded["dataset_dir"] = str(REPO / "data")
    loaded["overwrite_output_dir"] = True
    # This box may have no accelerator; the dtype is not what we are checking.
    loaded["bf16"] = False

    get_train_args(loaded)


@pytest.mark.parametrize("config", ["chat.yaml", "merge.yaml"])
def test_inference_configs_pass_llamafactory_arg_parser(config, template):
    """`chat` and `export` go through a different parser than `train`, so check both."""
    import yaml
    from llamafactory.hparams import get_infer_args

    loaded = yaml.safe_load((REPO / "configs" / config).read_text(encoding="utf-8"))
    get_infer_args(loaded)


def test_merge_config_does_not_quantize():
    """Export cannot merge an adapter into a 4-bit base, so the merge config must not ask."""
    import yaml

    loaded = yaml.safe_load((REPO / "configs" / "merge.yaml").read_text(encoding="utf-8"))
    assert "quantization_bit" not in loaded
    assert loaded["export_dir"]


def test_arg_parser_rejects_the_yaml_bare_word_boolean(template):
    """`eval_strategy: no` parses as the boolean False, and LLaMA Factory refuses it.

    Worth pinning because the YAML looks like it says what you meant.
    """
    import yaml
    from llamafactory.hparams import get_train_args

    loaded = yaml.safe_load((REPO / "configs" / "granite42_qlora.yaml").read_text(encoding="utf-8"))
    loaded["output_dir"] = str(REPO / "outputs" / "_argparse_check")
    loaded["dataset_dir"] = str(REPO / "data")
    loaded["bf16"] = False
    loaded["eval_strategy"] = yaml.safe_load("no")
    assert loaded["eval_strategy"] is False

    with pytest.raises(Exception):
        get_train_args(loaded)


def test_shipped_train_config_pins_eager_attention():
    """SDPA's backward pass is non-finite on this checkpoint, and `auto` selects it."""
    import yaml

    loaded = yaml.safe_load((REPO / "configs" / "granite42_qlora.yaml").read_text(encoding="utf-8"))
    assert loaded["flash_attn"] == "disabled"


# ----------------------------------------------------------- why this template exists


def test_llamafactory_autoparse_is_still_broken_for_this_checkpoint(tokenizer):
    """If this ever fails, the custom template can be dropped -- check before deleting.

    The prefilled tag makes LLaMA Factory's slicing land mid-tag, so the derived
    assistant slot starts with `/think>` and, because `<think>` is no longer in it, the
    class falls back to plain Template with thinking control silently ignored.
    """
    from llamafactory.data.template import ReasoningTemplate, parse_template

    derived = parse_template(tokenizer)
    assert not isinstance(derived, ReasoningTemplate)
    assert derived.format_assistant.slots[0].startswith("/think>")


def test_no_stock_template_matches_this_checkpoint(tokenizer):
    """The Granite entries LLaMA Factory ships are Granite 3.x role markup."""
    from llamafactory.data.template import TEMPLATES

    for name in ("granite3", "granite4"):
        slot = TEMPLATES[name].format_user.slots[0]
        assert "<|start_of_role|>" in slot
        assert "<|im_start|>" not in slot


def test_eager_workaround_is_still_within_the_version_it_was_proven_on():
    """Bound the claim: re-test SDPA once LLaMA Factory lifts its transformers ceiling."""
    from transformers import __version__ as tf_version

    from packaging import version

    assert version.parse(tf_version) <= version.parse("5.6.0"), (
        f"transformers {tf_version} is past the version the eager workaround was "
        "verified on -- re-test flash_attn: auto before trusting the config."
    )


def test_shipped_config_pins_eager_and_refuses_sdpa():
    """`flash_attn` must be `disabled`, and must not be `sdpa` or `auto`.

    This replaces a check that used to live in `src.triage.train.check_config`, which refused
    the broken attention paths before a run could start. That module went when training moved
    to `llamafactory-cli`, so the guard moves to the artifact that survived: the shipped
    config.

    The rationale is unchanged and is the reason this is a hard assertion rather than a
    warning. On the transformers version LLaMA Factory 0.9.5 permits, SDPA's backward pass
    produces nan gradients for this checkpoint, and the run still trains its full step count,
    exits 0 and writes a normal-looking adapter that benchmarks at 0% validity. `auto` is not
    neutral either: it resolves to SDPA here, so omitting the key chooses the broken path
    without naming it.

    The companion tripwire above fires when transformers moves past the version eager was
    proven on, which is when this choice deserves re-testing rather than inheriting.
    """
    import yaml

    config = yaml.safe_load((REPO / "configs" / "granite42_qlora.yaml").read_text(encoding="utf-8"))
    value = config.get("flash_attn")
    assert value == "disabled", (
        f"flash_attn is {value!r}; this config must pin eager. `sdpa` is the path whose "
        "backward pass NaNs on this checkpoint, and `auto` resolves to it."
    )
