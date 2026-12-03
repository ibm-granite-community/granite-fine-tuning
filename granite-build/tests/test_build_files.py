"""Assertions on the checked-in build YAMLs.

These replace the unit tests that used to cover a build-YAML *renderer*. The YAMLs are now
the artifact the reader copies, so what needs pinning is the files themselves.

Every rule here corresponds to a failure that is expensive or silent:

- a rejected submit (save_strategy, the pretokenized-data flags),
- a wrong-by-default config (`odm` dataprocessor, uninherited max_seq_length),
- a config that parses but trains nothing useful (`bnb_qlora` as a map),
- a broken DAG (`uri:` instead of `binding:`, a custom_code output named off-target).

`gb build validate` catches some of these server-side, but it costs a round trip and it does
not know which of several legal shapes this example needs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

BUILD_DIR = Path(__file__).resolve().parent.parent / "builds"
TUNE_EVAL = BUILD_DIR / "triage-tune-eval.yaml"
EVAL_ONLY = BUILD_DIR / "triage-eval-only.yaml"

TUNING_STEP = "space://steps/tuning"
CUSTOM_CODE_STEP = "space://steps/custom_code"
FM_EVAL_STEP = "space://steps/fm-eval"
MASKING_HANDLER = "tokenize_and_apply_chat_template_with_masking"

#: Flags that belong to the untokenized-text path. Setting any of them alongside a handler
#: that emits input_ids/labels is a hard error inside fms-hf-tuning, and the stock
#: SFTLoRA_FMEval template ships the first two -- so this is a live trap, not a theoretical
#: one.
PRETOKENIZED_CONFLICTS = ("response_template", "dataset_text_field", "data_formatter_template")


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["granite.build"]


@pytest.fixture(scope="module")
def tune_eval() -> dict:
    return load(TUNE_EVAL)


@pytest.fixture(scope="module")
def eval_only() -> dict:
    return load(EVAL_ONLY)


def steps_of(target: dict, step_uri: str) -> list[dict]:
    return [s for s in target.get("steps", []) if s.get("step_uri") == step_uri]


def tuning_step(build: dict) -> dict:
    for target in build["targets"].values():
        found = steps_of(target, TUNING_STEP)
        if found:
            return found[0]
    raise AssertionError(f"no target uses {TUNING_STEP}")


# --- both files parse and are addressable ------------------------------------------------


@pytest.mark.parametrize("path", [TUNE_EVAL, EVAL_ONLY])
def test_build_file_parses_as_plain_yaml(path):
    """Must survive safe_load despite the server-side Jinja in output URIs.

    The Jinja is only safe unquoted because `{` never starts a scalar here. If someone adds
    `uri: {{ ... }}`, this fails -- and so does preflight.py, which reads its settings out of
    this file.
    """
    build = load(path)
    assert build["name"]
    assert build["targets"]


def test_the_chain_has_the_four_expected_targets(tune_eval):
    assert set(tune_eval["targets"]) == {"tune", "merge", "fmeval", "benchmark"}


# --- the DAG ------------------------------------------------------------------------------


def test_cross_target_references_use_binding_not_uri(tune_eval):
    """`uri: tune.final_checkpoint` is rejected at validate time as an unknown URI scheme."""
    expected = {
        ("merge", "tuned_model"): "tune.final_checkpoint",
        ("fmeval", "merged_model"): "merge.merge",
        ("benchmark", "triage_adapter"): "tune.final_checkpoint",
    }
    for (target_name, input_name), reference in expected.items():
        spec = tune_eval["targets"][target_name]["inputs"][input_name]
        assert spec.get("binding") == reference, f"{target_name}.{input_name}"
        assert "uri" not in spec, f"{target_name}.{input_name} must use binding:, not uri:"


def test_benchmark_binds_the_adapter_so_it_does_not_wait_on_the_merge(tune_eval):
    """The parallelism the tutorial claims. If this target ever binds the merged model
    instead, the 4-arm result serialises behind a merge it does not need."""
    benchmark = tune_eval["targets"]["benchmark"]["inputs"]
    assert benchmark["triage_adapter"]["binding"] == "tune.final_checkpoint"
    assert "merge" not in str(benchmark)


def test_custom_code_outputs_are_named_after_their_target(tune_eval, eval_only):
    """The step requires it. Rename a target without renaming its output and the submit
    fails or the artifact lands unregistered."""
    for build in (tune_eval, eval_only):
        for name, target in build["targets"].items():
            if steps_of(target, CUSTOM_CODE_STEP):
                assert name in target["outputs"], (
                    f"custom_code target {name!r} must declare an output named {name!r}, "
                    f"has {sorted(target['outputs'])}"
                )


def test_fm_eval_output_is_named_eval_results(tune_eval):
    """Not after the target: the step's log monitor hardcodes this binding_id."""
    assert "eval_results" in tune_eval["targets"]["fmeval"]["outputs"]


# --- the tuning config's traps ------------------------------------------------------------


def test_dataprocessor_is_default_not_odm(tune_eval):
    """The step's own default is `odm` -- online data mixing, a bandit for reweighting
    several tagged corpora. There is one corpus here."""
    config = tuning_step(tune_eval)["config"]["tuning_data_config"]
    assert config["dataprocessor"]["type"] == "default"


def test_every_dataset_spells_out_max_seq_length_in_fn_kwargs(tune_eval):
    """Not inherited: the data processor injects only `tokenizer` into handler kwargs, so
    omitting this leaves truncation off entirely."""
    config = tuning_step(tune_eval)["config"]
    declared = int(config["tuning_config"]["max_seq_length"])
    datasets = config["tuning_data_config"]["datasets"]
    assert datasets, "no datasets configured"
    for dataset in datasets:
        handlers = dataset["data_handlers"]
        assert [h["name"] for h in handlers] == [MASKING_HANDLER], dataset["name"]
        fn_kwargs = handlers[0]["arguments"]["fn_kwargs"]
        assert int(fn_kwargs["max_seq_length"]) == declared, (
            f"{dataset['name']}: handler max_seq_length must match tuning_config's"
        )
        assert fn_kwargs["conversation_column"] == "messages"


def test_effective_batch_is_eight_across_however_many_gpus(tune_eval):
    """The invariant behind "225 optimizer steps", which the tutorial tells readers to
    compare their run against.

    Effective batch is per_device * accum * gpus * nodes. Raising the GPU count without
    lowering `gradient_accumulation_steps` doubles it and halves the step count, and nothing
    fails -- the run just silently stops matching the documented loss trajectory, which is the
    one thing a reader uses to tell a healthy run from a dead one.
    """
    step = tuning_step(tune_eval)["config"]
    tuning, compute = step["tuning_config"], step["compute_config"]
    effective = (
        int(tuning["per_device_train_batch_size"])
        * int(tuning["gradient_accumulation_steps"])
        * int(compute["num_gpus_per_node"])
        * int(compute["num_nodes"])
    )
    assert effective == 8, (
        f"effective batch is {effective}, not 8: per_device="
        f"{tuning['per_device_train_batch_size']} accum={tuning['gradient_accumulation_steps']} "
        f"gpus={compute['num_gpus_per_node']} nodes={compute['num_nodes']}. Either restore the "
        "product to 8 or update TUTORIAL.md's step count and healthy-run table together."
    )


def test_lora_rank_is_spelled_r(tune_eval):
    """`r` is special-cased by the Helm chart into `--r`; `lora_rank` is silently ignored."""
    tuning = tuning_step(tune_eval)["config"]["tuning_config"]
    assert "r" in tuning and int(tuning["r"]) > 0
    assert "lora_rank" not in tuning


def test_acceleration_configs_are_lists(tune_eval):
    """BNBQLoraConfig is a parsable_dataclass filled positionally. A map arrives as one JSON
    string and fails inside the dataclass."""
    tuning = tuning_step(tune_eval)["config"]["tuning_config"]
    for key in ("bnb_qlora", "fast_kernels", "fast_moe"):
        if key in tuning:
            assert isinstance(tuning[key], list), f"{key} must be a list, got {type(tuning[key])}"


def test_pretokenized_path_sets_none_of_the_text_path_flags(tune_eval):
    tuning = tuning_step(tune_eval)["config"]["tuning_config"]
    for flag in PRETOKENIZED_CONFLICTS:
        assert flag not in tuning, (
            f"{flag} must not be set: the chat-template handler emits pretokenized "
            "input_ids/labels and fms-hf-tuning refuses that combination."
        )


def test_save_strategy_is_present_because_an_intermediate_checkpoint_is_declared(tune_eval):
    """The step's validator rejects the submit otherwise."""
    target = tune_eval["targets"]["tune"]
    tuning = tuning_step(tune_eval)["config"]["tuning_config"]
    if "intermediate_checkpoint_with_optimizer_state" in target["outputs"]:
        assert tuning.get("save_strategy") in ("steps", "epoch", "best")
        if tuning["save_strategy"] == "steps":
            assert tuning.get("save_steps")


def test_bf16_is_on_under_4bit_quantization(tune_eval):
    tuning = tuning_step(tune_eval)["config"]["tuning_config"]
    if tuning.get("bnb_qlora"):
        assert tuning.get("bf16") is True, "QLoRA compute dtype should be bfloat16"


# --- the custom_code arms -----------------------------------------------------------------


def test_every_inference_step_asks_for_a_gpu(tune_eval):
    """A step that runs a model locally must say so, because the default is not a GPU.

    Found by probe: an fm-eval target with no `compute_config` at all -- copied from the stock
    template, which omits it -- generated at ~54 s/sample for a 3B, which is CPU speed. The
    step still exits 0, so nothing fails; it is just twenty times slower than it should be.
    Absence of a compute_config is the trap, not a wrong value in one.
    """
    for name in ("tune", "fmeval", "benchmark"):
        compute = tune_eval["targets"][name]["steps"][0]["config"].get("compute_config")
        assert compute, f"{name}: no compute_config, so it takes whatever the step defaults to"
        assert int(compute.get("num_gpus_per_node", 0)) >= 1, (
            f"{name} runs a model locally and needs at least one GPU"
        )


def test_the_merge_step_asks_for_no_gpu(tune_eval):
    """The counterpart: merging is a load, a matmul-free weight fold and a save. Asking for a
    GPU there queues behind other work for nothing."""
    compute = tune_eval["targets"]["merge"]["steps"][0]["config"]["compute_config"]
    assert int(compute["num_gpus_per_node"]) == 0


@pytest.mark.parametrize("path", [TUNE_EVAL, EVAL_ONLY])
def test_repo_cloning_steps_cd_into_this_directory(path):
    """custom_code has no subdir key and runs from the clone root. The repo holds three
    frameworks side by side, so an un-prefixed command resolves against the wrong one."""
    build = load(path)
    for name, target in build["targets"].items():
        for step in steps_of(target, CUSTOM_CODE_STEP):
            config = step["config"]["custom_code_config"]
            assert "granite-fine-tuning" in config["github_url"], (
                f"{name}: every custom_code step clones this repo"
            )
            for key in ("setup_command", "start_command"):
                assert "cd granite-build" in config[key], f"{name}.{key}"


@pytest.mark.parametrize("path", [TUNE_EVAL, EVAL_ONLY])
def test_generation_arms_run_python_unbuffered(path):
    """Without -u the step's log monitor sees nothing until the buffer flushes, which on a
    long generation arm is indistinguishable from a hang."""
    build = load(path)
    checked = 0
    for name, target in build["targets"].items():
        for step in steps_of(target, CUSTOM_CODE_STEP):
            start = step["config"]["custom_code_config"]["start_command"]
            if "src.triage" not in start:
                continue  # the merge target runs tools/merge_lora.py, not this package
            assert "python -u -m" in start, (
                f"{name}: use `python -u -m` so output reaches the log monitor"
            )
            for buffered in ("python -m", "python3 -m"):
                assert buffered not in start, f"{name}: buffered invocation present"
            checked += 1
    assert checked, f"{path.name}: no custom_code step runs this package -- test asserts nothing"


@pytest.mark.parametrize("path", [TUNE_EVAL, EVAL_ONLY])
def test_the_gold_set_is_regenerated_with_the_documented_flags(path):
    """The benchmark regenerates the eval set on the node. Different flags there mean it
    scores a different gold set than the corpus was built around."""
    build = load(path)
    for target in build["targets"].values():
        for step in steps_of(target, CUSTOM_CODE_STEP):
            start = step["config"]["custom_code_config"]["start_command"]
            if "build_dataset" not in start:
                continue
            for flag in ("--n-train 600", "--n-val 60", "--n-eval 90", "--seed 17"):
                assert flag in start, f"missing {flag}"
