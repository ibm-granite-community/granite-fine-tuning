# Fine-tuning Granite 4.2 3B using granite.build

This directory contains information related to how to fine-tune Granite 4.2 models using granite.build. It is meant for users already familiar with [granite.build](https://github.com/ibm-granite/granite.build) It includes a walk through an example: a LoRA adapter that makes
Granite 4.2 3B reason in `<think>` tags and then emit a schema-valid JSON clinical-triage
payload, trained and evaluated entirely through the `tuning`, `custom_code` and `fm-eval`
steps.

- **[TUTORIAL.md](TUTORIAL.md)** — a detailed, step-by-step tutorial in ten steps.
- **[TRAPS.md](TRAPS.md)** — the reference on what to consider. Family facts, five verified traps in the
  `tuning` step's data handlers, and the recipes to re-verify each one. Read this if you
  want the knowledge without the walkthrough.

Everything the cluster runs is in two files:

| File | Targets |
| --- | --- |
| [`builds/triage-tune-eval.yaml`](builds/triage-tune-eval.yaml) | `tune` → `merge` → `fmeval`, and `tune` → `benchmark` |
| [`builds/triage-eval-only.yaml`](builds/triage-eval-only.yaml) | `benchmark` against an adapter you already have |

## Quickstart

```bash
pip install -r requirements-dev.txt

python -m src.triage.build_dataset      # local: corpus + its content-addressed name
python -m src.triage.preflight          # local: prove the loss mask, no GPU
pytest -q                               # local: invariants, all CPU

gb artifact push --from-local data/gb_upload --artifact-name med_triage_sft_0e546b4760 \
  --type fileset --store lh --space public --certify-no-restrictions
gb build validate -f builds/triage-tune-eval.yaml --space public --verbose-validation
gb build start    -f builds/triage-tune-eval.yaml --space public

gb build events   <BUILD_ID>            # watch the fan-out
gb artifact list  --build-id <BUILD_ID> --show-all
```

The corpus artifact almost certainly exists already — the name is a hash of the corpus
bytes and the space is shared, so `gb artifact push` will reject it as a duplicate and that
is the expected path, not a failure. [TUTORIAL.md](TUTORIAL.md) Step 3 explains.

## Build files

```
tune (tuning, 1 GPU)
  ├── final_checkpoint ──▶ merge (custom_code, 0 GPU) ──▶ fmeval (fm-eval sanity arm, 1 GPU)
  └── final_checkpoint ──▶ benchmark (custom_code, 1 GPU, the result)
```

`benchmark` binds the adapter rather than the merged model, so it runs alongside `merge`
instead of after it. gbserver derives that from the bindings — nothing in the YAML requests
it. `merge` exists only because fm-eval wants a model path.

## What to expect

Four arms, `{base, tuned}` × `{thinking, suppressed}`, 60 samples each, strict parsing.
Measured on build `8d65bd81`, which ran `builds/triage-eval-only.yaml` against the adapter
from `98c08498`:

| arm | JSON validity | reasoning | triage acc | think tokens | mean latency |
| --- | --: | --: | --: | --: | --: |
| `base/thinking` | 0.0% | 0.0% | 0.0% | — | 31.66s |
| `base/nothink` | 31.7% | 0.0% | 25.0% | — | 28.93s |
| `tuned/thinking` | **100.0%** | **100.0%** | **100.0%** | 205 | 28.10s |
| `tuned/nothink` | **100.0%** | 0.0% | 91.7% | — | 7.14s |

Strict failure modes: `base/thinking` is `NO_JSON_OBJECT` 60 — the un-tuned model given a
reasoning budget reasons at length and never lands a payload, 60 times out of 60.
`base/nothink` is `NO_JSON_OBJECT` 41 / `OK` 19. Both tuned arms are `OK` 60.

Three things in that table are worth more than the headline:

- **Against `base/nothink`, not `base/thinking`.** The 0.0% → 100.0% jump is real and
  flattering; the honest comparison is 31.7% → 100.0% on validity and 25.0% → 100.0% on
  accuracy. Quote the second.
- **The suppressed path does *not* regress here**, which is not what training on
  reasoning-only targets predicts. `tuned/nothink` holds 100.0% validity against the base
  arm's 31.7% — but read that as two of three runs, not as the arm's value. The first
  measurement of it came back at 3.3%, and the 100.0% has since repeated exactly. This is the
  one arm where a single figure is not a measurement, and this file does not compare it with
  the other implementations.
- **Thinking costs 3.93× latency for +0.0 points of validity.** 28.10s against 7.14s, for
  nothing on validity and 8.3 points on accuracy (91.7% → 100.0%). If you are paying for
  reasoning tokens, that ratio — not the validity column — is the number to argue about.

`triage acc` can never exceed JSON validity, because an unparseable output counts as wrong
rather than excluded. The two being equal on `tuned/thinking` means every payload it emitted
was also correct.

## Goal output format of the fine-tuned model

```json
{
  "triage_level": "CRITICAL_EMERGENCY" | "URGENT_CARE" | "ROUTINE_VISIT",
  "primary_system": "Cardiovascular",
  "recommended_action": "Call emergency services immediately.",
  "specialty": "Emergency Medicine"
}
```

`extra="forbid"` — an invented `"confidence": 0.9` is drift and gets surfaced, not absorbed.
Placeholder values (`N/A`, `TODO`, `string`, …) are rejected: a model emitting
`"specialty": "N/A"` has not done the task, and counting it valid would inflate the headline.

Parsing is a **total function**. `parse_triage_payload` always returns a `ParseResult`,
never raises, and classifies failures as `EMPTY_OUTPUT`, `NO_JSON_OBJECT`,
`JSON_DECODE_ERROR` or `SCHEMA_VIOLATION`, reporting the *most advanced* failure — a schema
violation is far more diagnostic than "no JSON found". Extraction tries fenced `json` blocks
last-first (the payload follows the reasoning), then other fenced blocks, then a
string-aware brace scan. Cosmetic repair (trailing commas, smart quotes) is **opt-in**, so
headline validity measures the model rather than our heuristics; the repaired rate is
reported beside it.

## Metrics

| Metric | Definition |
| --- | --- |
| JSON validity | Fraction passing strict Pydantic validation (`+repair` reported separately) |
| Reasoning presence | Properly closed, non-empty think block — **prefill-aware** |
| Reasoning chars / tokens | Mean and median chars, plus mean tokens |
| Triage accuracy | Parsed strictly *and* matched gold, over every gold-labelled sample |
| Latency | Aggregate tokens/sec and mean latency, thinking on vs off |

Two of those need a caveat:

- **Reasoning presence is prefill-aware for a reason.** Granite 4.2 prefills the opening
  think tag — the prompt ends `<|im_start|>assistant\n<think>\n` — so the model never
  generates `<think>`, and a naive `re.search(r"<think>(.*?)</think>")` scores **0% even for
  perfect output**. `metrics.extract_reasoning` takes a `think_prefilled` flag. This is the
  single most portable thing in this repo.
- **Triage accuracy counts an unparseable output as wrong**, not as excluded, so it can
  never exceed JSON validity — a 20% validity rate caps accuracy at 20%. Read the two
  together and read the gap as "of what it emitted, how much was right."

Methodology: aggregate throughput (total tokens / total wall time), not a mean of per-sample
rates. Base arms run under `PeftModel.disable_adapter()` on the **same** loaded weights, so
the latency delta reflects the thinking budget rather than allocator state. Greedy decoding,
batch size 1, one warmup generation discarded. bf16 on GPU, matching what the step trained
in.

## Sub-repo layout

| Path | Role |
| --- | --- |
| `builds/` | The two build YAMLs — the whole interface to the cluster |
| `src/triage/schema.py` | Pydantic V2 contract + the total, never-raising parser |
| `src/triage/data_engine.py`, `build_dataset.py` | Synthetic corpus, and its content-addressed artifact name |
| `src/triage/gb_masking.py` | Faithful reimplementation of the step's masking handler, plus the multi-turn template patch |
| `src/triage/preflight.py` | Proves the loss mask against the build YAML you are about to submit |
| `src/triage/evaluate.py`, `metrics.py` | The 4-arm benchmark, run on a cluster GPU by the `benchmark` target |
| `tools/merge_lora.py` | Folds the adapter into the base, run on the cluster by the `merge` target |
| `tests/` | 105 tests, all CPU. `test_build_files.py` pins the YAMLs; `test_template_parity.py` asserts our masking is token-identical to the step's real handler |

## Hardware

The tutorial is using a lightweight model and can be fine-tuned with modest GPU support. The way it is set up, nothing runs locally except the corpus, the preflight and the tests. Disk: ~10 MB for the
tokenizer, ~2 MB for the corpus. Fetching the adapter is **3.3 GB** — a rank-32 LoRA on a 3B
base, but `modules_to_save` duplicates the embedding and tied-head tables. The merged model
is a full 3B on top, and only the fm-eval arm needs it.

## Data, licensing and scope

The training and benchmarking corpus is **synthetic** — generated from its own labels with fixed sentence templates.
That makes the pipeline reproducible with no data licence, and it makes the headline
accuracies a **format result, not a clinical one**: the adapter learns a label-to-pattern
mapping, which is what a final loss near zero and an `eval_ppl` of 1.0 report. This is the
most important caveat here. Do not read these numbers as evidence about triage; read them as
evidence that the masking, the template handling and the schema constraint work.

A MedQA path exists in `data_engine.py` but its labels are keyword-derived weak supervision,
not ground truth, and it says so before you can use it.
