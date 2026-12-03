# Fine-tuning Granite 4.2 with LLaMA Factory

This directory contains information related to how to fine-tune Granite 4.2 models using Llama-Factory. It includes a complete Llama-Factory example for Granite 4.2, written for people who already use the
framework: 4-bit QLoRA on
[`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b)
(Apache-2.0) to emit reasoning in native `<think>` tags followed by a schema-validated
JSON payload, then benchmark the adapter against the un-tuned base model.

```
vignette ──▶ <think> 4 numbered reasoning steps </think> ──▶ ```json {4-key payload} ```
```

The two main pieces of information are: 
- **[TUTORIAL.md](TUTORIAL.md).** - a step-by-step tutorial how to fine-tune a Granit 4.2 3B model.
- **[TRAPS.md](TRAPS.md)** - the reference of traps and verification recipes, independent of this example.

## The short version

Every step of the tutorial is a native `llamafactory-cli` command:

```bash
python tools/register_template.py                        # once per LLaMA Factory install
llamafactory-cli train  configs/granite42_qlora.yaml     # train
llamafactory-cli train  configs/predict_think.yaml       # generate
python tools/score.py   outputs/predict-*                # score
llamafactory-cli chat   configs/chat.yaml                # try it
llamafactory-cli export configs/merge.yaml               # merge
```

The one piece of code that matters is `template/granite42.py`, twenty lines, because
**no stock LLaMA Factory template fits Granite 4.2.** It moved to ChatML and it prefills
the opening think tag, so both obvious choices are wrong:

| Approach | What happens |
| --- | --- |
| `template: granite4` | Emits Granite **3.x** markup. `<\|start_of_role\|>` is not in this vocabulary — 9 BPE pieces. |
| omit `template` | Auto-parse slices mid-tag, yielding the assistant slot `'/think>{{content}}<\|im_end\|>\n'`, and because `<think>` is no longer in it, selects plain `Template` — so **`enable_thinking` is silently ignored**. |

Neither raises. Both produce an adapter, a plausible loss curve, and exit code 0.

## What to expect

Four arms, `{tuned, base} × {thinking, nothink}`, 60 samples each, strict parsing:

| arm | JSON validity | reasoning | triage acc | think tokens | mean latency |
| --- | --: | --: | --: | --: | --: |
| `base-think` | 100.0% | 0.0% | 63.3% | — | 2.38s |
| `base-nothink` | 100.0% | 0.0% | 61.7% | — | 2.33s |
| `tuned-think` | **100.0%** | **100.0%** | **100.0%** | 205 | 17.15s |
| `tuned-nothink` | 35.0% | 0.0% | 35.0% | — | 13.99s |

*Measured through the commands above, on the shipped configs with no overrides. Strict
failure modes: both base arms and `tuned-think` are `OK` 60; `tuned-nothink` is
`NO_JSON_OBJECT` 39, `OK` 21.*


## Layout

```
TUTORIAL.md            the how-to
TRAPS.md               traps and verification recipes
template/granite42.py  the chat template
configs/               one LLaMA Factory YAML per command
tools/                 register_template, check_template, show_mask, score
src/triage/            the task: schema, prompts, corpus generator, metrics
tests/                 92 tests, no GPU, tokenizer only
```

## Verify without a GPU

```bash
pip install -r requirements-dev.txt
python tools/register_template.py
pytest -q                              # 92 passed
python tools/check_template.py         # byte-parity against Granite's own template
python -m src.triage.build_dataset
python tools/show_mask.py              # what the loss is computed on
```

## Scope

A demonstration of a fine-tuning and evaluation pipeline. **Not a medical device, not
clinically validated, not fit for patient care.** The vignettes are schematic teaching
cases and these metrics measure format compliance, not clinical correctness.
