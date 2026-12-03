# Fine-tuning Granite 4.2 3B using Axolotl

This directory contains information related to how to fine-tune Granite 4.2 models using [Axolotl](https://github.com/axolotl-ai-cloud/axolotl). It is meant for users already familiar with Axolotl. 
It includes a walk through an example: a LoRA adapter that makes
[`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b)
(Apache-2.0) to emit step-by-step reasoning in native `<think>` tags followed by a
Pydantic-validated JSON triage payload — then benchmark the adapter against the un-tuned
base model.

```
vignette ──▶ <think> 4 numbered reasoning steps </think> ──▶ ```json {4-key payload} ```
                              │                                         │
                    Reasoning Presence Rate                   JSON Validity Rate
                    Reasoning Char/Token Count                Triage Accuracy
                              └──────────── tokens/sec ───────────┘
```



The main content files are:
 - **[TUTORIAL.md](TUTORIAL.md)** — a detailed, step-by-step tutorial using Axolotl
 - **[GRANITE-4.2-AXOLOTL-TIPS.md](GRANITE-4.2-AXOLOTL-TIPS.md)** — a reference: family facts, verification recipes, a trap summary.



## Key insights

**Axolotl needs no custom template for Granite 4.2.**

`chat_template: tokenizer_default` is Axolotl's default and the correct choice here: it
hands Granite's own Jinja template to the prompt strategy, so the training text is
byte-identical to what the model sees at inference. Nothing to register, nothing to
verify against an official render. That problem is simply gone.

What replaces it is the **loss mask**. Axolotl does not parse the template to find where
an assistant turn begins. It renders the conversation twice — once with the real content,
once with the content replaced by the literal string `[[dummy_message]]` — and diffs the
two token sequences from both ends. Granite 4.2 prepends `<think></think>` to any
assistant content containing neither think tag, and `[[dummy_message]]` contains neither,
so:

```
probe : <|im_start|>assistant\n<think></think>[[dummy_message]]<|im_end|>\n
real  : <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>\n
                               ^^^^^^^^ shared prefix    shared suffix ^^^^^^^^^^^^
```

The mask that falls out is, happily, the right one: the prefilled `<think>` is **excluded**
(correct — at inference it comes from the prompt), and the reasoning with its closing
`</think>` is **included**. But it is right by coincidence of two upstream behaviours, not
by configuration, so `tests/test_template_parity.py` pins both — including the one-token
overshoot where the span starts on the `\n` after `<think>` rather than after `<think>\n`.

The trap is the alternative that looks *more* correct:

| Approach | What happens |
| --- | --- |
| `chat_template: tokenizer_default` | Correct. Granite's own template; `<think>` masked, reasoning trained. |
| `chat_template: chatml` | Granite 4.2 **is** ChatML, and for single-turn data this produces **byte-identical training text**. But Axolotl's bare chatml template injects nothing into the probe render, so the prefilled `<think>` lands **inside** the loss span. Worse: Axolotl writes the selected template into the saved `tokenizer_config.json`, so the adapter ships a tokenizer that no longer prefills `<think>` and no longer honours `enable_thinking`. |

The second consequence of prefilling is framework-independent: **a naive
`re.search(r"<think>(.*?)</think>")` on completions scores 0% reasoning presence even for
perfect outputs**, because the opening tag was never generated. `metrics.extract_reasoning`
handles this via `think_prefilled`, and the thinking-suppressed arm passes
`think_prefilled=False` since its prompt already closed the block.

---

## Quickstart

```bash
# cu126 or cu130; cu124 carries no torch >= 2.11, so it fails the pin. See TUTORIAL.md Step 0.
pip install 'torch>=2.11,<=2.12.1' --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-dev.txt

pytest -q                                  # verify the invariants first
python run_pipeline.py --preflight-only    # build data, show the loss mask, no weights
python run_pipeline.py                     # data -> train -> benchmark
```

Stages are independently runnable:

```bash
CFG=configs/granite42_3b_qlora_triage.yaml
python -m src.triage.build_dataset --n-train 600 --n-eval 90
axolotl preprocess $CFG --debug                             # the loss mask, authoritatively
axolotl train $CFG                                          # the adapter
python -m src.triage.evaluate --adapter outputs/granite42-3b-qlora-triage --max-samples 60
```

`python -m src.triage.train --preflight` is the same mask check reduced to four lines, with no
GPU and no Axolotl needed; `--dry-run` validates the config. Neither is required to train.

Multi-GPU: `axolotl train configs/...yaml` already launches through accelerate. Use
`--launcher torchrun` if you prefer.

> `axolotl train configs/...yaml` works directly — no template has to be registered
> in-process, and per-run overrides are Axolotl's own flags (`--num-epochs 1`, `--lora-r 16`;
> one exists for every config key). `src/triage/train.py` adds only `--preflight` and the
> `--dry-run` validator, and is not required.


## What is and isn't verified


**Verified by execution — `pytest -q` gives 90 passed:**

- Schema parsing, reasoning extraction, metrics arithmetic, report rendering, data engine
  determinism, and every supervised target round-tripping through the same validator used
  for grading.
- Against the **real Granite 4.2 tokenizer**: ChatML control tokens are single tokens,
  Granite-3.x tokens are absent from the vocab (9 BPE pieces each), no BOS/EOS is
  auto-added, assistant content is passed through the template verbatim, and the
  generation prompt is an exact prefix of the training text.
- **The mask, computed the way Axolotl computes it**: the probe render really does receive
  `<think></think>`; the assistant span excludes the opening `<think>` and includes
  `</think>`; reasoning and payload are both in the loss; system and user turns are masked;
  `<|im_end|>` is trained under `train_on_eos: turn` and not under `none`; the span is
  contiguous and starts on the newline after `<think>`.
- **Why `chatml` is worse**, as executable assertions: identical training text, `<think>`
  inside the loss span, and a generation prompt with no prefill at all.
- That the `reasoning_content` field route emits a *different* separator (`\n` not `\n\n`).
- The evaluation harness's prompt equals the training prompt prefix — the classic "adapter
  did nothing" cause, pinned by a test.
- `--preflight` on the shipped 600-example corpus, **without Axolotl** (the CPU-only path):
  749 total tokens, 291 trained, `reasoning in loss: True`, `prefilled <think> masked: True`,
  `eos in loss: True`. The next section confirms Axolotl itself computes the same thing.
- All 7 LoRA target modules confirmed present in the checkpoint's safetensors index.
- Corpus build: balanced 200/200/200 across the three dispositions.
- The shipped config passes its own checks, and each silent-failure variant is rejected.

**Verified on a real training run (2×H100, Axolotl 0.18.0):**

- **The reimplementation is faithful.** `ax_template.compute_labels` — a port of `find_turn`
  written against the 0.18.0 source — produces figures **identical** to the real code path:
  749 total tokens, 291 trained, `reasoning in loss: True`, `prefilled <think> masked: True`,
  `eos in loss: True`. With Axolotl importable, `--preflight` reports `mask computed by :
  axolotl (authoritative)` and nothing else changes. `axolotl preprocess --debug` confirms it
  independently, labelling every system and user token `-100`. Checked for **single-turn data
  only**; re-run the cross-check after an Axolotl upgrade, since `find_turn` is an
  implementation detail rather than a public API.
- **Training is stable as shipped.** 225 steps, **0 NaN steps**, `grad_norm` 0.027–0.65,
  `eval_loss` 2.133 → ~1e-05, `train_loss` 0.052, `train_runtime` 361-374 s across four runs.
  Reentrant `gradient_checkpointing: true` behaved.
- **The attention kernel is declared, and declaring it is free.** The config sets
  `attn_implementation: eager`; it previously named nothing, which left the pinned
  `transformers` to supply SDPA silently. A controlled 2×H100 A/B — same commit, corpus and
  seed, differing only in that key — measured eager **360.7 s** against SDPA **363.7 s**
  (0.624 vs 0.619 steps/s), both with 0 non-finite gradients over 225 steps. Eager was
  marginally *faster*, inside the run-to-run spread, so there is no throughput cost to weigh
  against its safety on older `transformers`. `--attn-implementation sdpa` switches for a run.
- **Peak memory 4.7 GiB per GPU** (~5.1 GiB reserved) at `sequence_len: 4096`,
  `micro_batch_size: 1` — well under the ~10-12 GB this file used to estimate. That is the
  **per-step** peak; Axolotl's end-of-run summary line reports ~3.5 GiB under the same key
  name, so compare like with like.
- **The adapter's own metadata matches what was trained**: `r=32`, `lora_alpha=64`,
  `lora_dropout=0.05`, all 7 target modules, 62,259,200 trainable params (1.67% of 3.72B),
  249 MB on disk.
- **The benchmark numbers below are measured**, not illustrative.

**Still not verified:**

- **Multi-turn data.** The mask agreement was checked only for the single-turn case; multi-turn
  brings `truncate_history_thinking` into play and shifts later turn boundaries.
- **Generalization of any kind.** The eval split comes from the same generator as the training
  split, so the benchmark measures in-distribution format compliance. The near-zero eval loss
  is memorization of a formulaic corpus, not clinical skill — see the caveat under Results.
- **`medqa` mode and the non-CUDA bitsandbytes backends** (ROCm, XPU, Gaudi, CPU) remain
  unexercised.

### Results

Measured on 60 eval samples, greedy, 640 max new tokens, one shared 4-bit base, over **three
independent runs** of the same recipe — two on SDPA, one on the shipped
`attn_implementation: eager`. A `/` separates the runs where they disagree, oldest first:

| arm | JSON validity | reasoning present | mean think tokens | tok/s | mean latency | triage acc |
| --- | --: | --: | --: | --: | --: | --: |
| `base/thinking` | 3.3% / 0.0% / 1.7% | 0.0% | - | 19.8 / 20.0 / 20.5 | 32.31s / 31.98s / 31.29s | 3.3% / 0.0% / 1.7% |
| `base/nothink` | 100.0% | 0.0% | - | 20.4 / 20.3 / 21.1 | 3.69s / 3.77s / 3.60s | **61.7%** |
| `tuned/thinking` | **100.0%** | **100.0%** | **205** | 12.5 / 11.6 / 12.9 | 22.39s / 24.06s / 21.61s | **100.0%** |
| `tuned/nothink` | 70.0% / **1.7%** / **96.7%** | 0.0% | - | 12.4 / 11.9 / 12.9 | 21.01s / 17.43s / 5.98s | 70.0% / 1.7% / 96.7% |

Four results are worth more than the headline:

- **The in-distribution arms reproduce exactly; the off-distribution one is not even
  directional.** `tuned/thinking` returned 100/100/100 at 205 mean think tokens all three
  times, and `base/nothink` returned 100.0% validity at 61.7% accuracy all three times.
  `tuned/nothink` returned **42, then 1, then 58** valid payloads out of 60 — a 95-point
  spread. Under greedy decoding at batch size 1, on the same corpus, that is not noise, and the
  three stable arms rule out a scoring change. It is the adapter's off-distribution behaviour,
  which near-identical final weights can reorganise completely.
- **`base/thinking` fails by truncation, not schema drift.** 56, then 59, then 57 of 60 are
  `NO_JSON_OBJECT`: the untuned model reasons until it exhausts the 640-token budget and never
  closes `</think>`, so no payload is reached. Raising the cap changes this number.
- **`base/nothink` is already 100% valid**, so the adapter's contribution is not the JSON
  contract in isolation — it is 61.7% → 100% accuracy, plus the ability to reason without the
  reasoning destroying the format.
- **`tuned/nothink` is unpredictable in *both* directions**, and the third run is why that
  wording changed. Two runs landed below the untuned base and this file used to say the arm
  "collapses to somewhere worse than the base". The third returned 96.7% validity at 96.7%
  accuracy — **better** than `base/nothink`'s 61.7% — so "worse than base" was a description of
  two draws, not a property of the recipe. The *mechanism* is unchanged and visible in the
  latency column: every training target contained a think block, so `enable_thinking=False` is
  off-distribution, and the adapter either rambles to the token cap (17.43s, 1 payload) or
  answers immediately (5.98s, 58 payloads). Which one you get is not something this recipe
  determines. If you need both modes, train on both — and measure this arm on your own adapter
  rather than quoting any figure from here. See
  [TIPS Trap E′](GRANITE-4.2-AXOLOTL-TIPS.md).

> **Read the 100%s as a format result, not a clinical one.** The synthetic corpus renders
> reasoning *from* the label with fixed templates, the gold labels are correct by construction,
> and the eval split shares its generator with the training split. The adapter memorized a
> label-to-pattern mapping, which is exactly what `eval_ppl: 1.0` says. These numbers
> demonstrate the pipeline; they are not evidence the model triages well.

> **On multi-GPU:** effective batch is `micro_batch_size × gradient_accumulation_steps ×
> world_size`. The shipped config targets 8 on one GPU, so scale
> `gradient_accumulation_steps` down by the GPU count or you will silently train a different
> recipe at the same learning rate. The run above used `gradient_accumulation_steps: 4` on 2
> GPUs. See [TIPS §7.1](GRANITE-4.2-AXOLOTL-TIPS.md).

---


---

## Layout

| Path | Role |
| --- | --- |
| `src/triage/schema.py` | Pydantic V2 contract + total (never-raising) parser |
| `src/triage/prompts.py` | System/user prompts; **the** definition of the target string |
| `src/triage/ax_template.py` | The chat-template contract + Axolotl's mask, reproduced |
| `src/triage/data_engine.py` | Label-first vignette generator + MedQA adapter |
| `src/triage/build_dataset.py` | `messages` JSONL splits + the gold eval set |
| `src/triage/metrics.py` | Reasoning extraction + the four metrics |
| `src/triage/train.py` | Config validator, `--preflight` mask report, `axolotl train` launch |
| `src/triage/evaluate.py` | 4-arm base-vs-adapter benchmark |
| `configs/granite42_3b_qlora_triage.yaml` | All hyperparameters |

There is no dataset registry file. Axolotl takes a path and a `type` in the config, so all of
the dataset wiring lives in the YAML here.

## Configuration

| Setting | Value |
| --- | --- |
| Quantization | 4-bit NF4, double quantization, bf16 compute — all implied by `adapter: qlora` + `load_in_4bit` |
| LoRA | rank 32, alpha 64, dropout 0.05 |
| Target modules | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |
| Context length | 4096 (`sequence_len`) |
| Loss | assistant turns only (`train_on_inputs: false`), **reasoning included**, `<|im_end|>` trained |
| Schedule | 3 epochs, lr 1e-4 cosine, effective batch 8, gradient checkpointing |

The reasoning is trained because it is in the target text and the probe-render diff leaves
it inside the span — not because of a flag. That is exactly why `--preflight` prints
`reasoning in loss` rather than trusting the config.

---

## The strict JSON contract

```json
{
  "triage_level": "CRITICAL_EMERGENCY" | "URGENT_CARE" | "ROUTINE_VISIT",
  "primary_system": "Cardiovascular",
  "recommended_action": "Call emergency services immediately.",
  "specialty": "Emergency Medicine"
}
```

`extra="forbid"` — an invented `"confidence": 0.9` is drift and gets surfaced, not
absorbed. Placeholder values (`N/A`, `TODO`, `string`, …) are rejected: a model that emits
`"specialty": "N/A"` has not done the task, and counting it valid would inflate the
headline metric.

Parsing is a **total function**. `parse_triage_payload` always returns a `ParseResult`,
never raises, and classifies failures as `EMPTY_OUTPUT`, `NO_JSON_OBJECT`,
`JSON_DECODE_ERROR`, or `SCHEMA_VIOLATION` — reporting the *most advanced* failure, since a
schema violation is far more diagnostic than "no JSON found". Extraction tries fenced
`json` blocks (last first — the payload follows the reasoning), then other fenced blocks,
then a string-aware brace scan that tolerates `{` inside JSON strings and returns truncated
spans as partial captures.

Cosmetic repair (trailing commas, smart quotes) is **opt-in**, so the headline validity
rate measures the model rather than our heuristics; the repaired rate is reported
alongside it.

## Metrics

| Metric | Definition |
| --- | --- |
| JSON Validity Rate | Fraction passing strict Pydantic validation (`+repair` reported separately) |
| Reasoning Presence Rate | Properly closed, non-empty think block (prefill-aware) |
| Reasoning Char/Token Count | Mean and median chars, plus mean tokens |
| Inference Latency | Aggregate tokens/sec and mean latency, thinking on vs off |

Extras: `triage_accuracy` against gold labels, `truncated_reasoning_rate`, and a per-arm
failure-mode breakdown.

Methodology notes worth knowing:

- Throughput is **aggregate** (total tokens / total wall time), not a mean of per-sample
  rates, which would over-weight short generations.
- Base arms run under `PeftModel.disable_adapter()` on the **same** quantized weights, so
  the latency delta reflects the thinking budget rather than allocator state.
- Greedy decoding, batch size 1, one warmup generation discarded.
- The spec's "Reasoning Character Count" says *characters* but *tokens* are what cost
  compute; both are reported.
- `triage_accuracy` counts a sample correct only if it parsed strictly *and* matched gold,
  over every sample carrying a gold label — an unparseable output counts as wrong, not as
  excluded. So it can never exceed JSON Validity: a 20% validity rate caps accuracy at 20%.
  Read the two together, and read the gap as "of what it emitted, how much was right."

---

## Data and licensing

**`synthetic` (default)** is label-first: a disposition and clinical pattern are chosen,
then the vignette is rendered *from* them. Gold labels are therefore correct by
construction, which is what makes the accuracy column interpretable. 15 patterns across 8
body systems, no network, deterministic under `--seed`.

**`medqa` (opt-in)** reads real USMLE-style vignettes from
`GBaker/MedQA-USMLE-4-options` (CC-BY-4.0). **Its triage labels are keyword-derived weak
supervision, not ground truth** — MedQA carries no triage annotations, and the rule in
`weak_label_medqa` will be wrong on a meaningful fraction of cases. Use it to exercise the
real-data plumbing or as a noisy pre-training stage; do not report its accuracy as a
clinical result.

**On PubMedQA** (MIT-licensed): it is yes/no/maybe QA over *research abstracts* — there is
no patient in it to triage. It is a poor fit for this task profile and is deliberately not
wired in. Wiring it up is where an otherwise sensible pipeline starts producing confident
nonsense, so the honest move is to say so rather than add an adapter for it.

If you want real triage labels, they have to come from clinician annotation. No
permissively licensed corpus supplies this four-field schema off the shelf.

## Hardware

3B at 4-bit with rank-32 LoRA, 4096 context, batch 1 + grad-accum and gradient checkpointing
measured at **4.3-4.7 GiB peak allocated** per GPU (5.12 GiB reserved in both runs), so an 8 GB
card is enough. Training the shipped 600-example corpus took **370-374 s** for 225 steps on
2×H100 at ~1.6 s/step.
Evaluation loads one 4-bit base plus the adapter, and is the slow half: the default 60 samples
across four arms took ~80 minutes on one H100.

Not NVIDIA-specific: `bitsandbytes` 0.49.x documents 4-bit QLoRA across CUDA, AMD ROCm,
Intel XPU, Intel Gaudi (partial) and CPU, though backend maturity varies — check its
[install matrix](https://huggingface.co/docs/bitsandbytes/main/en/installation). If 4-bit
is unavailable on your platform, `--adapter lora --no-load-in-4bit` falls back
to bf16 LoRA at roughly double the memory. See [TUTORIAL.md](TUTORIAL.md) Step 4.

## Scope

Demonstration of a fine-tuning and evaluation pipeline. Not a medical device, not
clinically validated, and not fit for patient care. The synthetic vignettes are schematic
teaching cases, and the metrics here measure **format compliance**, not clinical
correctness.
