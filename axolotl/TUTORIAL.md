# Tutorial: fine-tuning Granite 4.2 3B with Axolotl

This tutorial is for users already familiar with Axolotl follows a QLoRA SFT of [`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b)
(Apache-2.0) that teaches it to reason in Granite's native `<think>` tags and then emit a
strictly validated JSON triage payload:

```
vignette ──▶ <think> 4 numbered reasoning steps </think> ──▶ ```json {4-key payload} ```
```

You can find the example in the repository's [README](../README.md). It takes the reader through this fine-tuning example step-by-step and explains Granite 4.2 specifics as they arise. For general tips and tricks fine-tuning Granie 4.2 with Axolotl read [GRANITE-4.2-AXOLOTL-TIPS.md](GRANITE-4.2-AXOLOTL-TIPS.md) ;
 [§1.1](GRANITE-4.2-AXOLOTL-TIPS.md#11-a-complete-config-to-start-from) is a complete config
 if you want to skip straight to running something.

## Considerations for Granite 4.2

Five issues worth considering are listed below. Three of the five are there to *prevent* a silent failure rather than to enable a feature:

| Line | Why it is not boilerplate | Step |
| --- | --- | --- |
| `chat_template: tokenizer_default` | Also Axolotl's default — stated because `chatml` is the tempting wrong answer and breaks the mask *and* the saved tokenizer | [1](#step-1--read-the-config-the-five-lines-that-are-not-boilerplate), [3](#step-3--prove-the-loss-mask-before-you-spend-a-gpu) |
| `attn_implementation: eager` | An unset key here is an *unobservable* inherited choice, and SDPA's backward pass NaNs this checkpoint on some `transformers` | [4](#step-4--train) |
| `train_on_eos: turn` | `none` gives you an adapter that never stops | [1](#step-1--read-the-config-the-five-lines-that-are-not-boilerplate) |
| `lora_target_modules` (7, named) | `lora_target_linear: true` finds the same set; naming them makes an upstream rename fail loudly | [1](#step-1--read-the-config-the-five-lines-that-are-not-boilerplate) |
| `adapter: qlora` + `load_in_4bit` | The entire quantization config — do not hand-build a `BitsAndBytesConfig` | [1](#step-1--read-the-config-the-five-lines-that-are-not-boilerplate) |

And three model behaviours with no config surface at all, which is why they need a walkthrough:

1. **Granite 4.2 prefills the opening think tag.** The generation prompt ends
   `<|im_start|>assistant\n<think>\n`. The model never emits `<think>`; it emits reasoning,
   then `</think>`, then the answer. This breaks the obvious way to score reasoning presence
   ([Step 5](#step-5--benchmark-four-arms-and-why-the-obvious-scoring-is-wrong)) and interacts
   with Axolotl's render-diff masking ([Step 3](#step-3--prove-the-loss-mask-before-you-spend-a-gpu)).
2. **Reasoning reaches the loss in two mutually exclusive ways**, differing by one newline, and
   `split_thinking: true` switches between them *silently*
   ([Step 2](#step-2--generate-the-corpus-and-the-one-rule-about-target-shape)).
3. **An adapter trained only with thinking behaves arbitrarily with thinking off** — not
   predictably worse, arbitrarily. This is the most useful measured finding here
   ([Step 6](#step-6--read-the-report-what-reproduces-and-what-does-not)).

> **Every number below was measured** on 2×H100 80GB with torch 2.12.1+cu130, transformers
> 5.14.1, Axolotl 0.18.0, peft 0.19.1 — across **three independent training runs plus a
> controlled attention A/B**, which is why some figures are given as a set or a range. Steps 4
> and 6 mark which reproduce and which do not, because that turned out to matter more than any
> single value: one benchmark arm spans 1 to 58 valid outputs out of 60. Where a measurement
> contradicted an earlier revision of this file, the measurement won and the old claim is called
> out so you can tell them apart.

**Time:** ~6 minutes of training (225 steps in 361-374 s), then **~80 minutes of benchmarking**
— the eval is 13× the train, and Step 5 says how to cut it.

---

## Step 0 — Environment

```bash
git clone https://github.com/ibm-granite-community/granite-fine-tuning.git
cd granite-fine-tuning/axolotl
python -m venv .venv && source .venv/bin/activate
pip install 'torch>=2.11,<=2.12.1' --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-dev.txt
pytest -q                                  # expect 90 passed, ~20s, no GPU
```

Every command in this tutorial runs from `axolotl/`. Two things are worth your attention even
though you have installed Axolotl before:

**Install torch first, and check the index rather than the version.** Axolotl 0.18.0 requires
`torch>=2.11.0,<=2.12.1`, and most wheel indices carry nothing in that window — `cu124` and
`rocm6.2` publish no torch ≥ 2.11 at all (ROCm 6.2 stops at 2.9.1), so both fail with
`Could not find a version that satisfies the requirement torch`, which reads like the pin is
impossible rather than like the index is wrong. `cu128` is a near-miss: it has 2.11.0 and
nothing newer. These lists move, so check the one you intend to use:

```bash
curl -s https://download.pytorch.org/whl/cu126/torch/ | grep -oE 'torch-2\.1[0-9.]+' \
  | sort -uV | tail
```

ROCm, XPU and CPU all work — nothing in this tutorial assumes NVIDIA, and Step 4 has the
no-quantization escape hatch if `bitsandbytes` is thin on your platform. **8 GB per GPU** is
enough for the shipped config: measured peak was 4.3-4.7 GiB allocated and 5.12 GiB reserved at
`sequence_len: 4096`, `micro_batch_size: 1`.

**Do not add your own `transformers`/`peft`/`accelerate` pins.** Axolotl pins the whole stack
with `==` (`transformers==5.14.1`, `peft==0.19.1`, `accelerate==1.13.0`, `datasets==4.8.4`,
`trl==1.8.0`, `bitsandbytes==0.49.1`). Adding a pin here does not narrow the resolution, it
breaks it. Axolotl itself is pinned to an exact release for a reason that matters in Step 3:
this project depends on *how* `axolotl.prompt_strategies.chat_template` locates trainable
spans, which is an implementation detail rather than a public API.

The 90 tests need no GPU and no Axolotl, and download only the tokenizer. They are not
decoration — they pin the loss-mask invariants and the train/serve prompt equality, the two
things whose breakage produces a *silently* worse fine-tune rather than an error.

---

## Step 1 — Read the config: the five lines that are not boilerplate

[`configs/granite42_3b_qlora_triage.yaml`](configs/granite42_3b_qlora_triage.yaml) is ordinary
Axolotl apart from the five lines in the table above. The reasoning for each is inline in the
file; here is what to notice about the rest:

| Setting | Value | Why |
| --- | --- | --- |
| `lora_r: 32`, `lora_alpha: 64` | r32/α64 | α = 2r, conventional starting ratio |
| `sequence_len: 4096` | 4096 | Step 3 measures a real example at 749 tokens — ample headroom |
| `micro_batch_size: 1` × `gradient_accumulation_steps: 8` | effective batch 8 | 225 optimizer steps at 600 examples × 3 epochs |
| `train_on_inputs: false` | outputs only | Masks system and user turns — **not** anything inside the assistant turn |
| `sample_packing: false` | off | Supported (sdpa, eager, flash-attn-2 and flex all isolate packed samples in 0.18.0), but it changes what a step means |
| `bf16: true` | bf16 | Granite ships in bf16; this is also the 4-bit compute dtype |

Two absences are deliberate. There is **no `quantization_type` or `double_quantization`** —
Axolotl builds the `BitsAndBytesConfig` itself on the `adapter: qlora` path with nf4, double
quantization, and bf16 compute taken from the `bf16` flag; reach for `bnb_config_kwargs` only
to deviate. And there is **no dataset registry** — the path and strategy are the wiring:

```yaml
datasets:
  - path: data/med_triage_train.jsonl
    ds_type: json
    type: chat_template
    field_messages: messages
```

`train_on_inputs: false` is worth one more sentence, because it is the line most likely to give
you false confidence. It masks the system and user turns. It does **not** mask anything *inside*
the assistant turn — so the reasoning is trained because it is in the target text, not because
any flag put it there. Axolotl will not invent reasoning for you, and Step 3 is how you confirm
it landed in the loss.

You do not need to register anything in-process. There is no template module, no custom prompt
strategy, and no plugin — which is the good news about Granite 4.2 under Axolotl and the reason
`axolotl train` works unmodified.

---

## Step 2 — Generate the corpus, and the one rule about target shape

The tutorial uses a generated SFT dataset. Generate this first. 

```bash
python -m src.triage.build_dataset --n-train 600 --n-val 60 --n-eval 90
```

```
source=synthetic
train=600  val=60  eval=90
train class balance: {'CRITICAL_EMERGENCY': 200, 'ROUTINE_VISIT': 200, 'URGENT_CARE': 200}
wrote -> .../data
```

| File | Purpose |
| --- | --- |
| `med_triage_train.jsonl` | Training split, one `{"messages": [...]}` per line |
| `med_triage_val.jsonl` | Validation split (`test_datasets`, eval loss during training) |
| `med_triage_eval.jsonl` | Held-out vignettes **with gold labels**, for Step 5 |
| `system_prompt.txt` | The system prompt, for reference |

The system prompt is the first **message**, not a sibling column. Axolotl would happily lift a
separate `system` field into a turn, but an explicit system message is what Granite's own
template consumes at inference, and keeping the two identical removes a class of train/serve
drift.

### The rule: which of the two reasoning routes you are on

Axolotl 0.18.0 has first-class support for reasoning models, so there are two ways to get a
think block into the loss — and **they do not produce the same target text:**

| Route | Rendered assistant turn |
| --- | --- |
| Think tags inside `content` — what this project does | `<think>\n{r}\n</think>\n\n{answer}` |
| Separate `reasoning_content` (`field_thinking`) | `<think>\n{r}\n</think>\n{answer}` |

One newline after `</think>` versus two. Either is self-consistent; pick one and make your
inference-side parsing match. What breaks is building half a corpus each way, or training on one
and post-processing with the other — and note that **`split_thinking: true` makes that switch
silently**, moving think-tagged content out of `content` into `reasoning_content` while the data
on disk looks unchanged. This project keeps the tags in `content` and pins the two-newline form
in `ax_template.THOUGHT_WORDS`, which is why Step 3 prints `thought words` as one of its lines.
[TIPS §4](GRANITE-4.2-AXOLOTL-TIPS.md#4-getting-reasoning-into-the-loss) has the full comparison.

### Why the corpus is synthetic, and what that costs the numbers

The default source is **label-first**: the generator picks a disposition and a clinical pattern,
then renders a vignette *from* it, so the gold label is correct by construction — which is what
makes the accuracy column in Step 6 mean anything. 15 patterns across 8 body systems,
deterministic under `--seed`. Every generated target is validated against the same Pydantic
schema used to grade the model, so the corpus cannot contain a target the evaluator would
reject.

The cost is that this measures **in-distribution schema compliance, not clinical skill**. The
eval split comes from the same engine as the training split. Step 4's near-zero eval loss and
Step 6's 100% accuracy are both consequences of that, and neither is evidence about triage.

> **On real data.** `python -m src.triage.build_dataset --source medqa` reads genuine
> USMLE-style vignettes from `GBaker/MedQA-USMLE-4-options` (CC-BY-4.0), but **its triage labels
> are keyword-derived weak supervision, not ground truth** — MedQA carries no triage
> annotations, so the rule in `weak_label_medqa` is wrong on a meaningful fraction of cases. Use
> it to exercise plumbing or as a noisy pre-training stage; do not report its accuracy.
> PubMedQA is deliberately not wired in: it is yes/no/maybe QA over abstracts, with no patient
> in it to triage. No permissive corpus supplies this four-field schema off the shelf.

Look at one record before moving on — it is the clearest statement of the task:

```bash
python -c "import json; print(json.loads(open('data/med_triage_train.jsonl').readline())['messages'][2]['content'])"
```

---

## Step 3 — Prove the loss mask before you spend a GPU

Axolotl has the command:

```bash
axolotl preprocess configs/granite42_3b_qlora_triage.yaml --debug
```

That tokenizes through the real prompt strategy and prints every token with its label,
colourised. It is authoritative because it runs the code the trainer will, and it warms
`dataset_prepared_path` so Step 4 starts faster. On Granite 4.2 specifically, check four things:

1. Every system and user token labelled `-100`.
2. The prefilled `<think>` **masked** — it comes from the prompt at inference, so the model
   never emits it and must not be trained to.
3. The reasoning body and the closing `</think>` **trained**. That is the fine-tune.
4. `<|im_end|>` **trained**, or the adapter never learns to stop.

Reading colourised token dumps is work, so this project also ships the same four points as a
summary that runs on a laptop with no Axolotl installed — which is what makes it usable in CI:

```bash
python -m src.triage.train --preflight
```

```
mask computed by     : axolotl (authoritative)
axolotl version      : 0.18.0
chat_template        : tokenizer_default
thought words        : ('<think>\n', '\n</think>\n\n')
total tokens         : 749 (sequence_len=4096)
trained tokens       : 291
reasoning in loss    : True
prefilled <think> masked : True
eos in loss          : True
```

The three booleans are points 2-4. Point 1 is the **MASKED PREFIX** section printed above them:
it should hold the whole system and user turns and end with `<|im_start|>assistant\n<think>`,
with the **TRAINED SPAN** beginning at the reasoning.

Watch the first line. `axolotl (authoritative)` means it called the real strategy;
`local port of axolotl find_turn` means Axolotl was not importable and you are reading
`ax_template.compute_labels`, a reimplementation written against the 0.18.0 source — fine as a
preview, but **believe `axolotl preprocess --debug` if they ever disagree.**

> With Axolotl 0.18.0 importable, every number is
> byte-for-byte identical to the CPU-only port: 749 total tokens, 291 trained, all three
> booleans `True`. `axolotl preprocess --debug` independently confirms the labelling. So the
> port is faithful for the single-turn case — but re-run the cross-check after an Axolotl
> upgrade, because `find_turn` is an implementation detail and the agreement is a fact about
> 0.18.0 rather than a guarantee.

### Why this needs proving rather than assuming

Under `tokenizer_default` the *template* is not the problem: Axolotl uses Granite's own Jinja
template, so the training text is byte-identical to the inference render. What the prefilled tag
affects is the **mask**.

Axolotl finds where an assistant turn starts by rendering the conversation twice — once for
real, once with the content replaced by `[[dummy_message]]` — and diffing. Granite's template
prepends `<think></think>` to assistant content that has neither think tag, and
`[[dummy_message]]` has neither:

```
probe : <|im_start|>assistant\n<think></think>[[dummy_message]]<|im_end|>\n
real  : <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>\n
```

The shared prefix ends right after `<think>`, so the opening tag is masked (right — it comes
from the prompt) and everything from the reasoning through `</think>` and the payload is trained
(right — that is the fine-tune). **Nobody configured this.** It falls out of two upstream
behaviours happening to agree, which is precisely why you print it rather than assume it: an
Axolotl or checkpoint upgrade can move either side.

One detail so you do not chase it later: the span starts on the `\n` *after* `<think>`, not
after `<think>\n`, because that newline is the first differing token. It is prefilled at
inference too, so the extra supervision is never exercised — but it is why `trained tokens` is
one higher than a hand count.

> **The trap is the tempting alternative.** Granite 4.2 *is* ChatML, so `chat_template: chatml`
> looks like the precise choice, and on single-turn data it even produces identical training
> text. Two things then go wrong. Axolotl's bare chatml template injects nothing into the probe
> render, so the prefilled `<think>` ends up **inside** the loss span. And Axolotl writes
> whichever template you select into the `tokenizer_config.json` saved next to your adapter — so
> serving from `output_dir` would use a template that no longer prefills `<think>` and no longer
> honours `enable_thinking`. `pytest -q` asserts both failures, so you can see them rather than
> take my word for it. [TIPS §3.1](GRANITE-4.2-AXOLOTL-TIPS.md#31-trap-a--chat_template-chatml-verified).

You can also check the config without rendering anything:

```bash
python -m src.triage.train --dry-run
```

That validates against the mistakes Axolotl itself accepts in silence: `chat_template` other
than `tokenizer_default`, `train_on_inputs: true`, `adapter: lora` alongside `load_in_4bit`
(which makes the 4-bit flag a no-op), `train_on_eos: none`, `roles_to_train` without
`assistant`, and `test_datasets` together with a non-zero `val_set_size`.

---

## Step 4 — Train

```bash
axolotl train configs/granite42_3b_qlora_triage.yaml
```

First run downloads ~6 GB of base weights. The adapter lands in
`outputs/granite42-3b-qlora-triage/`.

**What a healthy run looks like** (four 2×H100 runs, effective batch 8, 225 steps — three on
SDPA, one on the shipped `eager`; ranges span all four):

| | | reproducible? |
| --- | --- | --- |
| Trainable params | `62,259,200 || all params: 3,721,996,800 || trainable%: 1.6727` | exactly |
| `train_runtime` | 361-374 s (~1.5-1.6 s/step, 0.61-0.62 steps/s) | ±2% |
| Peak memory / GPU | 4.7 GiB allocated, **~5.1 GiB reserved** | reserved yes, live peak no |
| Throughput | ~650-750 trainable tokens/s/GPU | ±10% |
| `eval_loss` | 2.133 before training → ~1e-05 after | order of magnitude only |
| `train_loss` | 0.052 | to 2 s.f. |
| Adapter on disk | 249 MB (fp32) | exactly |

The first column is what to compare against; the third is how hard. The structural figures —
parameter counts, the 5.12 GiB the allocator reserves, the adapter's size — are identical run to
run, so a mismatch there means a real difference in what you configured. The loss and timing
figures are not, so do not chase a 4% gap in `train_runtime` or an `eval_loss` landing at
1.5e-05 instead of 1.1e-05.

The memory row is the **per-step** peak. Axolotl logs memory twice under the same key names, and
its end-of-run summary reports a lower `max_allocated` (~3.5 GiB) than the per-step lines it
printed along the way. Compare like with like or you will chase a GiB that was never missing.

**Check `grad_norm`, not just the loss.** A final `train_loss` is an average, so a run with NaN
steps mixed in still reports a plausible number — the NaN steps contribute nothing and drag the
mean *down*. Count them:

```bash
grep -ci "grad_norm.*: *nan" train.log     # expect 0
```

These runs had **0 NaN steps out of 225**, `grad_norm` between 0.027 and 0.65 throughout. The
default reentrant `gradient_checkpointing: true` was fine.

> **Why the config names an attention kernel, and what happens if yours does not.** Delete
> `attn_implementation: eager` and the kernel becomes whatever your `transformers` defaults to
> — today SDPA. That is not a neutral outcome, it is an inherited one, and under Axolotl it is
> also an *unobservable* one: Axolotl prints its resolved config through
> `model_dump(exclude_none=True)`, so a key nobody set is dropped rather than shown as null, and
> Axolotl logs no attention banner of its own. So on a config that names no kernel, this returns
> nothing at all:
>
> ```bash
> grep -o '"attn_implementation": "[^"]*"' train.log
> ```
>
> **Empty output would be the finding, not a failed grep.** It means no layer of your stack
> recorded a choice, and no artefact of the run says which backward pass computed its gradients.
> With the line present, that grep prints `"attn_implementation": "eager"`.
>
> The reason to care: **SDPA's backward pass produces `nan` gradients for this checkpoint on
> `transformers` ≤ 5.6.0, silently** — `loss: 0`, `grad_norm: nan`, a normal-looking adapter,
> exit 0. Axolotl 0.18.0 pins `transformers==5.14.1`, above that band, which is why the runs
> above trained cleanly on SDPA. So "SDPA is fine" is a fact about *this pinned stack*, not about
> the kernel; eager is the one value that cannot reach the failure whatever `transformers` you
> land on.
>
> **And eager is free, which was worth measuring rather than assuming.** A controlled A/B — same
> commit, corpus and seed, 2×H100, differing only in this key — came back eager **360.7 s**
> against SDPA **363.7 s** of `train_runtime`, 0.624 vs 0.619 steps/s, both with zero non-finite
> gradients over 225 steps. Eager was the *faster* arm, by less than the run-to-run spread (a
> third run on the inherited SDPA default took 369.8 s). An earlier revision of this tutorial
> predicted a throughput penalty for eager; the measurement is what corrected it. SDPA remains
> legitimate on the pinned stack — `--attn-implementation sdpa` — just not a safe default to bake
> in, and not a faster one either.
>
> `attn_implementation` is canonical in 0.18.0. The per-kernel booleans (`sdp_attention`,
> `eager_attention`, `flash_attention`) still work but are deprecated — each warns, is mapped,
> then stripped. Setting both forms raises. [TIPS §7.2](GRANITE-4.2-AXOLOTL-TIPS.md#72-trap-o--state-your-attention-kernel-or-inherit-an-invisible-one-verified).

> **Do not read that eval loss as the model getting good at triage.** `eval_ppl` reaches **1.0**
> and eval loss ~1e-05, which is not a well-fit model — it is a memorized one. The synthetic
> corpus renders reasoning *from* the label with fixed sentence templates (Step 2), so the target
> is near-deterministic given the vignette, and 3 epochs is ample to learn it verbatim. Fine for
> what this demonstrates — the schema and reasoning-format contract — but the loss curve carries
> no information about clinical correctness. Read Step 6, not the loss.

### Overrides you may want, with no file edit

Axolotl generates a CLI flag for every config key — 494 of them — in kebab-case
(`sequence_len` → `--sequence-len`), with booleans as a pair (`--load-in-4bit` /
`--no-load-in-4bit`):

```bash
CFG=configs/granite42_3b_qlora_triage.yaml

axolotl train $CFG --sequence-len 2048 --gradient-accumulation-steps 16 \
                   --optimizer adamw_bnb_8bit     # tighter memory
axolotl train $CFG --micro-batch-size 4 --gradient-accumulation-steps 2   # more headroom
axolotl train $CFG --num-epochs 1 --max-steps 20  # smoke test, not a useful adapter
axolotl train $CFG --adapter lora --no-load-in-4bit   # plain bf16 LoRA, ~2x memory
```

> `--no-load-in-4bit` alone would be rejected — `adapter: qlora` requires 4-bit and Axolotl
> raises `Require cfg.load_in_4bit to be True for qlora`. You have to change both, which is why
> the last line does. For accelerators without bf16, set `bf16: false` and `fp16: true` in the
> file rather than by flag: `bf16` takes a value rather than being a toggle pair, and it is a
> property of your hardware, not a per-run choice.

**Multiple GPUs — the one place this config does not port unchanged.** `axolotl train` already
launches through `accelerate`, so the command works as-is. But `world_size` multiplies into the
effective batch, so running this unchanged on N GPUs trains at effective batch `8N` with a
learning rate tuned for 8. Nothing warns you: the run succeeds, the loss falls, and you have
quietly trained a different recipe.

```bash
# 2 GPUs: 1 x 4 x 2 = 8.   8 GPUs: 1 x 1 x 8 = 8.
axolotl train configs/granite42_3b_qlora_triage.yaml --gradient-accumulation-steps 4
```

The 2-GPU form produced every measured number here. It gives 225 optimizer steps (600 ÷ 8 × 3)
— the same count the single-GPU default would, which is the point. If
`gradient_accumulation_steps` would drop below 1, lower `micro_batch_size` or accept a larger
effective batch and raise the learning rate to match.
[TIPS §7.1](GRANITE-4.2-AXOLOTL-TIPS.md#71-multi-gpu-world_size-multiplies-your-effective-batch-verified).

---

## Step 5 — Benchmark: four arms, and why the obvious scoring is wrong

```bash
python -m src.triage.evaluate \
  --adapter outputs/granite42-3b-qlora-triage \
  --eval-file data/med_triage_eval.jsonl \
  --max-samples 60
```

Four arms — `{base, tuned} × {thinking, nothink}` — into `outputs/benchmark/`: `report.md`,
`metrics.json`, and `generations.json` (every generation with its parse result — read this when a
number surprises you). Drop `--adapter` to benchmark the base alone; `--arms` runs a subset.

**Budget for this properly: it is the slow step.** The defaults took **~80 minutes** on one
H100, roughly 13× the training run — 240 greedy generations at batch size 1, and the two
thinking arms routinely produce hundreds of tokens each. For the shape of the result in a few
minutes:

```bash
python -m src.triage.evaluate --adapter outputs/granite42-3b-qlora-triage \
  --max-samples 15 --arms base/nothink,tuned/thinking
```

Evaluation goes through the **tokenizer's own** chat template, not an Axolotl one. Step 3 proved
they are the same object under `tokenizer_default`, and using the tokenizer keeps
`enable_thinking` and `reasoning_effort` working.

### The prefilled tag breaks the obvious scoring

With thinking enabled, a completion looks like this — note what is *missing*:

````
1. Salient findings: ...
2. System involved: ...
</think>

```json
{ ... }
```
````

There is **no opening `<think>`** — it was in the prompt. So this is wrong:

```python
re.search(r"<think>(.*?)</think>", completion)  # matches nothing, ever
```

That regex reports **0% reasoning presence on flawless output.** This repo splits on the closing
tag instead, and `test_naive_regex_would_have_scored_zero` exists purely to stop the bug creeping
back. If you take one thing from this tutorial into your own harness, take this.

The suppressed arm has the mirror-image subtlety: its prompt ends `<think></think>`, already
closed, so a completion with **no** `</think>` is *correct*, not truncated. Score it like the
thinking arm and it looks 100% truncated. The harness passes `think_prefilled=False` there.

Two methodology choices, both so the latency numbers mean something: both `base` arms run on the
**same** quantized weights via `PeftModel.disable_adapter()` rather than loading twice, so the
delta reflects the thinking budget and not allocator state; and greedy decoding at batch size 1
with one warmup generation discarded, since the first generation on most accelerators pays for
kernel autotuning.

---

## Step 6 — Read the report: what reproduces and what does not

```bash
cat outputs/benchmark/report.md
```

| Column | Meaning |
| --- | --- |
| `JSON validity` | Passed strict Pydantic validation |
| `+repair` | Validity after cosmetic fixes (trailing commas, smart quotes) — opt-in, so the headline measures the model rather than our regexes |
| `reasoning present` | Properly closed, non-empty think block |
| `mean think chars` / `tokens` | Reasoning depth — both, since only tokens map to cost |
| `tok/s`, `mean latency` | Throughput and per-sample wall time |
| `triage acc` | Predicted `triage_level` matched gold |

**`triage acc` counts an unparseable output as wrong**, not as excluded — the denominator is
every gold-labelled sample. So accuracy can never exceed `JSON validity`, and the two being
*equal* means every payload the model emitted was correct. Read them together: 20% validity caps
accuracy at 20%, and the gap is "of what it emitted, how much was right."

### The measured result

Three independent runs, because any one alone would mislead you. All 60 eval samples, greedy,
640 max new tokens, one shared 4-bit base, same `--seed 17` corpus, same hyperparameters; runs A
and B trained on SDPA, run C on the shipped `eager`. Where they disagree, all three are given, A
first.

| arm | n | JSON validity | reasoning present | mean think chars | mean think tokens | tok/s | mean latency | triage acc |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| `base/thinking` | 60 | 3.3% / **0.0%** / 1.7% | 0.0% | 0 | - | 19.8 / 20.0 / 20.5 | 32.31s / 31.98s / 31.29s | 3.3% / 0.0% / 1.7% |
| `base/nothink` | 60 | 100.0% | 0.0% | 0 | - | 20.4 / 20.3 / 21.1 | 3.69s / 3.77s / 3.60s | **61.7%** |
| `tuned/thinking` | 60 | **100.0%** | **100.0%** | **833** | **205** | 12.5 / 11.6 / 12.9 | 22.39s / 24.06s / 21.61s | **100.0%** |
| `tuned/nothink` | 60 | 70.0% / **1.7%** / **96.7%** | 0.0% | 0 | - | 12.4 / 11.9 / 12.9 | 21.01s / 17.43s / **5.98s** | 70.0% / 1.7% / 96.7% |

Failure modes, strict parse:

```
                 run A                          run B                          run C
base/thinking  : {'NO_JSON_OBJECT': 56,         {'NO_JSON_OBJECT': 59,         {'NO_JSON_OBJECT': 57,
                  'OK': 2,                       'JSON_DECODE_ERROR': 1}        'JSON_DECODE_ERROR': 2,
                  'JSON_DECODE_ERROR': 1,                                       'OK': 1}
                  'SCHEMA_VIOLATION': 1}
base/nothink   : {'OK': 60}                     {'OK': 60}                     {'OK': 60}
tuned/thinking : {'OK': 60}                     {'OK': 60}                     {'OK': 60}
tuned/nothink  : {'NO_JSON_OBJECT': 18,         {'NO_JSON_OBJECT': 59,         {'NO_JSON_OBJECT': 2,
                  'OK': 42}                      'OK': 1}                       'OK': 58}
```

`+repair` was identical to `JSON validity` in all four arms of all three runs — no output was
merely cosmetically broken, so the repair path never mattered here.

#### Which numbers are stable, and why that is the most useful thing in the table

Look at what did *not* move. `tuned/thinking` came back 100/100/100 all three times, at **833
mean think characters and 205 mean think tokens** — the same figures to the digit.
`base/nothink` returned 100.0% validity and **61.7%** triage accuracy in all three. Those are the
two arms the model is *in distribution* for: the adapter doing what it was trained to do, and the
base model answering immediately as it prefers to.

Now look at what moved. `tuned/nothink` parsed **42 of 60, then 1 of 60, then 58 of 60** — a
95-point spread under greedy decoding at batch size 1, across three runs of the same recipe on
the same corpus. So it is not sampling noise, and not a scoring change either, since the other
three arms reproduced exactly. It is the adapter's off-distribution behaviour, which tiny
differences in the final weights are free to reorganise completely. The training runs differed
only in the last digits of a near-zero eval loss.

**The mean-latency column tells you which way each run fell, and the mechanism is the same every
time.** With the think block already closed by the prompt, the adapter is off the shape it was
trained on. In run B it rambled to the 640-token cap — 17.43s, one payload in sixty. In run C it
answered almost immediately — 5.98s, fifty-eight payloads, faster even than run A. The mechanism
is stable; the outcome is a coin toss.

**So do not read a single figure for that arm as a measurement, and do not read a direction
either.** Earlier revisions of this tutorial said the arm "regresses to 70%", then that it sat
between "badly degraded and totally broken" — both were descriptions of the draws available at
the time. Run C at 96.7% validity and 96.7% accuracy is *better* than the untuned base's 61.7%,
which the previous wording ruled out. The honest statement is the strongest one: suppressing
thinking on an adapter trained only with thinking is **unpredictable in both directions**, and
where it lands is not something this recipe controls.

The lesson transfers past this tutorial: **in a multi-arm benchmark, the arms that probe
off-distribution behaviour are the ones whose numbers will not reproduce.** Report them as a
range or a direction, quote the in-distribution arms as figures, and never tune a decision on a
single off-distribution run.

#### What the table says once you read it that way

1. **`base/thinking` fails almost completely, and not for the reason you would guess.** It is not
   schema drift — 56, then 59, then 57 of 60 are `NO_JSON_OBJECT`. Given the thinking prompt, the
   base model reasons until it hits the 640-token cap and never emits the closing `</think>`, so
   no payload is ever reached. Its ~32s mean latency against ~3.7s is the same fact: it generates
   the full budget every time. Raising `--max-new-tokens` would change the number, so read it as
   "the untuned model does not budget its reasoning", not "cannot format JSON". The 3.3% / 0.0% /
   1.7% spread is one or two samples that happened to finish in time — a boundary effect, not a
   finding.
2. **`base/nothink` is already 100% valid.** With thinking suppressed, the untuned model
   satisfies the schema on every sample, in all three runs. So what the adapter buys is *not* the
   JSON contract in isolation — the base model can do that when it is not reasoning. What it buys
   is **61.7% → 100% triage accuracy**, reproducibly, and the ability to reason without that
   reasoning destroying the output format.
3. **`tuned/nothink` is a lottery, not a regression.** Trained exclusively on targets containing a
   full think block, the adapter is off-distribution when thinking is suppressed, and what it does
   there does not reproduce. Two runs landed far below the untuned base (1 and 42 payloads of 60);
   a third landed far above it (58 of 60, 96.7% accuracy against the base's 61.7%). **Fine-tuning
   on reasoning traces makes the no-think path untrustworthy, not reliably bad.** That is the more
   awkward finding, because you cannot budget for it: if you need both modes, train on both, and
   if you are tempted to ship with thinking off on the strength of one good measurement, take
   another one first.
4. **The adapter costs throughput**: ~12 vs ~20 tok/s, roughly 60% of base speed, from the
   un-merged LoRA in the forward path. `axolotl merge-lora --dequant` recovers most of it if you
   are serving.

And the "Cost of thinking" section inverts between the two variants, which is the point of the
four-arm design:

| | run A | run B | run C |
| --- | --- | --- | --- |
| **base** | 8.76× latency, **−96.7 points** validity | 8.48× latency, **−100.0 points** | 8.69× latency, **−98.3 points** |
| **tuned** | 1.07× latency, **+30.0 points** validity | 1.38× latency, **+98.3 points** | **3.61×** latency, **+3.3 points** |

**Read the signs, not the magnitudes.** For the base model, reasoning is catastrophic in every
run — around 8.5-8.8× the latency to lose essentially all validity, because it reasons past the
cap. For the adapter, reasoning always helps, but by anywhere from 3 to 98 points and at anywhere
from 1.07× to 3.61× the cost. Both adapter columns are computed against `tuned/nothink`, the one
arm that does not reproduce, so both inherit its instability: in run C that arm answered promptly
and well, which simultaneously shrank the validity gain and inflated the apparent price of
thinking. An earlier revision called reasoning "cheap and strictly better" for the adapter on the
strength of run A's 1.07×; only the *better* part survived a third run.

> **Caveat, and it matters.** 100% on all three metrics is a *format* result on a synthetic corpus
> whose labels are correct by construction and whose vignettes come from 15 templates. The eval
> split is generated by the same engine as the training split, so this measures in-distribution
> schema compliance, not clinical skill or generalization. The 100% triage accuracy in particular
> says the adapter memorized the label-to-pattern mapping — which the near-zero eval loss in Step
> 4 already told you. Do not quote these numbers as evidence the model triages well.

---

## Adapting it

- **Your own schema:** edit `TriageAssessment` in `src/triage/schema.py`. The tests and the data
  engine both validate against it, so a mismatch fails fast.
- **Your own data:** JSONL shaped like `data/med_triage_train.jsonl`. The one rule that matters is
  Step 2's: the assistant turn must be `<think>\n{reasoning}\n</think>\n\n{answer}`, or you switch
  wholesale to `reasoning_content` and its one-newline target.
- **A non-reasoning variant:** keep `<think>` out of your targets. Granite's template then prepends
  `<think></think>` itself, and because the probe render does the same, that empty block falls
  outside the trained span — so the model is not taught to produce it. Verify with
  `axolotl preprocess --debug` rather than assuming.
- **Multi-turn data:** Granite's template defaults `truncate_history_thinking: true`, which strips
  CoT from turns before the last user message. Override with
  `chat_template_kwargs: {truncate_history_thinking: false}` if you want it kept — then re-run
  Step 3, because `find_turn` diffs whole-conversation renders and earlier turns shift later
  boundaries. [TIPS §3.3](GRANITE-4.2-AXOLOTL-TIPS.md#33-multi-turn-truncate_history_thinking-verified-in-the-template-guidance-in-use).
- **Tool calling:** works with no custom formatter, because Granite's own template renders `tools`
  and `tool_calls` in Granite's native XML-ish format.
  [TIPS §6](GRANITE-4.2-AXOLOTL-TIPS.md#6-tool-calling-works--because-you-are-using-granites-own-template-verified).
- **Serving:** use the tokenizer's own chat template. Under `tokenizer_default` that is what gets
  saved beside the adapter, so `output_dir` is safe to serve from directly. If throughput matters,
  `axolotl merge-lora --dequant` folds the adapter into bf16 base weights.
- **Both thinking modes:** if you will serve with thinking off, train for it. Mix empty-think
  targets into the corpus in whatever ratio matches your serving mix, and keep both arms in the
  benchmark so a regression in the mode you do not test cannot hide. Measure that arm on your own
  adapter rather than assuming a figure, and more than once — it is the one that does not carry
  between runs, in either direction.

The whole sequence is also wrapped, if you want it unattended after reading it once:

```bash
python run_pipeline.py                      # data -> train -> benchmark
python run_pipeline.py --stages data,eval   # skip training
python run_pipeline.py --preflight-only     # Steps 2-3 only, no GPU
```

---

## Troubleshooting

| Symptom | Step | Cause and fix |
| --- | --- | --- |
| `Could not find a version that satisfies the requirement torch` | 0 | Your torch is outside `>=2.11,<=2.12.1`, or your wheel index carries nothing in that window. |
| Resolver conflict on `transformers`/`peft`/`accelerate` | 0 | You added your own pin. Remove it; Axolotl pins them with `==`. |
| Preflight says `mask computed by : local port` | 3 | Axolotl not importable. Fine for a preview; cross-check with `axolotl preprocess --debug`. |
| Preflight says `reasoning in loss : False` | 3 | Targets lack the `<think>…</think>` block, or the template stopped prepending `<think></think>` to the probe. Don't train; see TIPS §3.2. |
| Preflight warns `<think>` is in the loss span | 3 | `chat_template` is not `tokenizer_default`. |
| Preflight warns `<\|im_end\|>` is not trained | 3 | `train_on_eos` on the dataset entry. |
| `Last turn is not trainable` warning | 4 | `roles_to_train` omits `assistant`. |
| `Require cfg.load_in_4bit to be True for qlora` | 4 | Set `load_in_4bit: true`, or switch to `adapter: lora` as well. |
| Out of memory | 4 | Lower `sequence_len`, raise `gradient_accumulation_steps`, try `--optimizer adamw_bnb_8bit`, keep 4-bit on. |
| bf16 unsupported | 4 | Set `bf16: false` and `fp16: true` in the config. |
| 4-bit unavailable on your platform | 4 | `axolotl train … --adapter lora --no-load-in-4bit`. |
| Loss looks great but the adapter is broken | 4 | A final `train_loss` averages NaN steps in as zeros. Run `grep -ci "grad_norm.*: *nan" train.log`; expect 0. |
| More GPUs, same config, different results | 4 | Effective batch is `micro × accum × world_size`. Scale `gradient_accumulation_steps` down by the GPU count. |
| Reasoning presence reads 0% | 5 | A naive `<think>.*?</think>` regex somewhere. See Step 5. |
| Adapter seems to do nothing | 5 | Train/eval prompt mismatch. `pytest -q` covers this — run it. |
| Served model stops prefilling `<think>` | 5 | You trained with `chat_template: chatml`, which overwrote the saved template. |
| `base/thinking` scores near 0% validity | 6 | Not schema drift — it reasons past `--max-new-tokens` and never closes `</think>`, so there is no payload. Raise the cap to confirm. |
| Adapter behaves oddly with `enable_thinking=False` | 6 | Off-distribution: every target had a think block, so answering immediately is a shape it never saw. Measured at 70%, 1.7% and 96.7% validity across three runs of the same recipe — worse than base twice, better once. Do not treat any single reading as the expected result. Train both modes. |

---

## Scope

A demonstration of a fine-tuning and evaluation pipeline. **Not a medical device, not clinically
validated, not fit for patient care.** The synthetic vignettes are schematic teaching cases, and
these metrics measure **format compliance**, not clinical correctness.
