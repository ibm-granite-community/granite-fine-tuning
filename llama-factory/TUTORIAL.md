# Fine-tuning Granite 4.2 with LLaMA Factory

For people who already use LLaMA Factory. Everything here is `llamafactory-cli` with a
Granite-specific config; the only code is a 20-line chat template and three small
scripts that fill gaps LLaMA Factory has no command for.

If you want the whole Granite-specific delta in one screen, it is this:

| | |
| --- | --- |
| Chat template | No stock template matches. Register one — [Step 2](#step-2--register-the-chat-template) |
| `transformers` | `>=4.57.1,<=5.6.0`. Both bounds bite — [Step 1](#step-1--install) |
| Attention | `flash_attn: disabled`. Leaving it unset is an active choice of a broken path — [Step 5](#step-5--train) |
| Reasoning data | Targets carry `<think>…</think>` themselves — [Step 3](#step-3--build-the-corpus) |
| Thinking off | A thinking-on adapter can be *worse* than the base model there — [Step 7](#step-7--read-the-numbers) |

Everything else — LoRA geometry, quantization, batch accumulation, multi-GPU — is
ordinary LLaMA Factory practice and this document does not belabour it.

The worked example fine-tunes
[`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b)
(Apache-2.0) with 4-bit QLoRA to read a patient presentation and answer in two parts:
numbered reasoning in Granite's native `<think>` tags, then a schema-validated JSON
payload.

```
vignette ──▶ <think> 4 numbered reasoning steps </think> ──▶ ```json {4-key payload} ```
```

**Time:** ~20 minutes of setup, 20-60 minutes of training on one modern accelerator, and
another 30-60 for all four generation arms — the two thinking arms dominate, since
`predict_with_generate` decodes one sample at a time.

**What it costs to skip the reading:** the two ways of pointing LLaMA Factory at
Granite 4.2 that look right both produce a trained adapter, a plausible loss curve and
exit code 0. Steps 2 and 4 are the ones worth your attention.

---

## Step 0 — Requirements

| | |
| --- | --- |
| Python | 3.11+ (LLaMA Factory v0.9.5 sets `requires-python >= 3.11`) |
| Accelerator | One GPU, ≥12 GB for the 4-bit config. [Step 5](#if-4-bit-is-unavailable-on-your-platform) covers dropping quantization |
| Disk | ~15 GB (base weights ~6 GB plus the environment) |
| Network | Hugging Face Hub, for weights and tokenizer |

Nothing here assumes NVIDIA. Steps 1 and 5 give the CUDA / ROCm / XPU / CPU variants.

---

## Step 1 — Install

```bash
git clone https://github.com/ibm-granite-community/granite-fine-tuning.git
cd granite-fine-tuning/llama-factory
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
```

Install torch from your vendor's index **first**. If you let LLaMA Factory pull it in
as a transitive dependency you generally get a build that does not match your hardware.

| Platform | Command |
| --- | --- |
| NVIDIA (CUDA 12.4) | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| AMD (ROCm 6.2) | `pip install torch --index-url https://download.pytorch.org/whl/rocm6.2` |
| Intel GPU (XPU) | `pip install torch --index-url https://download.pytorch.org/whl/xpu` |
| CPU only | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |

Then the project:

```bash
pip install -r requirements-dev.txt
```

Three constraints in `requirements.txt` are worth knowing, because each announces
itself with an error that does not name the real cause:

- **`transformers>=4.57.1,<=5.6.0`.** Granite 4.2's `config.json` uses the
  `rope_parameters` and `dtype` keys, which need 4.57.1. LLaMA Factory 0.9.5 tops out
  at 5.6.0, and going past it fails at the first import with
  `ModuleNotFoundError: Could not import module 'PreTrainedModel'`.
- **`bitsandbytes` listed explicitly.** v0.9.5 declares no optional-dependency extras,
  so `pip install llamafactory[bitsandbytes]` silently installs nothing and you find
  out at model load.
- **`jieba`, `nltk`, `rouge-chinese`.** Same reason. LLaMA Factory attaches its
  BLEU/ROUGE metric unconditionally when `predict_with_generate` is set, so without
  these the generation runs in [Step 6](#step-6--generate) die during argument
  validation with `No package metadata was found for ... 'jieba'`.

`peft`, `accelerate`, `datasets` and `trl` are deliberately left to LLaMA Factory's own
resolver; a second set of pins here would fight it.

```bash
python -c "import llamafactory, transformers; print(llamafactory.__version__, transformers.__version__)"
# 0.9.5 5.6.0
```

---

## Step 2 — Register the chat template

**This is the step that matters.** Granite 4.2 speaks ChatML and *prefills the opening
think tag*: its generation prompt ends `<|im_start|>assistant\n<think>\n`, and the model
emits reasoning, then `</think>`, then the answer — it never emits `<think>` itself.

No stock LLaMA Factory template matches, and both obvious choices fail silently:

| Choice | What happens |
| --- | --- |
| `template: granite4` (or `granite3`) | Emits Granite **3.x** role markup. `<|start_of_role|>` is not in this vocabulary — it tokenizes as 9 BPE pieces. Training runs fine and teaches the model control-token noise. |
| omit `template` | LLaMA Factory derives one by slicing rendered strings. The prefilled tag makes the slice land mid-tag, producing the assistant slot `'/think>{{content}}<\|im_end\|>\n'`. And since `<think>` is no longer in that slot, it selects plain `Template` — so `enable_thinking` and `preserve_thinking` are **parsed and ignored**, and your reasoning may never enter the loss. |

So register a correct one. `template/granite42.py` is the whole thing — ChatML slots,
`template_class=ReasoningTemplate`, and `thought_words=("<think>", "</think>")`.

LLaMA Factory resolves `template:` against a dict populated at import time of
`llamafactory/data/template.py`, and there is no config key, entry point or env var
that loads a user template. So the registration has to live inside the package:

```bash
python tools/register_template.py
```

That copies the template into LLaMA Factory and appends four lines to `template.py`
that call it. From here every `llamafactory-cli` subcommand resolves
`template: granite42`, worker processes of a multi-GPU run included.

**Re-run it after every LLaMA Factory reinstall or upgrade**, which overwrites both
files. It is idempotent, so re-running costs nothing:

```bash
python tools/register_template.py --check      # exits 1 if absent or wrong
python tools/register_template.py --uninstall  # reverse it
```

### Prove it matches before you spend anything

```bash
python tools/check_template.py
```

No GPU, no model weights — the tokenizer only. It exits nonzero on any byte
difference:

```
vocabulary
  ok  <|im_start|> = 100256
  ok  <think> = 100274
  ok  <|start_of_role|> absent (9 BPE pieces)
  ok  eos_token is <|im_end|> (no replace_eos needed)

thinking enabled
  ok  training text == tokenizer's own render
  ok  generation prompt is a prefix of the training text
  ok  reasoning falls inside the loss-bearing span

thinking suppressed
  ok  generation prompt
  ok  the empty block is in the prompt, not the loss-bearing span

auto-parse (why this template exists)
  ok  auto-parse still yields Template with assistant slot '/think>{{content}}<|im_end|>\n'
```

The last block is a tripwire: if LLaMA Factory ever derives a `ReasoningTemplate` for
this checkpoint, the custom template is no longer needed and the script says so.

### Why `thought_words` are unpadded

LLaMA Factory joins the pair to build the empty reasoning block it injects when
thinking is suppressed. Unpadded gives `<think></think>`, which is byte-exact with
Granite's own suppressed prompt. The conventional `("<think>\n", "\n</think>\n\n")`
gives `<think>\n\n</think>\n\n` — a marker no served Granite model ever sees.

The thinking-**on** path is identical either way, because a target that already carries
both tags is used verbatim. The difference only shows up if you train a thinking-off
variant, which is exactly the advice in [Step 7](#step-7--read-the-numbers) — and with
the padded pair you would train a sequence that never occurs in production.

---

## Step 3 — Build the corpus

The corpus for training and benchmark is generated synthetically. 

```bash
python -m src.triage.build_dataset --n-train 600 --n-val 60 --n-eval 90
```

```
source=synthetic
train=600  val=60  eval=90
train class balance: {'CRITICAL_EMERGENCY': 200, 'ROUTINE_VISIT': 200, 'URGENT_CARE': 200}
```

Writes ShareGPT splits plus the `dataset_info.json` LLaMA Factory reads. The held-out
split is registered like the other two, because [Step 6](#step-6--generate) generates
through `do_predict`, which reads an `eval_dataset`.

```json
{
  "med_triage_train": {
    "file_name": "med_triage_train.json",
    "formatting": "sharegpt",
    "columns": { "messages": "conversations", "system": "system" },
    "tags": { "role_tag": "from", "content_tag": "value",
              "user_tag": "human", "assistant_tag": "gpt", "system_tag": "system" }
  }
}
```

**The one data rule for a reasoning fine-tune:** the assistant turn must be
`<think>\n{reasoning}\n</think>\n\n{answer}`. Those tags are the template's
`thought_words`. LLaMA Factory will not invent reasoning for you — the reasoning is
trained because it is in your data, and `enable_thinking: true` is what keeps it inside
the loss-bearing span rather than stripping it.

Have a look at one target; it explains the task faster than prose:

```bash
python -c "import json; print(json.load(open('data/med_triage_train.json'))[0]['conversations'][1]['value'])"
```

> **On the corpus itself.** It is synthetic and label-first: the generator picks a
> disposition, then renders a vignette from it across 15 clinical patterns, so the
> label is correct by construction and deterministic under `--seed`. That is what makes
> the accuracy column in Step 7 mean anything — and also why it does not mean much.
> `--source medqa` reads real USMLE-style vignettes from
> [`GBaker/MedQA-USMLE-4-options`](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options),
> but its triage labels are keyword-derived weak supervision, not ground truth. Use it
> to exercise the plumbing, not to report accuracy.

---

## Step 4 — Check the loss mask

LLaMA Factory prints the masked example itself, at the start of every training run,
after preprocessing and **before** it loads the model. `labels:` is the span that
carries gradient. To see it without a GPU:

```bash
python tools/show_mask.py
```

Abbreviated below — the real output is LLaMA Factory's own, so it also dumps the raw
`input_ids` and `label_ids` lists, which are long and which you can ignore:

```
template class : ReasoningTemplate
thought_words  : ('<think>', '</think>')

inputs:
<|im_start|>system
You are a clinical triage assistant....<|im_end|>
<|im_start|>user
Patient presentation: ...<|im_end|>
<|im_start|>assistant
<think>
1. Salient findings: ...
</think>

```json
{ ... }
```<|im_end|>

labels:
<think>
1. Salient findings: ...
</think>

```json
{ ... }
```<|im_end|>

prompt tokens  : 456
trained tokens : 293
total          : 749 (cutoff_len=4096)
reasoning in loss: True
```

Three things to confirm, and they are the three ways this goes wrong:

1. **`template class : ReasoningTemplate`** — not `Template`. Plain `Template` means
   `enable_thinking` was silently ignored.
2. **`labels:` begins with `<think>`** — the reasoning is being trained.
3. **`inputs:` uses `<|im_start|>`** — not `<|start_of_role|>`.

The script exits nonzero if the trained span does not open with a reasoning block.

---

## Step 5 — Train

```bash
llamafactory-cli train configs/granite42_qlora.yaml
```

First run downloads ~6 GB of base weights. 3 epochs over 600 examples at an effective
batch of 8 is **225 optimizer steps**, and the adapter lands in
`outputs/granite42-3b-qlora-triage/`.

### What the config does that a normal LoRA config would not

| Setting | Value | Why |
| --- | --- | --- |
| `flash_attn: disabled` | eager | **Load-bearing** — see below |
| `template: granite42` | registered in Step 2 | The stock options are silently wrong |
| `enable_thinking: true` | on | Keeps `<think>` inside the trained span |
| `upcast_layernorm: true` | on | LLaMA Factory recommends it for quantized training and only *warns* if it is off |
| `use_reentrant_gc: false` | off | Reentrant checkpointing can sever the autograd graph |
| `logging_steps: 1` | every step | You want per-step `grad_norm`; see "if it goes wrong" |

The rest is conventional: NF4 4-bit with double quantization, r32/α64 over all seven
projections, `train_on_prompt: false`, `cutoff_len: 4096`, cosine schedule with 3%
warmup. Note `quantization_method: bnb` — that is the value LLaMA Factory expects, not
`bitsandbytes`.

### Why `flash_attn: disabled`

Omitting this key is **not neutral**. LLaMA Factory 0.9.5 defaults `flash_attn` to
`auto`, and on `auto` its `configure_attn_implementation` returns early without setting
anything — so the choice falls through to transformers, which picks SDPA. SDPA's
backward pass emits non-finite gradients for granite-4.2-3b on transformers 5.6.0, the
newest version LLaMA Factory 0.9.5 allows. The forward pass is fine, the loss looks
plausible, the gradients are garbage, and the job exits 0 with a dead adapter.

`disabled` is LLaMA Factory's name for eager, and eager trains. You are paying the
slower kernel for a bug specific to this checkpoint — granite-3.1-2b trains fine on
SDPA in the same environment — so re-test SDPA after a transformers upgrade.

**Confirm which kernel you got.** LLaMA Factory emits exactly one of these at startup
and is never silent:

```
Using vanilla attention implementation.                     <- eager; what you want
Using torch SDPA for faster training and inference.         <- the broken one
Using FlashAttention-2 for faster training and inference.
```

Grep for `vanilla`, not for `eager`. The word "eager" never appears in that line, so
grepping for it finds nothing — which looks exactly like the setting being ignored.

### What a healthy run looks like

Read `grad_norm` before you read the loss. The first four steps came out at:

```
grad_norm  23.17   20.92   15.65   7.43
```

Yours will not match those digits and does not need to. What matters is that each is
**finite** and the sequence is **coming down**.

Across the full 225 steps:

```
first/last loss       2.248 -> 1.078e-05
finite losses         225/225
nonzero losses        225/225
finite nonzero grads  225/225
eval_loss             2.75e-05 -> 1.138e-05 -> 1.125e-05
```

> **A final loss of 1.078e-05 is memorisation, not quality.** The corpus is label-first
> synthetic over 15 patterns and the validation split comes from the same generator, so
> three epochs of a rank-32 adapter will learn the patterns. Read it as a plumbing
> check: gradients flowed and the optimizer worked. It says nothing about clinical
> skill.

### If it goes wrong

The failure this recipe is prone to does not look like a failure:

1. `grad_norm` goes non-finite — sometimes at step 1, sometimes after a few real updates.
2. The loss column pins to `0`. Never to `nan`.
3. `eval_loss` is `nan`.
4. The job writes a normal-looking adapter and **exits 0**.

```
{'loss': '0', 'grad_norm': 'nan', 'learning_rate': '9.998e-05', 'epoch': '0.1333'}
```

**The tell is `grad_norm: nan`, not `loss: 0`.** HF's `logging_nan_inf_filter` (default
true) substitutes the running mean for a non-finite step, so the console prints `0` and
the word `nan` never appears in that column. The gradient column is not filtered. A
plausible loss beside a `nan` gradient means *diverged*, not *never started* — and
those call for opposite fixes.

So check the kernel before you touch a hyperparameter:

```bash
grep -E "Using (vanilla|torch SDPA|FlashAttention)" path/to/train.log
```

Do **not** start with a learning-rate sweep. The corrupted gradient appears in the
first backward pass, with the learning rate still at 0 in warmup, before any weight
update exists — so no explanation involving step size can be right.

Note also that a descending first few steps proves only that the backward pass worked
those few times. What you are watching for over the remaining steps is the absence of a
`nan`, not the presence of a good beginning.

### If 4-bit is unavailable on your platform

`bitsandbytes` 0.50.x documents 4-bit support across CUDA, ROCm, Intel XPU, Gaudi
(partial) and CPU, but backend maturity varies. Two escape hatches, using LLaMA
Factory's own CLI overrides — no file edits:

```bash
# Plain bf16 LoRA, no quantization. Works anywhere torch works; needs ~2x the memory.
llamafactory-cli train configs/granite42_qlora.yaml quantization_bit=null

# Keep 4-bit, use fp16, for accelerators without bf16.
llamafactory-cli train configs/granite42_qlora.yaml bf16=false fp16=true
```

### Memory and scale

```bash
# Tighter memory
llamafactory-cli train configs/granite42_qlora.yaml cutoff_len=2048 gradient_accumulation_steps=16

# More headroom
llamafactory-cli train configs/granite42_qlora.yaml per_device_train_batch_size=4 gradient_accumulation_steps=2

# Quick smoke test (not a useful adapter)
llamafactory-cli train configs/granite42_qlora.yaml num_train_epochs=1 max_steps=20
```

Keep `per_device_train_batch_size × gradient_accumulation_steps` roughly constant when
trading one for the other.

Multi-GPU is LLaMA Factory's own launcher — it re-execs under `torchrun` when it sees
more than one device, and the template is registered inside the package so the workers
resolve it too:

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=4 llamafactory-cli train configs/granite42_qlora.yaml
```

---

## Step 6 — Generate

Batch generation is native: `do_predict` with `predict_with_generate`.

```bash
llamafactory-cli train configs/predict_think.yaml
llamafactory-cli train configs/predict_nothink.yaml
```

Each writes `generated_predictions.jsonl` to its `output_dir` — one
`{prompt, predict, label}` record per sample, where `predict` is the new tokens only
and `label` is the reference response. Gold labels therefore travel with the
predictions; there is no separate answer key. It also writes `predict_results.json`
with runtime and samples/sec.

Run the un-tuned baseline from the same configs, overriding on the command line:

```bash
llamafactory-cli train configs/predict_think.yaml \
    adapter_name_or_path=null output_dir=outputs/predict-base-think
llamafactory-cli train configs/predict_nothink.yaml \
    adapter_name_or_path=null output_dir=outputs/predict-base-nothink
```

Four arms, `{tuned, base} × {thinking, nothink}`. Running all four is the point, and
Step 7 explains why the arm you are least likely to bother with is the one that finds
the problem.

### What the two thinking modes do to the prompt

With `enable_thinking: true` the prompt ends at `<|im_start|>assistant\n` and
`<think>\n` is the first thing in the trained span — so the model emits its own opening
tag, and the completion looks like:

```
<think>
1. Salient findings: ...
</think>

```json
{ ... }
```
```

With `enable_thinking: false` the prompt ends `<|im_start|>assistant\n<think></think>`
— already closed. A completion with no `</think>` is **correct** here, not truncated.
Anything scoring reasoning has to know which arm it is looking at; score both the same
way and the suppressed arm reads as 100% truncated.

One more trap in the same family: measuring reasoning presence with

```python
re.search(r"<think>(.*?)</think>", completion)
```

works on this path but breaks the moment you generate through the tokenizer's own chat
template, which prefills the opening tag — then the regex matches nothing, ever, and
reports 0% reasoning on flawless output. Split on the closing tag.

### Slow?

LLaMA Factory says so itself: `Batch generation can be very slow.` At 60 samples per
arm with a 640-token budget, the thinking arms dominate. `max_samples` trades precision
for time, and for anything larger than a tutorial use vLLM rather than
`predict_with_generate`.

---

## Step 7 — Read the numbers

```bash
python tools/score.py outputs/predict-*
```

| Column | Meaning |
| --- | --- |
| `JSON validity` | Passed strict Pydantic validation |
| `+repair` | Validity after cosmetic fixes (trailing commas, smart quotes) |
| `reasoning` | Properly closed, non-empty think block |
| `triage acc` | Predicted `triage_level` matched gold |
| `think chars / tokens` | Reasoning depth — both, since only tokens map to cost |
| `tok/s`, `mean latency` | From LLaMA Factory's own `predict_results.json` |

Two conventions worth knowing before you quote anything from it:

- **Repair is reported beside the strict number, never instead of it**, so the headline
  measures the model and not our regexes. A wide strict → repair gap means the content
  is right and the syntax is sloppy.
- **`triage acc` counts an unparseable generation as wrong.** The denominator is every
  sample carrying a gold label, so accuracy can never exceed JSON validity, and the two
  being equal means every payload the model *did* produce was right.

`mean latency` is the arm's total runtime divided by its sample count. LLaMA Factory
records total predict runtime rather than per-sample timing, so treat that column as an
arm-level average, not a measurement of any single generation.

### What to expect

> **Provenance:** measured through these exact commands on the shipped configs, no
> overrides, 60 samples per arm. The shape is what reproduces; the individual decimals
> are the part not to quote.

| arm | JSON validity | reasoning | triage acc | think chars / tokens | mean latency | strict failure modes |
| --- | --: | --: | --: | --: | --: | --- |
| `base-think` | 100.0% | 0.0% | 63.3% | — | 2.38s | `OK` 60 |
| `base-nothink` | 100.0% | 0.0% | 61.7% | — | 2.33s | `OK` 60 |
| `tuned-think` | **100.0%** | **100.0%** | **100.0%** | 833 / 205 | 17.15s | `OK` 60 |
| `tuned-nothink` | 35.0% | 0.0% | 35.0% | — | 13.99s | `NO_JSON_OBJECT` 39, `OK` 21 |

Read it in two passes. There used to be three, and losing one of them is the most
instructive thing in this section — see the note below the second.

**1. Against either base arm, the adapter buys accuracy and reasoning — not validity.**
Both base arms are already at 100% JSON validity, thinking on or off, so there is nothing
there to win. Training adds ~62% → 100% on accuracy and 0% → 100% on reasoning. That is
the whole honest gain, and it is smaller than the headline suggests. **If you quote one
comparison, quote this one.**

**2. And it costs the suppressed path.** `tuned-nothink` parses about a third of what
either base arm parses, with 39 of 60 emitting no JSON object at all. **This is a
regression, not noise** — see below for why it is structural.

> **The pass that disappeared, and why it matters more than the two that remain.** An
> earlier version of this table showed `base-think` at **3.3%** validity with
> `NO_JSON_OBJECT` 57, and opened with "against `base-think`, the adapter is
> transformative — the un-tuned model reasons at length and never lands a payload." That
> arm now measures **100.0%**. The earlier figure came from the retired 334-line eval
> harness; this one comes from `llamafactory-cli` `do_predict`, so the two differ in
> generation path, not in run-to-run variance — the old provenance note's "token streams
> are identical" was a claim about *training*, and it was quietly read as covering
> generation too. The strongest-looking row in the table was the one measured once, by
> code that no longer exists. **Re-measure the arm your argument rests on.**

### The regression is the reason to run four arms

`enable_thinking: true` puts a reasoning block at the start of every trained target, so
what the adapter learns is *the assistant turn begins by reasoning*. At inference with
thinking suppressed the prompt hands it `<think></think>`, already closed — a position
it never saw in training. The base model never learned that habit and is unbothered.

So a thinking-on fine-tune is **not** a superset of the base model. You can lose a
capability the base model had, silently, because nothing in your training config
mentions the path you lost. A two-arm evaluation — `tuned-think` against `base-think` —
would have shown a clean sweep and hidden this entirely.

If you intend to serve with thinking off, do not copy this recipe as-is. Train with
`enable_thinking: false` over targets that carry no `<think>` block, or on a mixture so
the adapter sees the suppressed shape too. And note this is where unpadded
`thought_words` earns its keep: on that path LLaMA Factory injects the empty block
itself, and you want the one Granite actually uses.

### Which numbers reproduce

Training is bit-identical run to run: same first and last loss, same
`225/225` finite nonzero gradients, same `eval_loss`. Every training number in Step 5
is a reproducible target.

Generation is not, and it does not move evenly across arms. **The split is structural,
so you can predict it for your own run.** The arms that pin are the ones that are
**saturated** — a sample already at 100% has nowhere to go, which is why three of the
four rows above are immovable. The arm that wobbles is the one with samples parked on the
**parse/no-parse boundary**: a model rambling toward the token cap either lands a
well-formed object before it runs out of budget or does not, and the smallest numerical
difference accumulated over a few hundred autoregressive steps flips one whole sample.
There is no partial credit at that edge.

`tuned-nothink` is that arm, and it has been measured at 26/60, 23/60 and now 21/60
across runs — a five-sample spread on the same recipe. Expect yours to land in that
neighbourhood rather than on 35.0% exactly.

**Count samples, not percentage points.** At n=60 one sample is 1.7 points, so
"43.3% → 35.0%" reads like a collapse when it is five generations out of sixty falling
off the boundary. Say "five samples" and nobody is misled.

> **100% triage accuracy does not mean the model is good at triage.** The eval split
> comes from the same 15-pattern generator as the training split. An adapter that
> memorised the generator scores 100% against it. Read that column as
> **in-distribution schema and label compliance**. Note too that the near-zero training
> loss and this 100% are not two independent confirmations — they are the same
> observation seen twice.

When a number surprises you, read the arm's `generated_predictions.jsonl` rather than
theorising. `tools/score.py --out report.md` also writes a `report.json` with every
sample's parse result.

---

## Step 8 — Use the adapter

**Interactive**, which is the fastest way to see what it learned:

```bash
llamafactory-cli chat configs/chat.yaml
llamafactory-cli chat configs/chat.yaml enable_thinking=false
```

**Merge** into standalone bf16 weights:

```bash
llamafactory-cli export configs/merge.yaml
```

Note `configs/merge.yaml` carries no quantization block, and that is required — you
cannot merge into a 4-bit base. Export loads the base in bf16 and folds the adapter in.
Because the adapter was fit against quantized activations, the merged model is not
numerically identical to base+adapter, so benchmark it after merging rather than
assuming the numbers carry over. Skip merging entirely if you are serving with PEFT.

**Serve** an OpenAI-compatible endpoint:

```bash
API_PORT=8000 llamafactory-cli api configs/chat.yaml
```

When you serve outside LLaMA Factory, use the **tokenizer's own** chat template rather
than reproducing the slots by hand. Step 2 proved they agree, and it keeps
`enable_thinking` and `reasoning_effort` working. Stop on `<|im_end|>`; do not add
`</think>` as a stop string unless you deliberately want to cut generation off at the
end of reasoning.

---

## Adapting this to your own task

- **Your own schema:** edit `TriageAssessment` in `src/triage/schema.py`. The tests and
  the corpus generator both validate against it, so a mismatch fails fast.
- **Your own data:** produce ShareGPT records shaped like
  `data/med_triage_train.json`. The one rule that matters is the target shape from
  Step 3.
- **A non-reasoning variant:** keep `<think>` out of your targets and set
  `enable_thinking: false`. The empty block then lands in the prompt and the model is
  not taught to produce it. Use this if you plan to serve with thinking suppressed.
- **Tool calling:** no stock `tool_format` matches Granite 4.2's `<tool_call>` wire
  format. `template/granite42.py` uses `tool_format="default"`, which is fine for plain
  SFT and wrong if you train tool calls; you would need a custom `ToolUtils`.
- **A different Granite 4.2 size:** the chat templates are byte-identical across 3b, 8b
  and 30b, so this template is correct for all three. `rope_theta` is **not** shared —
  30b uses 5e7 where 3b and 8b use 1e7 — so do not copy a rope setting across a size
  change.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Template granite42 does not exist` | Run `python tools/register_template.py`. Also the expected symptom after upgrading LLaMA Factory. |
| `Could not import module 'PreTrainedModel'` | `transformers` newer than 5.6.0. |
| `No package metadata was found for ... 'jieba'` | Missing predict-metrics deps: `pip install jieba nltk rouge-chinese`. |
| `operator torchvision::nms does not exist` / `Could not load ..._torchaudio.abi3.so` | Mixed torch builds. Reinstall torch, torchvision and torchaudio from one index. |
| `show_mask.py` says `template class : Template` | Registration did not take. Do not train; run `--check`. |
| `show_mask.py` says `reasoning in loss: False` | Targets carry no `<think>` block, or `enable_thinking: false`. |
| `loss: 0` with `grad_norm: nan` | Divergence, not dead training. Check the attention kernel first; do not start with a learning-rate sweep. |
| Log says `Using torch SDPA` | `flash_attn` is unset or `auto`. Set `flash_attn: disabled`. |
| Adapter good with thinking on, bad with it off | Not a bug in your run. See [Step 7](#the-regression-is-the-reason-to-run-four-arms). |
| Reasoning presence reads 0% | A naive `<think>.*?</think>` regex against a prefilled-tag path. |
| Training "succeeded" but the adapter acts like the base model | Check the loss actually moved. Exit 0 is not proof. |
| Out of memory | Lower `cutoff_len`, raise `gradient_accumulation_steps`, keep 4-bit on. |

Everything checkable without a GPU is checkable in about a minute:

```bash
pytest -q                          # 92 tests, no GPU, tokenizer only
python tools/register_template.py --check
python tools/check_template.py
python tools/show_mask.py
```

---

## Scope

A demonstration of a fine-tuning and evaluation pipeline. **Not a medical device, not
clinically validated, not fit for patient care.** The vignettes are schematic teaching
cases and these metrics measure format compliance, not clinical correctness.
