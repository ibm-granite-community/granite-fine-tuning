# Tutorial: Fine-tuning Granite 4.2 on granite.build

This tutorial is for users familar with [granite.build](https://github.com/ibm-granite/granite.build). This tutorial give you a walk-through about Granite 4.2 needs from the `tuning`
step, and that is almost entirely a **data and masking** story rather than a
hyperparameter one. This walks one worked example end-to-end: a QLoRA adapter that makes
Granite 4.2 3B reason in `<think>` tags and then emit a schema-valid JSON triage payload.

If you're not yet familiar with granite.build, try its [documentation examples](https://github.com/ibm-granite/granite.build/tree/main/docs/demos).

The tutorial comprises ten steps. Two are local Python. The other
eight are `gb` granite.build steps.

There are two build files:

| File | What it is |
| --- | --- |
| [`builds/triage-tune-eval.yaml`](builds/triage-tune-eval.yaml) | Four targets: tune, merge, fm-eval sanity, 4-arm schema benchmark; this is for the full cycle, from tuning to benchmarking. |
| [`builds/triage-eval-only.yaml`](builds/triage-eval-only.yaml) | One target: benchmark an adapter you already have; benchmarking only. |

If you want the framework knowledge without the walkthrough, read
[TRAPS.md](TRAPS.md) instead — it is the reference, and it is where every claim below is
justified.

---

## Step 0 — What you need

A granite.build login with a writable space (`gb space list`), Python 3.11+, and no local GPU. Training and both evaluation arms run on the cluster.

```bash
pip install -r requirements-dev.txt
pip install --no-deps fms-hf-tuning==3.1.0   # optional, enables the parity test
```

`--no-deps` is not laziness. fms-hf-tuning 3.1.0 pins `transformers <= 4.55.4`, `torch <
2.9` and `peft == 0.18.0rc0` — pins meant for the cluster image. Let them resolve and they
downgrade your stack below the `transformers >= 4.57.1` that Granite 4.2's `config.json`
requires, breaking the tokenizer you are about to verify against. Installed `--no-deps`,
all it does is let one test compare our masking reimplementation against the step's real
data handler.

Every command below runs from `granite-build/`.

---

## Step 1 — Build the corpus *(local)*

```bash
python -m src.triage.build_dataset
```

```
source=synthetic
train=600  val=60  eval=90
train class balance: {'CRITICAL_EMERGENCY': 200, 'ROUTINE_VISIT': 200, 'URGENT_CARE': 200}
upload dir    -> .../granite-build/data/gb_upload
artifact name -> med_triage_sft_0e546b4760
```

**`med_triage_sft_0e546b4760` is not an example — you should get that exact string.** The
name carries a SHA-256 prefix over the corpus bytes and the generator is deterministic
under `--seed`, so the pipeline is content-addressed: a changed corpus can never silently
reuse the previous URI, and an unchanged one always resolves to the same artifact. A
different hash means your data differs from what the build YAML points at, which is worth
knowing *before* you spend a GPU on it.

Three files are written. Only `gb_upload/` is pushed, and it deliberately holds nothing
else — the whole directory becomes one artifact.

| Path | Who reads it |
| --- | --- |
| `data/gb_upload/med_triage_{train,val}.jsonl` | the `tuning` step |
| `data/med_triage_eval.jsonl` | the benchmark — gold labels, not conversations |
| `data/system_prompt.txt` | you |

The training records are single-turn `messages` conversations whose assistant turn is
`<think>…</think>` followed by a JSON object. That shape is the entire Granite-specific
design decision here: the reasoning has to be **in the training target**, because the step
will not add it for you.

---

## Step 2 — Prove the loss mask *(local)*

```bash
python -m src.triage.preflight
```

```
prompt tokens       : 458
response tokens     : 291
mask is contiguous  : True
prompt ends with    : '<|im_start|>assistant\n<think>\n' -> True
reasoning in loss   : True
prefix property     : holds
```

This renders one real record through Granite 4.2's own chat template, applies the step's
masking rule, and prints which tokens will carry loss. Tokenizer only — no weights, no
cluster, seconds. It reads `max_seq_length` and `conversation_column` **out of the build
YAML you are about to submit**, so what it proves is what will run.

Why it exists: granite.build owns no chat-template registry. The `tuning` step renders
your data through *the model's own* Jinja template, which kills the whole class of bug
where a framework's hand-rolled ChatML drifts from the checkpoint — but the masking handler
infers the loss boundary by measuring lengths of that template's output. When the
measurement and the slice disagree, you get an adapter that trains on the wrong tokens,
exits 0, and looks fine.

The four lines that matter:

- **`prompt ends with … <think>\n`** — Granite 4.2 *prefills* the opening think tag, so the
  boundary must land on it. The model is never asked to learn a token the template always
  supplies.
- **`reasoning in loss: True`** — `</think>` is inside the response span. If this is False
  you are training the model to skip reasoning.
- **`mask is contiguous: True`** — one leading masked block. A hole in the middle of
  single-turn data means the arithmetic slipped.
- **`prefix property: holds`** — the multi-turn trap did not bite. It will the moment your
  corpus grows a second user turn; see [TRAPS.md](TRAPS.md) §4 and pass
  `--patch-chat-template`.

Exit status is 1 when the mask cannot be trusted, so this works as a gate in CI.

---

## Step 3 — Register the corpus

This is not strictly necessary but good hygiene for granite.build.

```bash
gb artifact push --from-local data/gb_upload \
  --artifact-name med_triage_sft_0e546b4760 \
  --type fileset --store lh --space public --certify-no-restrictions
```

`--type fileset`, not `dataset`: the Lakehouse store rejects `dataset` outright, and a
fileset is the right shape anyway — a directory the step reads two `.jsonl` files out of,
not a schema'd table.

**Expect this to fail, and expect that to be fine:**

```
❌ There is already an artifact with the uri lh://prod/granite_dot_build.public/filesets/
   fileset_shared/med_triage_sft_0e546b4760/granite-dot-build in space public!
```

`gb artifact push` rejects a duplicate name outright — there is no upsert and no `--force`.
For a content-addressed name that rejection carries no information: the bytes are identical
by construction, so the artifact already there **is** the one you were about to create.
Since the space is shared and everyone following this tutorial generates byte-identical
data, this is the default path, not an edge case. The URI you want is in the error message,
and `builds/triage-tune-eval.yaml` already points at it.

Read it back at any time:

```bash
gb artifact list --space public --grep med_triage_sft
```

If your Step 1 hash *differed*, push under your own name and update `triage_data` in the
build YAML — you are training on a different corpus and the numbers below will not be yours.

---

## Step 4 — Read the build

Open [`builds/triage-tune-eval.yaml`](builds/triage-tune-eval.yaml). Four targets, one step
each, and it is a DAG rather than a line:

```
tune (tuning, 1 GPU)
  ├── final_checkpoint ──▶ merge (custom_code, 0 GPU) ──▶ fmeval (fm-eval, 1 GPU)
  └── final_checkpoint ──▶ benchmark (custom_code, 1 GPU)
```

`benchmark` binds the **adapter**, so it does not wait on the merge and runs alongside it.
Nothing in the file says "run these concurrently" — gbserver derives that from the
bindings. `merge` exists only because fm-eval wants a model path rather than an adapter; the
schema benchmark loads base + adapter itself and skips it.

Two syntax points that cost time if you get them wrong:

- Cross-target references are **`binding: <target>.<output>`**, not `uri:`. Using `uri:`
  fails validation with `Unknown URI scheme git uri`. Note `gb template describe` renders
  them as `uri:` in its listing, which is misleading; `gb build init --from-template` emits
  the correct form.
- For `custom_code`, the **output artifact's name must equal the target's name**. For
  `fm-eval` it must be `eval_results`, because the step's log monitor hardcodes that
  binding_id.

### The five things in `tune` that are Granite/step-specific

Everything else in `tuning_config` is ordinary LoRA. These five are where the time goes:

1. **`dataprocessor.type: default`.** The step's own default is `odm` — online data mixing,
   a bandit that reweights several tagged corpora against each other. You have one corpus.
2. **`fn_kwargs.max_seq_length: 4096`, spelled out per dataset.** The data processor
   injects only `tokenizer` into handler kwargs, so omit this and the handler's
   `max_seq_length` is `None` and it truncates nothing. It is *not* inherited from
   `tuning_config.max_seq_length` sitting a few lines below.
3. **`r: 32`, not `lora_rank`.** `tuning_config` keys become CLI flags for fms-hf-tuning,
   and `r` is special-cased into `--r`. `lora_rank` is silently ignored.
4. **`bnb_qlora: ["nf4"]` — a list, not a map.** `BNBQLoraConfig` is a
   `parsable_dataclass` filled positionally. A map arrives as one JSON string and fails
   inside the dataclass. Delete the key for plain bf16 LoRA, which needs no acceleration
   plugin and fits a single cluster GPU comfortably at this size.
5. **No `response_template` or `dataset_text_field`.** The chat-template handler emits
   pretokenized `input_ids`/`labels`, and fms-hf-tuning refuses those flags alongside
   pretokenized data. The stock `SFTLoRA_FMEval` template ships both, so starting from it
   and swapping the handler in fails at startup until you delete them.

And one that is not about Granite at all: `save_strategy` + `save_steps` are mandatory
because the target declares `intermediate_checkpoint_with_optimizer_state`. Drop them and
the submit is rejected.

The `benchmark` target has its own contract, worth knowing before you point it at your own
repo: `custom_code` clones **public** github.ibm.com repos only, has **no ref or branch
key** (so it runs whatever is on the default branch when the build starts — land your
changes first), and runs every command from the clone root with no subdir option, which is
why both commands begin `cd granite-build`. `python -u` is not decoration: without it the
step's log monitor sees nothing until the buffer flushes, which on a long generation arm is
indistinguishable from a hang. If you need commit pinning, `custom_code_lsf` has
`github_ref`.

---

## Step 5 — Validate

```bash
gb build validate -f builds/triage-tune-eval.yaml --space public --verbose-validation
# ✅ Build contents have been succesfully validated
```

Server-side, no GPU, no queue. It catches the schema mistakes and the step validators'
objections. It does *not* know which of several legal shapes this example needs — that is
what `pytest tests/test_build_files.py` is for, and it runs in a fifth of a second:

```bash
pytest -q     # the whole suite, all CPU
```

---

## Step 6 — Submit

```bash
gb build start -f builds/triage-tune-eval.yaml --space public
```

Note the build ID it prints; every command below wants *yours*. The dashboard page is

```
<your build server>/dashboard/build/<BUILD_ID>
```

---

## Step 7 — Watch it

```bash
gb build status <BUILD_ID>
gb build log    <BUILD_ID> --tail 40
gb build events <BUILD_ID>        # where the fan-out is visible
```

`gb build events` is the one worth looking at even if the build is healthy: it shows
`benchmark` starting without waiting on `merge`, which is the binding model doing its job.

### What a healthy `tune` looks like

Figures from two independent runs of this config (`98c08498` and `c992a7c6`); `/` separates
them where they differ. They are split into two groups on purpose, because **you do not choose
the hardware.** `num_gpus_per_node` says how many GPUs the step gets, not which model, and the
cluster allocates whatever is free.

**Compare these — properties of the model, data and config:**

| | value | note |
| --- | --- | --- |
| Optimizer steps | 225 | 600 ÷ batch 8 × 3 epochs — recompute for your own flags |
| First logged `loss` | 217.36 / 217.55 | **not a bug** — see below |
| First `mean_token_accuracy` | 0.642 / 0.6418 | already mostly right per-token |
| Final `mean_token_accuracy` | → 1.0 | memorised, which is expected here |
| Final `loss` | → ~0 | likewise |
| `grad_norm` | descending, **finite at every step** | ended at 4.4e-14 |

Those reproduced across both runs — first loss to within 0.1%, first token accuracy to four
significant figures — so a real disagreement means something about your corpus or config
differs, and is worth chasing before you spend another GPU hour.

One caveat on the step count, and it is the thing most likely to trip you when you change
the compute. **225 comes from the effective batch, not from the GPU count**: per-device
batch × accumulation × GPUs × nodes. The shipped config holds that product at 8 with one GPU
and `gradient_accumulation_steps: 8`, so the figures above stay comparable. Raise the GPUs
without lowering the accumulation and the effective batch doubles, the run finishes in 113
steps, and every number in this table shifts — with nothing failing to tell you.
`tests/test_build_files.py` pins the product, so that mistake fails locally in a fifth of a
second rather than on the cluster.

There is a second consequence of the GPU count, and it is not a caveat — it is a wall.
**Above one GPU the step switches you from DDP to FSDP**, adding `--use_fsdp`,
`HYBRID_SHARD`, `FULL_STATE_DICT` and `TRANSFORMER_BASED_WRAP` to the `accelerate launch` it
builds, none of which appear in this YAML. For *this* recipe that is fatal, and quickly:

```
RuntimeError: size mismatch, got input (705), mat (705x2560), vec (128451840)
```

The step adds a token and resizes the embedding table `100352 → 100353`, which puts the
embedding and tied head into LoRA's `modules_to_save` — trainable modules used as ordinary
`Linear` layers, which need the whole matrix. FSDP shards it. `100353 × 2560 = 256903680`, and
`vec` above is `128451840`, exactly half: one rank's shard, handed to `F.linear` as if it were
the full weight. Both ranks die in the first forward pass. Verified on build `eb2f0c13`, on a
config that trains cleanly at one GPU. No accumulation setting fixes it — this is not a
batch-size problem.

So the practical answer to "can I use more GPUs here" is **no, not without dropping the added
token**. What you *can* do on any multi-GPU step is read back what the step decided on your
behalf, which is the only place those flags are visible:

```bash
gb build log <BUILD_ID> --runner --all    # prints the resolved accelerate command
```

That habit is worth more than the specific failure. The config you submit is not the command
that runs.

**Do not compare these — they depend on the allocation you got:**

| | observed | why yours will differ |
| --- | --- | --- |
| Seconds per optimizer step | ~6.7 / ~6.9 | a different GPU model, or a busier node |
| Total wall clock | ~26 min | follows from the above |
| Queue time | minutes to hours | cluster demand, not you |

Derive your own throughput baseline from your own log rather than from that table. A step
time that drifts upward *within a run* is a real signal; one that differs from these
numbers is not a signal at all.

**A first loss in the hundreds is not the failure mode.** Look at what sits next to it:
`mean_token_accuracy` 0.64 at the same step. A model getting two thirds of its tokens right
is not producing garbage, so a cross-entropy of 217 is a few positions with extreme logits
dominating the average, which the first optimizer steps flatten out.

What to judge is the shape, not the value:

- **Trajectory over absolute value.** 217 → 37 → 4.9 → 1.9 → 0.66 is healthy. A first loss
  of 2.2 that *stays* at 2.2 is not, and is the more dangerous shape because it looks
  reasonable.
- **`grad_norm` must be finite at every step, not merely small at the end.** A final loss
  is an average, so a run with non-finite steps mixed in can still report a plausible
  number:

  ```bash
  gb build log <BUILD_ID> --all | grep -ci "'grad_norm': nan"   # expect 0
  ```

  `nan` alongside `loss: 0.0` from the first steps is a dead run that will still save a
  normal-looking 3.3 GB adapter and **exit successfully** — the most expensive failure mode
  in this whole pipeline, precisely because nothing reports it. Note the distinction: a
  *finite* gradient decayed to 4.4e-14 next to a loss at ~0 is convergence.
- **Do not read `mean_token_accuracy: 1.0` as skill.** The corpus is generated *from* its
  labels with fixed sentence templates, so the target is near-deterministic and three epochs
  is ample to memorise it. Step 9 is the measurement; the loss curve only shows that
  training happened.

---

## Step 8 — Collect the artifacts

```bash
gb artifact list     --build-id <BUILD_ID> --show-all
gb artifact download <URI> -d outputs/
```

Four artifacts, one per target. The adapter is ~3.3 GB despite a rank-32 LoRA on a 3B
base, because `modules_to_save` duplicates the embedding and tied-head tables. The merged
model is a full 3B on top of that, and only fm-eval needs it.

---

## Step 9 — Read the two reports

They answer different questions and it matters which you quote.

**The fm-eval arm is a weak sanity check, and worth calibrating before you lean on it.** Its
output is a Lakehouse table under the `evaluation` namespace — aggregated scores plus
per-prediction rows. But on `example_simple_inference`, four of the six classification tasks
score **0.0** for this model and the generative task scores rougeL ≈ 0.02, measured twice.
That is a property of an example benchmark against a triage-tuned 3B, not evidence about the
adapter.

So use it as a **base-versus-tuned delta on the tasks that respond**, not as an absolute, and
do not read a low number as damage. Two things were tried and are recorded in the YAML so you
do not repeat them: an explicit `compute_config` is a real 17× speedup and you want it, while
the tokenizer-chat-template formatter the step docs recommend made these scores *worse* —
it removed two of three non-zero results. If you need this arm to say something sharper, the
lever is `benchmark_name`, not the formatter.

**The `benchmark` arm is the result.** `report.md` is echoed into the build log, so
`gb build log <BUILD_ID> --all | grep -A12 'report.md'` is enough — no download needed.
Measured on build `8d65bd81`:

| arm | JSON validity | reasoning | triage acc | think tokens | mean latency | strict failures |
| --- | --: | --: | --: | --: | --: | --- |
| `base/thinking` | 0.0% | 0.0% | 0.0% | — | 31.66s | `NO_JSON_OBJECT` 60 |
| `base/nothink` | 31.7% | 0.0% | 25.0% | — | 28.93s | `NO_JSON_OBJECT` 41, `OK` 19 |
| `tuned/thinking` | **100.0%** | **100.0%** | **100.0%** | 205 | 28.10s | `OK` 60 |
| `tuned/nothink` | **100.0%** | 0.0% | 91.7% | — | 7.14s | `OK` 60 |

Read it in three passes, because the first is flattering and the other two are the result.

**1. Against `base/thinking`, the adapter looks transformative — discount this.** The
un-tuned model handed a reasoning budget reasons at length and then never emits a JSON
object: 60 of 60. It is the largest gap in the table and quoting it alone would misrepresent
what training bought.

**2. Against `base/nothink`, it bought accuracy and validity both.** 31.7% → 100.0% on
validity, 25.0% → 100.0% on accuracy. Smaller, real, and the comparison to quote.

**3. The suppressed path did not regress — and that is the interesting part.**
`tuned/nothink` holds 100.0% validity and 91.7% accuracy. Every training target carried a
`<think>` block, so suppressing thinking at inference *should* put the adapter
off-distribution, and it plainly does not here — two runs agree to the digit. Do not read that
as the arm's value, though: the *first* measurement of it came back at 3.3%, and this is the
one arm in the table where a single figure is not a measurement. Note this arm
is also the one place in the whole table where accuracy falls below validity: 60 of 60
well-formed objects, five naming the wrong disposition. That is a judgement error, not a
formatting one, and no decoding constraint would catch it.

And a practical note that has nothing to do with quality: **thinking costs 3.93× latency for
+0.0 points of validity** (28.10s against 7.14s), buying 8.3 points of accuracy. If you are
paying per token, argue about that ratio rather than the validity column.

One framework-independent finding to take away even if you never run this: because Granite
4.2 prefills the opening think tag, the prompt ends `<|im_start|>assistant\n<think>\n` and
**the model never generates `<think>`**. A naive `re.search(r"<think>(.*?)</think>")` over
completions therefore scores 0% reasoning presence even for perfect output. `metrics.py`
handles it with a `think_prefilled` flag. If you take one thing from this repo into your own
work, take that.

---

## Step 10 — Iterate on the benchmark alone

Re-scoring an adapter costs minutes; retraining costs ~26 of them plus queue. Point
`triage_adapter` in [`builds/triage-eval-only.yaml`](builds/triage-eval-only.yaml) at the
`final_checkpoint` URI from Step 8 and:

```bash
gb build start -f builds/triage-eval-only.yaml --space public
```

This is also the right place to change what "good" means — `--max-samples`,
`--max-new-tokens`, or the arm list in the `start_command`.

---

## Tuning it for your own run

| Want | Change |
| --- | --- |
| More GPUs | **Not available for this recipe** — above one GPU the step enables FSDP, which shards the resized `lm_head` that `modules_to_save` needs whole, and the first forward pass dies. See [TRAPS.md](TRAPS.md) §10. If you drop the added token you can try it, halving `gradient_accumulation_steps` per doubling to hold the effective batch |
| Plain bf16 LoRA | delete `bnb_qlora` — no acceleration plugin needed |
| A quick smoke test | add `max_steps: "20"` to `tuning_config` |
| Multi-turn data | `--patch-chat-template` in Step 2, then ship the patched template as `dataprocessor.chat_template` — `{% raw %}`-fenced, because gbserver Jinja-renders the whole build YAML server-side ([TRAPS.md](TRAPS.md) §9) |
| A different base | swap `model_to_tune`; re-run Step 2 before anything else |

---

## Scope

The corpus is **synthetic**, generated from its own labels with fixed sentence templates.
That makes the pipeline reproducible without a data licence, and it makes the headline
accuracies a **format result, not a clinical one** — the adapter learns a label-to-pattern
mapping, which is what a final loss near zero and an `eval_ppl` of 1.0 are telling you. Do
not read the numbers as evidence about triage. Read them as evidence that the masking, the
template handling and the schema constraint work.
