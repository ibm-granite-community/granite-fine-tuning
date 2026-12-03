# Fine-tuning Granite 4.2 models on Granite.build: tips, traps and verification recipes

Family-wide notes for tuning Granite 4.2 models through granite.build's `tuning` step
(fms-hf-tuning), independent of the triage example in this repo. Every claim marked
*(verified)* was executed — against the real tokenizer, the real data handler source, or
a real submitted build — and the recipe to re-verify it is included.

The framing that matters up front: **granite.build does not own a chat-template
registry.** The `tuning` step renders your data through *the model's own* Jinja template.
That removes the entire class of bug where a framework's hand-rolled ChatML slots drift
from the checkpoint — but it introduces a different one, because the step's masking
handler infers the loss boundary by measuring lengths of that template's output.

Where to check these claims yourself: Granite.build is open source, Apache-2.0, and on Github at
[ibm-granite/granite.build](https://github.com/ibm-granite/granite.build) — the orchestrator
and `gb` CLI, with [docs](https://github.com/ibm-granite/granite.build/blob/main/docs/README.md)
including the authoritative
[build.yaml reference](https://github.com/ibm-granite/granite.build/blob/main/docs/builds/build-yaml-reference.md).
Two caveats on using it as the source of truth for what follows. It is alpha and warns of
breaking changes, so treat anything below as pinned to the versions in §12. And the traps
here are mostly *not* in the orchestrator: they live in the `tuning` step's data handlers
(fms-hf-tuning) and in the step definitions a given deployment installs, which are
configured per space rather than shipped in that repo. The orchestrator docs tell you what
a build YAML may contain; they will not tell you that `max_seq_length` is not inherited by
the handler.

---

## 1. The one-minute version

| Do | Don't |
| --- | --- |
| Use `tokenize_and_apply_chat_template_with_masking` (§3) | Hand-roll ChatML in `apply_custom_jinja_template` |
| Put `<think>…</think>` in your assistant target text | Expect the step to add reasoning for you |
| Keep conversations **single-turn**, or patch the template (§4) | Ship multi-turn data on the stock template — the mask is wrong |
| Pass `max_seq_length` inside `fn_kwargs` (§5) | Assume it is inherited from `tuning_config` |
| Set `dataprocessor.type: default` (§6) | Accept the step's `odm` default for one corpus |
| Write acceleration configs as **lists** (§7) | Write them as maps — they arrive as one JSON string |
| Leave `response_template` / `dataset_text_field` unset (§8) | Copy them from the `SFTLoRA_FMEval` template |
| `{% raw %}`-fence any Jinja you put in a config string (§9) | Paste a chat template in unfenced |
| Verify the loss mask before submitting (§11) | Trust that the config "looks right" |

---

## 2. Family facts *(verified)*

Granite 4.2 moved to **ChatML**. The Granite 3.x control tokens are simply not in this
vocabulary, so any template that emits them shreds into BPE fragments.

| Token | ID | Single token? |
| --- | --: | --- |
| `<\|im_start\|>` | 100256 | yes |
| `<\|im_end\|>` | 100257 | yes (this is `eos`, and `pad`) |
| `<think>` | 100274 | yes |
| `</think>` | 100275 | yes |
| `<\|start_of_role\|>` | — | **no — 9 BPE pieces** |
| `<\|end_of_role\|>` | — | **no — 9 BPE pieces** |
| `<\|end_of_text\|>` | — | **no — 9 BPE pieces** |

```bash
python - <<'EOF'
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b")
for s in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|start_of_role|>"):
    print(f"{s:20} {t.encode(s, add_special_tokens=False)}")
print("eos:", t.eos_token, "| pad:", t.pad_token)
EOF
```

`<think></think>` is exactly **two** tokens, the same count as `<think>\n`. That
coincidence is load-bearing; §4 explains where.

**LoRA target modules.** `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
are present on the dense projections of every layer. `target_modules: ["all-linear"]`
also works and is what the stock `SFTLoRA_FMEval` template uses, but it sweeps in
whatever else the architecture exposes, which makes adapters from different runs harder
to compare.

**Thinking is prefilled.** The template terminates a generation prompt with
`<|im_start|>assistant\n<think>\n` when thinking is enabled and
`<|im_start|>assistant\n<think></think>` when it is not. The model therefore never emits
the opening tag itself. Any evaluation code doing
`re.search(r"<think>(.*?)</think>", completion)` scores **0% reasoning presence on
perfect output**.

---

## 3. Templating and masking: use the chat-template handler

fms-hf-tuning offers several data handlers. For a reasoning model, only one is viable.

| Handler | Verdict for Granite 4.2 |
| --- | --- |
| `tokenize_and_apply_chat_template_with_masking` | **Use this.** The model's own template renders; masking follows the generation-prompt boundary, so the prefilled `<think>\n` is masked and the reasoning body carries loss. |
| `apply_tokenizer_chat_template` | Templates correctly but does **not** mask — you train on the prompt too. |
| `apply_custom_jinja_template` + `response_template` | You re-implement ChatML by hand, which is how hand-rolled templates drift from the checkpoint, and `response_template` cannot express "mask up to the prefilled think tag". |
| `tokenize_and_apply_input_masking` | Instruction/response columns, no chat template. Fine for non-chat data, wrong here. |

Minimal working data config:

```yaml
tuning_data_config:
  dataprocessor:
    type: default
    streaming: false
    seed: 17
  datasets:
    - name: train
      split: {train: 1.0}
      data_paths: ['{{ bindings.my_data.binding.path }}/train.jsonl']
      data_handlers:
        - name: tokenize_and_apply_chat_template_with_masking
          arguments:
            remove_columns: all
            batched: false
            fn_kwargs:
              conversation_column: messages
              max_seq_length: 4096
```

Your JSONL is one object per line, untemplated:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "<think>\n...\n</think>\n\n..."}]}
```

**The reasoning has to be in your target text.** Nothing in the step will invent it. If
the assistant content contains no `<think>` at all, Granite's template prepends an empty
`<think></think>` and your adapter learns to skip reasoning entirely.

---

## 4. Trap A — multi-turn data is silently mis-masked *(verified)*

This is the big one, and it is not documented anywhere upstream.

The handler computes the loss boundary arithmetically
([fms-hf-tuning `data_handlers.py`](https://github.com/foundation-model-stack/fms-hf-tuning),
`tokenize_and_apply_chat_template_with_masking`):

```python
labels = input_ids.clone()
for i, message in enumerate(messages):
    if message["role"] != "assistant":
        start = len(apply_chat_template(messages[:i],   add_generation_prompt=False))
        end   = len(apply_chat_template(messages[:i+1], add_generation_prompt=True))
        labels[start:end] = -100
```

That is only correct if **every shorter render is a token-exact prefix of the full
render**. Granite 4.2's template breaks that assumption, via one line:

```jinja
{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else True %}
```

With it `True`, an assistant turn at index `i` is rewritten down to `<think></think>`
whenever `i < last_user_idx` — i.e. whenever a *later* user turn exists. A prefix render
contains no later user turn, so it keeps the reasoning and comes out **longer** than the
same span inside the full render. Every subsequent index is shifted.

Measured on a two-turn conversation (system, user, assistant, user, assistant):

| Template | Turn-boundary tokens in loss | First turn's reasoning in loss |
| --- | --- | --- |
| stock | **yes — `<\|im_start\|>` earns a gradient** | **no — masked out** |
| patched (`else False`) | no | yes |

Two failures at once: the model is trained to emit conversation control tokens
mid-answer, and the reasoning you paid to generate never reaches the loss.

**The fix** is one character, shipped through `dataprocessor.chat_template`:

```python
from src.triage.gb_masking import patched_chat_template   # flips the default to False
```

It also preserves thinking in history — reasoning in earlier turns stays in the
training text.

**Reproduce it:**

```bash
pytest tests/test_template_parity.py -k "multi_turn or patched" -v
```

Single-turn data is unaffected: with one user turn, `last_user_idx` is never greater than
an assistant index, so nothing is rewritten and the prefix property holds token-exactly.
If your corpus is single-turn, leave the template alone.

---

## 5. Trap B — `max_seq_length` is not inherited by the handler *(verified)*

The data processor injects exactly one thing into `fn_kwargs`:

```python
# tuning/data/data_processors.py, __execute_map_data_handler
kwargs["fn_kwargs"]["tokenizer"] = self.tokenizer
```

`max_seq_length` is **not** injected, and the handler's default is `None`. With it unset,
`apply_chat_template(truncation=True, max_length=None)` truncates nothing, so
over-length samples pass straight through to the collator. Set it explicitly inside
`fn_kwargs`, alongside `max_seq_length` in `tuning_config`. Several builds in the wild
omit it.

---

## 6. Trap C — the step's default dataprocessor is `odm`

`steps/tuning/step.yaml` ships:

```yaml
tuning_data_config:
  dataprocessor:
    type: odm
    odm: {sampling_interval: 1, gamma: 0.1, eta: 0.3}
```

ODM is online data mixing — a multi-armed bandit that reweights *several* category-tagged
corpora against each other during training. For a single corpus it is machinery you did
not ask for. Set `type: default` unless you specifically want it.

---

## 7. QLoRA and acceleration configs must be lists *(verified)*

The step's Helm chart turns each `tuning_config` key into a CLI flag:

```
scalar -> --key="value"
list   -> --key "a" "b"
map    -> --key='{"a": ...}'
```

fms-hf-tuning's acceleration configs (`bnb_qlora`, `auto_gptq`, `fast_kernels`) are
`parsable_dataclass`es: `HfArgumentParser` treats them as lists and fills their fields
**positionally**. So:

```yaml
tuning_config:
  peft_method: lora
  bnb_qlora: ["nf4"]          # correct   -> --bnb_qlora "nf4"
  # bnb_qlora: {quant_type: nf4}   # WRONG -> --bnb_qlora='{"quant_type":"nf4"}'
                                   #          arrives as one string, __post_init__ raises
```

`BNBQLoraConfig` fields, in order: `quant_type` (`nf4`|`fp4`), `no_peft_model` (bool).
4-bit needs the `fms-acceleration-peft` plugin present in the step image; plain bf16 LoRA
needs no plugin and fits a 3B model comfortably on one cluster GPU, so it is the safer
default if you are not memory-bound.

Note also that `r` is special-cased by the chart into `--r` (not `-r`), so write
`r: 32`, not `lora_rank: 32`.

---

## 8. Trap D — `response_template` and `dataset_text_field` are a hard error here

Any data config whose handlers emit `input_ids`/`labels` produces a **pretokenized**
dataset. fms-hf-tuning then refuses the text-path flags outright:

> fields response_template, data_formatter_template, dataset_text_field and
> instruction_template are not applicable for pretokenized datasets

The stock `SFTLoRA_FMEval` template ships both (`response_template: "\n### Answer:"`,
`dataset_text_field: formatted_chat_data`) because it uses the jinja-template handler.
Starting from that template and swapping in the chat-template handler without deleting
those two keys fails at startup. The collator switches to
`DataCollatorForSeq2Seq(padding=True)` automatically once labels are present; you do not
need to configure it.

---

## 9. Trap E — build YAMLs are Jinja-rendered server-side

gbserver renders the whole build definition as a Jinja template before parsing it — that
is how `{{ bindings.x.binding.path }}` and `{{ space.variables.DEFAULT_LH_NAMESPACE }}`
work. Consequence: **any Jinja you want passed through as data must be fenced.**

```yaml
dataprocessor:
  chat_template: "{% raw %}{%- set enable_thinking = ... %}...{% endraw %}"
```

Without the fence, your chat template's own tags are evaluated away at submit time and
you ship an empty string. Conversely, do *not* fence the output URIs — those are meant to
be evaluated.

Which names are available to that Jinja pass — `bindings`, `space.variables`,
`run_metadata`, and filters like `short_hash` — is documented in the
[build.yaml reference](https://github.com/ibm-granite/granite.build/blob/main/docs/builds/build-yaml-reference.md).

---

## 10. Assorted gbcli facts *(verified)*

| Symptom | Cause |
| --- | --- |
| `Push and register with store 'lh' does not support artifact type 'dataset'. Use store 'hf' instead.` | Push training data as `--type fileset --store lh`. A fileset is the right shape anyway: a directory the step reads `.jsonl` files out of. |
| `Tag name can only contain alphanumeric characters, underscores, and hyphens` | `--tag a,b` is documented as accepting a comma-separated list; gbserver rejects the comma. Pass `--tag` once per tag. |
| Submit rejected over `save_strategy` | The step's `save_strategy` validator requires `save_strategy` (+ `save_steps` when it is `steps`) once you declare the `intermediate_checkpoint_with_optimizer_state` output. Declaring `save_strategy` *without* that output is only a warning. |
| `json.JSONDecodeError` parsing `--format json` output | gbcli interleaves ANSI progress bars with the payload. Strip ANSI and carve out the outermost `{}`/`[]`. |
| `❌ There is already an artifact with the uri lh://… in space public!`, exit 1 | `gb artifact push` **rejects a duplicate name outright** — there is no upsert and no `--force`. With a content-addressed name this rejection carries no information (the bytes are identical by construction), but it is still a hard failure. The message quotes the URI you wanted, so read it out of the error, or find it with `gb artifact list`. Expect this on any shared space where the corpus is deterministic. |
| `Target 'x' Input 'y': the input URI a.b is invalid: Unknown URI scheme git uri: a.b` | A cross-target reference is `binding: <target>.<output>`, **not** `uri:`. Note that `gb template describe` renders these as `uri:` in its listing, which is misleading; `gb build init --from-template` emits the correct `binding:`. |
| `RuntimeError: size mismatch, got input (N), mat (Nx2560), vec (128451840)` on every rank, in `F.linear` under `fully_sharded_data_parallel.py` *(verified)* | **A LoRA run that adds a token cannot use more than one GPU on this step.** Above one GPU the step enables FSDP (next row), which shards the `lm_head`/embedding matrix — but the token the step adds forces those modules into `modules_to_save`, where they are used as ordinary `Linear` layers that need the *whole* matrix. The arithmetic identifies it unambiguously: `vec` is `128451840`, and `100353 × 2560 = 256903680`, exactly twice that, so `F.linear` is being handed one rank's half. To confirm it on your own model, divide the reported `vec` by the hidden size and compare against `len(tokenizer)` — a factor of exactly `num_gpus` is this bug. Established by running one config at one GPU and two, changing nothing else: the first trains, the second dies in the first forward pass. No accumulation setting fixes it; it is not a batch-size problem. Stay at one GPU, or drop the added token. |
| Raising `num_gpus_per_node` above 1 changes the parallelism strategy, not just the device count *(verified)* | At `num_gpus_per_node: 2` the `tuning` step builds an `accelerate launch` with `--use_fsdp`, `--fsdp_sharding_strategy="HYBRID_SHARD"`, `--fsdp_state_dict_type="FULL_STATE_DICT"` and `TRANSFORMER_BASED_WRAP` — none of which you wrote. You are on FSDP, not DDP. Three consequences: the row above, no bit-comparability with a single-GPU baseline, and `FULL_STATE_DICT` being the default the stock templates explicitly warn is **unsupported for MoE models** (use `SHARDED_STATE_DICT` there, via `fsdp_config`). Read the resolved command back before trusting any multi-GPU run: `gb build log <BUILD_ID> --runner --all` prints it in full, and it is the only place the added flags are visible. |
| A step that runs a model is ~20× slower than it should be, and still exits 0 | It has no `compute_config`, so it took the step default rather than a GPU. Measured on the `fm-eval` step: **54 s/sample** for a 3B with no `compute_config` (the stock templates omit it), **3.19 s/sample** with `num_gpus_per_node: 1`. Nothing fails, so this is invisible unless you look at throughput. Set it explicitly on every step that loads a model. |
| An `fm-eval` benchmark scores 0.0 on most tasks for a healthy model | Likely the benchmark, not the formatting. `example_simple_inference` is an *example*: against a triage-tuned Granite 4.2 3B, four of its six classification tasks score 0.0 and its generative task lands rougeL ≈ 0.02, reproduced across two runs. It is worth knowing that `unitxt_overwrite_format` with `formats.chat_api_with_tokenizer_chat_template` — which the step docs recommend for a local model with a tokenizer chat template — made this *worse* in an A/B, taking the six classification scores from `{0, 0, 0.7, 0.5, 0, 0.3}` to `{0, 0, 0, 0.7, 0, 0}`. Reach for `benchmark_name` or `filter_by_datasets` before reaching for the formatter, and treat any single benchmark's absolute level as uncalibrated until you have a base-vs-tuned pair on it. |

Outputs worth declaring: `final_checkpoint` (the adapter), and
`intermediate_checkpoint_with_optimizer_state` if you want resumable checkpoints.
`tuned_checkpoint` is deprecated and the validator says so.

For the flags behind these, see the
[gb CLI reference](https://github.com/ibm-granite/granite.build/blob/main/docs/cli/gb-cli-reference.md).
The rows above are cases where observed behaviour and documented behaviour differ, which is
why they are recorded here rather than left to that reference.

---

## 11. Verify the loss mask before you book a GPU

Every claim above is checkable on a laptop with only the tokenizer — no weights, no
cluster. That check costs seconds and catches the two failure modes that are otherwise
invisible until you wonder why an adapter got *worse*.

```bash
python -m src.triage.preflight
```

It reads `max_seq_length` and `conversation_column` out of the build YAML you are about to
submit, so what it proves is what will run — a preflight against a parallel config file can
pass while the cluster uses different numbers.

```
prompt tokens       : 458
response tokens     : 291
mask is contiguous  : True
prompt ends with    : '<|im_start|>assistant\n<think>\n' -> True
reasoning in loss   : True
prefix property     : holds
```

The four lines that matter:

- **`prompt ends with … <think>\n`** — the boundary landed on the prefilled tag, so the
  model is not asked to learn a token the template always supplies.
- **`reasoning in loss: True`** — `</think>` is inside the response span.
- **`mask is contiguous: True`** — one leading masked block. A hole in the middle on
  single-turn data means the arithmetic slipped.
- **`prefix property: holds`** — §4 did not bite.

Roll your own against any Granite checkpoint and any conversation shape:

```python
from transformers import AutoTokenizer
from src.triage.gb_masking import check_prefix_property, mask_chat_example

tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b")
print(check_prefix_property(tok, messages))          # [] means the mask is trustworthy
ex = mask_chat_example(tok, messages, max_seq_length=4096)
print(tok.decode(ex.loss_ids))                       # exactly what earns a gradient
```

`mask_chat_example` is a faithful reimplementation of the step's handler, and
`tests/test_template_parity.py` asserts it token-identical to the real one whenever
`fms-hf-tuning` is importable.

---

## 12. Version pinning *(verified)*

| Constraint | Why |
| --- | --- |
| `transformers >= 4.57.1` | Granite 4.2's `config.json` uses the `rope_parameters` / `dtype` keys. |
| `transformers < 5.0` **locally** | transformers 5.x changed `apply_chat_template(tokenize=True, return_tensors="pt")` to return a `BatchEncoding` instead of a tensor. The step's handler calls `.clone()` on the result and dies with a bare `AttributeError`. |
| Do **not** resolve `fms-hf-tuning`'s pins on a laptop | 3.1.0 pins `transformers <= 4.55.4`, `torch < 2.9`, `peft == 0.18.0rc0`. Those are for the cluster image. Install it `--no-deps` if you want the parity test to run. |

The transformers-5 incompatibility is a *local* hazard only — the step's container brings
its own stack, and Granite 4.2 builds run there today. It matters because it decides
whether you can execute the real handler while verifying. This repo's reimplementation
handles all three return shapes, so preflight works either way.
