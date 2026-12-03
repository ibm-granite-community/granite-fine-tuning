# Granite 4.2 in Axolotl: tips, traps and verification recipes

General notes for fine-tuning any `ibm-granite/granite-4.2-*` model with
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl). Nothing here is specific to a
particular task or dataset.

Written against **Axolotl v0.18.0** and the **2026-08-25 revision** of the Granite 4.2
checkpoints. Items marked *(verified)* were executed against the real tokenizer, read
directly out of the Axolotl source, or **measured on a real training run**; items marked
*(guidance)* are reasoning or planning estimates. Re-run the snippets in
[§9](#9-verification-recipes) after any upgrade — several traps below are version-sensitive
by nature.



## 1. The one-minute version

| Do | Don't |
| --- | --- |
| `chat_template: tokenizer_default` (§3) | `chat_template: chatml` — looks right, breaks the mask *and* the saved template |
| Put `<think>…</think>` in your target text (§4) | Expect Axolotl to add reasoning for you |
| Keep the delimiters `<think>\n` … `\n</think>\n\n` (§4) | Mix `content` and `reasoning_content` routes — different separator |
| `adapter: qlora` + `load_in_4bit: true` (§7) | Hand-build a `BitsAndBytesConfig`; Axolotl already does nf4 + double quant |
| Verify the mask before training (§9.2) | Assume `train_on_inputs: false` implies the reasoning is trained |
| State `attn_implementation` (§7.2) | Inherit a kernel — SDPA's backward NaNs this checkpoint on older `transformers`, silently |
| Leave `train_on_eos: turn` (§5) | `none` — the adapter never learns to stop |
| Let Axolotl pin the whole stack (§8) | Add your own `transformers`/`peft` pins |
| Name `lora_target_modules` explicitly (§2) | Assume a rename upstream would error |
| Scale `gradient_accumulation_steps` by GPU count (§7.1) | Reuse a 1-GPU config on N GPUs and expect the same recipe |
| Count `grad_norm: nan` steps (§7.1) | Trust a final `train_loss` that NaNs averaged into |
| Benchmark the thinking mode you will serve (§4) | Assume `enable_thinking=False` still works on a reasoning-trained adapter |

### 1.1 A complete config to start from

If you already run Axolotl, this is the whole answer: a rank-32 4-bit QLoRA SFT config for
`granite-4.2-3b` that trains reasoning into the loss. Point the dataset at your own JSONL and
it runs. **Only the five lines marked `# GRANITE` differ from what you would write for any
other instruct checkpoint** — everything else is ordinary Axolotl.

```yaml
base_model: ibm-granite/granite-4.2-3b
trust_remote_code: true

# GRANITE: use the checkpoint's own Jinja template. Also Axolotl's default, so this line
# is documentation rather than configuration -- but see §3.1 for why naming `chatml`
# instead is the tempting wrong answer.
chat_template: tokenizer_default

# GRANITE: state a kernel rather than inheriting one. SDPA's backward pass emits
# non-finite gradients for this checkpoint on some transformers versions, and the failure
# is silent (loss 0, grad_norm nan, exit 0). `eager` cannot hit it on any version; `sdpa`
# is faster where it is healthy. An unset key is invisible in Axolotl's config dump, so
# nothing in your logs records which one ran. See §7.2.
attn_implementation: eager

load_in_4bit: true
adapter: qlora
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
# GRANITE: the seven projections present at every layer in all three sizes.
# `lora_target_linear: true` finds the same set; naming them means a rename upstream
# fails loudly instead of silently training fewer modules (§2).
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

datasets:
  - path: data/train.jsonl
    ds_type: json
    type: chat_template
    field_messages: messages
    roles_to_train:
      - assistant
    # GRANITE: `none` here produces an adapter that never emits <|im_end|> and so never
    # stops. `turn` is the default; set it explicitly because the failure is expensive
    # and invisible until you generate (§5).
    train_on_eos: turn
val_set_size: 0.05

sequence_len: 4096
train_on_inputs: false        # loss on assistant turns only
sample_packing: false         # supported; changes what a step means, so re-tune the batch

output_dir: ./outputs/granite-qlora
logging_steps: 5
save_steps: 200
save_safetensors: true

micro_batch_size: 1
gradient_accumulation_steps: 8
num_epochs: 3
learning_rate: 1.0e-4
optimizer: adamw_torch
lr_scheduler: cosine
warmup_ratio: 0.03
weight_decay: 0.01
max_grad_norm: 1.0
bf16: true                    # also the 4-bit compute dtype
gradient_checkpointing: true
seed: 17
```

**The sixth thing, which is not a config line at all.** Reasoning has to be *in your data* —
Axolotl will not add it. Each assistant turn's content is
`<think>\n{reasoning}\n</think>\n\n{answer}`, and those delimiters are a contract, not a
suggestion (§4). Then verify the mask before you spend a GPU:

```bash
axolotl preprocess your-config.yaml --debug
```

Granite prefills the opening `<think>`, so the correct mask has that tag **outside** the
trained span with the reasoning body and `</think>` inside it. [§9.2](#92-the-loss-mask--is-the-reasoning-actually-being-trained)
is what to look for; [§3.2](#32-trap-b--the-mask-comes-from-a-render-diff-verified) is why it
comes out that way. Multi-GPU changes your effective batch rather than just your speed
([§7.1](#71-multi-gpu-world_size-multiplies-your-effective-batch-verified)), and a reasoning-trained
adapter behaves unpredictably with thinking suppressed
([Trap E′](#trap-e--a-reasoning-trained-adapter-degrades-when-you-suppress-thinking-verified))
— those two are what most often surprise people who got the config right.

---

## 2. Family facts *(verified)*

All three sizes are **dense** `GraniteForCausalLM` — no MoE, no Mamba/hybrid layers — so
one recipe covers the family.

| | 3b | 8b | 30b |
| --- | --: | --: | --: |
| Layers | 40 | 40 | 64 |
| Hidden | 2560 | 4096 | 4096 |
| Attn heads / KV heads | 40 / 8 | 32 / 8 | 32 / 8 |
| Intermediate | 8192 | 12800 | 32768 |
| `rope_theta` | 1e7 | 1e7 | **5e7** |

Shared across all sizes: `vocab_size` **100352**, `max_position_embeddings` **131072**,
bf16 weights, Apache-2.0.

`rope_theta` is **not** shared, despite an earlier revision of this table listing it as
such: 30b uses 5e7 where 3b and 8b use 1e7. It is the one number here that does not
generalize between sizes, so do not copy a rope setting across a size change. Every row
above was read from the published `config.json` of all three sizes.

**The chat templates are byte-identical across 3b/8b/30b** (same md5), so a template
verified on 3b is correct for 8b and 30b. Use the 3b tokenizer for fast local checks — it
is a few MB and needs no GPU.

### Tokenizer

Granite 4.2 uses **ChatML**, not Granite 3.x role markup.

| Token | ID | Single token? |
| --- | --: | --- |
| `<\|im_start\|>` | 100256 | yes |
| `<\|im_end\|>` | 100257 | yes (this is `eos`) |
| `<think>` | 100274 | yes |
| `</think>` | 100275 | yes |
| `<tool_call>` / `</tool_call>` | 100270 / 100271 | yes |
| `<\|start_of_role\|>` | — | **no — 9 BPE pieces** |
| `<function=`, `<parameter=`, `</parameter>` | — | no (~3 tokens each) |

Two consequences:

- `eos_token` is already `<|im_end|>`, so you need **no** `special_tokens:` block and no
  `eot_tokens:` override. Axolotl defaults `eot_tokens` to the eos token and validates
  that it is a single token — which it is.
- `tokenizer.encode("") == []` — **no BOS or EOS is auto-added.** Use
  `add_special_tokens=False` when you tokenize an already-templated string.

### LoRA target modules *(verified against the checkpoint's safetensors index)*

Standard LLaMA-style naming, present at every layer in all three sizes:

```
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

`lora_target_linear: true` finds the same seven. Naming them explicitly is worth the four
extra lines: a rename upstream then fails loudly instead of quietly training fewer
modules. Confirm against the index rather than assuming (§9.4).

---

## 3. The template: the default is right, and that is not obvious

Granite 4.2 **prefills the opening think tag**. With thinking enabled, the generation
prompt ends:

```
<|im_start|>assistant\n<think>\n
```

and with thinking suppressed:

```
<|im_start|>assistant\n<think></think>
```

The model therefore never generates `<think>` — it generates reasoning, then `</think>`,
then the answer. Under Axolotl this fact does *not* break the template, because
`chat_template: tokenizer_default` (the default) hands Granite's own Jinja template
straight to the prompt strategy. Template parity with inference is free.

It does, however, shape the loss mask. Read §3.2 before you trust it.

### 3.1 Trap A — `chat_template: chatml` *(verified)*

Granite 4.2 *is* ChatML, so selecting Axolotl's bundled `chatml` template feels like the
precise, explicit thing to do. For single-turn data it even produces **byte-identical
training text**. It is still wrong, for two reasons that show up in different places.

Axolotl's `chatml.jinja` is bare:

```jinja
{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}
```

1. **It pulls the prefilled `<think>` into the loss span.** See §3.2 for the mechanism.
2. **It overwrites the chat template saved beside your adapter.** `loaders/tokenizer.py`
   does, unconditionally, `if cfg.chat_template: tokenizer.chat_template = <selected>`.
   That tokenizer is saved into `output_dir`. Serve from there and your prompts no longer
   prefill `<think>`, and `enable_thinking` / `reasoning_effort` are gone — the template
   that understood them has been replaced by ten lines of bare ChatML.

The second failure is the expensive one, because it appears at serving time, long after
training looked fine.

### 3.2 Trap B — the mask comes from a render diff *(verified)*

`ChatTemplateStrategy.find_turn` does not parse the template. It renders the conversation
twice — once with the real content, once with the content replaced by the literal string
`[[dummy_message]]` — and diffs the token sequences from both ends. The span between the
first and last difference is trainable.

Granite's template prepends `<think></think>` to any assistant content containing neither
think tag. `[[dummy_message]]` contains neither. So:

```
probe : <|im_start|>assistant\n<think></think>[[dummy_message]]<|im_end|>\n
real  : <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>\n
                               ^^^^^^^^ shared              suffix shared ^^^^^^^^^^
```

The common prefix ends right after `<think>`; the common suffix starts at `<|im_end|>`.
Three consequences:

1. **The prefilled `<think>` is excluded from the loss.** Correct — at inference it comes
   from the prompt.
2. **The reasoning and its closing `</think>` are included.** This is the whole point of
   the fine-tune, and it needs no configuration.
3. **The span starts one token early**, on the `\n` after `<think>`. Harmless — that
   newline is prefilled too, so the extra supervision is never exercised — but it is why
   your trained-token count is one higher than a hand count. Don't go hunting for it.

With `chatml`, the probe injects nothing, the prefix ends at `assistant\n`, and `<think>`
lands inside the span. That is (1) lost.

None of this raises. Print the mask (§9.2).

### 3.3 Multi-turn: `truncate_history_thinking` *(verified in the template, guidance in use)*

Granite's template takes `truncate_history_thinking`, default **true**: reasoning is
stripped from assistant turns *before the last user message* and replaced with an empty
`<think></think>`. For single-turn data this is inert. For multi-turn data it means
historical CoT is not in your training text — usually what you want, since reasoning from
earlier turns is rarely worth the context budget or the supervision.

If you want it kept, pass it through:

```yaml
chat_template_kwargs:
  truncate_history_thinking: false
```

Then re-verify the mask: `find_turn` diffs *whole-conversation* renders, so a template
flag that changes earlier turns changes the boundaries of later ones. *(guidance —
verified for single-turn only in this repo.)*

---

## 4. Getting reasoning into the loss

Axolotl will not invent reasoning. Put it in your data:

```
<think>\n{reasoning}\n</think>\n\n{answer}
```

and it lands in the trained span for the reasons in §3.2. `train_on_inputs: false` masks
the system and user turns; it does **not** mask anything inside the assistant turn.

### Trap C — `reasoning_content` is a *different* target *(verified)*

Axolotl also reads reasoning from a separate field (`field_thinking`, default
`reasoning_content`), and Granite's template supports it. But the two routes do not
produce the same string:

| Route | Rendered assistant turn |
| --- | --- |
| think tags inside `content` | `<think>\n{r}\n</think>\n\n{answer}` |
| separate `reasoning_content` | `<think>\n{r}\n</think>\n{answer}` |

One newline versus two. Either is self-consistent — pick one, and make your inference-side
expectations match. What you must not do is build half your corpus each way, or train with
one and post-process with the other.

`split_thinking: true` on the dataset entry moves think-tagged content into
`reasoning_content` for you, which means **turning it on silently changes your training
target's separator**. Its docstring says "for Qwen3 template only"; the code is generic,
but the warning is there for a reason.

### Trap D — the reasoning-detection regex *(verified)*

Because the opening tag is prefilled, a completion looks like:

```
1. First step...
2. Second step...
</think>

The answer.
```

`re.search(r"<think>(.*?)</think>", completion)` therefore **matches nothing, even on
perfect output.** Any "does it reason?" metric built that way reports 0%. Split on the
closing tag instead:

```python
def extract_reasoning(
    completion: str, think_prefilled: bool = True
) -> tuple[bool, str]:
    """-> (properly_closed_and_nonempty, reasoning_text)"""
    if think_prefilled:
        body = completion.lstrip()
        if body.startswith("<think>"):  # some checkpoints re-emit it
            body = body[len("<think>") :]
        if "</think>" not in body:
            return False, body.strip()  # opened by prompt, never closed
        reasoning = body.split("</think>", 1)[0].strip()
        return bool(reasoning), reasoning
    # full assistant turn: require both tags
    if "<think>" not in completion:
        return False, ""
    after = completion.split("<think>", 1)[1]
    if "</think>" not in after:
        return False, after.strip()
    reasoning = after.split("</think>", 1)[0].strip()
    return bool(reasoning), reasoning
```

When you compare thinking-on against thinking-off, pass `think_prefilled=False` for the
suppressed arm — its prompt already closed the block, so an absent `</think>` is correct
rather than a truncation. Conflating the two makes a suppressed run look 100% truncated.

### At inference time

The tokenizer's own template takes the switches:

```python
tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True)
# ...assistant\n<think>\n            -> model reasons, then emits </think>

tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
# ...assistant\n<think></think>      -> model answers immediately
```

Also supported: `reasoning_effort="low"` (equivalently `low_effort=True`), which appends
the literal string `\n\n{reasoning effort: low}` **to the last user message**
*(verified)*. If you want a fine-tune to respond to that control, replicate the suffix in
your training data.

To train a **non-reasoning** Granite 4.2, keep `<think>` out of your targets. The template
then prepends `<think></think>` itself — and because the probe render does the same, that
empty block falls *outside* the trained span, so the model is not taught to produce it.
That is the behaviour you want, and it is automatic. *(verified via the render diff;
guidance on the training outcome.)*

### Trap E′ — a reasoning-trained adapter degrades when you suppress thinking *(verified)*

`enable_thinking=False` is a template switch, not a capability switch, and an adapter trained
only on think-block targets is **off-distribution** the moment you flip it. Measured on a
rank-32 QLoRA over granite-4.2-3b, 60 samples, strict JSON schema, across **three runs of one
unchanged recipe**:

| arm | JSON validity | failure modes |
| --- | --: | --- |
| tuned, `enable_thinking=True` | **100.0%** every run | `{'OK': 60}` |
| tuned, `enable_thinking=False` | **70.0% / 1.7% / 96.7%** | 42, then 1, then 58 of 60 parsing |
| **base**, `enable_thinking=False` | **100.0%** every run | `{'OK': 60}` |

The in-distribution rows are stable to the digit. The middle row spans **95 points**, and it
straddles the base model: twice the fine-tune made the suppressed mode markedly *worse* than
not tuning at all, once markedly *better*. So the trap is not "the adapter regresses" — it is
that **the suppressed-thinking path is untrained, and untrained behaviour is arbitrary, not
merely degraded.** The failure, when it fails, is not malformed JSON but no JSON object at all.

Mean latency tells you which way a given run fell, and the mechanism is the same either way:
rambling to the token cap (long latency, almost nothing parses) or answering at once (short
latency, nearly everything parses). Watch that column when you measure.

Three practical consequences:

- **If you need both modes, put both in the training data.** Mix think-block and
  empty-think targets, in whatever ratio matches your serving mix.
- **Benchmark the mode you will serve, more than once.** A single-arm evaluation with thinking
  on would have reported a flawless adapter and hidden the other mode entirely; a single
  *good* reading of the other mode is equally uninformative.
- **Do not derive a thinking-cost ratio from that arm.** Latency with thinking on is stable,
  but the no-think arm's is not, so the ratio between them inherits the instability — the same
  recipe produced roughly 1.1×, 1.4× and 3.6× across the three runs. An earlier revision of
  this section quoted the first of those as the cost of reasoning for a tuned adapter.

The mirror-image measurement is the reason to bother reasoning at all: with thinking **on**, the
*base* model loses nearly all its validity (a few percent against 100%), because it reasons past
its token budget and never closes `</think>`. So reasoning is catastrophic for the base model
and free for the adapter — but only in the mode the adapter was trained for.

---

## 5. Train on outputs only, and remember the terminator

```yaml
train_on_inputs: false        # default; loss on assistant turns only
datasets:
  - path: ...
    type: chat_template
    roles_to_train: [assistant]   # default
    train_on_eos: turn            # default
```

All three are Axolotl's defaults for this strategy; set them anyway, because the failure
modes are silent:

- `roles_to_train` without `assistant` trains nothing. Axolotl logs a warning that the
  last turn is untrainable and carries on.
- `train_on_eos: none` never trains `<|im_end|>`, and the adapter does not learn to stop.
  `turn` trains it at the end of every trainable turn, which is what you want.
- `train_on_eot` defaults to whatever `train_on_eos` is. Setting them to different values
  while the eos token is also in `eot_tokens` is a hard error, so you will find out.

---

## 6. Tool calling works — because you are using Granite's own template *(verified)*

Granite 4.2's wire format is nested XML-ish:

```
<tool_call>
<function=get_weather>
<parameter=city>
Berlin
</parameter>
</function>
</tool_call>
```

Nothing generic emits that shape — the `<tool_call>` wrapper is common, but the nested
`<function=…>` / `<parameter=…>` body is Granite's own. Under Axolotl the question does not
arise: `chat_template: tokenizer_default` means Granite's Jinja renders `tools` and
`tool_calls` in Granite's format, and Axolotl passes a dataset entry's `tools` field
through to it. So tool-calling SFT needs no custom formatter — but if you switch away from
`tokenizer_default`, you lose this too, and a model fine-tuned on a mismatched format
learns something no Granite-side parser will read.

Two caveats:

- The template's tool-call branch prepends `<think></think>` when the assistant message
  has no think tags, exactly as the plain branch does — so the mask logic of §3.2 carries
  over, but verify it rather than assuming, since tool-call rendering also appends a
  trailing `\n` the plain branch does not. *(guidance — not exercised in this repo.)*
- `<tool_call>` / `</tool_call>` are single tokens; `<function=` and `<parameter=` are
  about three each. Fine — just don't assume they are special.

Granite 4.2's template has **no** `documents` / RAG / citation branch *(verified)* —
retrieved context goes in the system or user turn like any other text.

---

## 7. QLoRA and quantization

```yaml
load_in_4bit: true
adapter: qlora
bf16: true                    # also the 4-bit compute dtype
gradient_checkpointing: true
```

That is the whole config. Axolotl builds the `BitsAndBytesConfig` for you *(verified in
`loaders/model.py`)*:

```python
{
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": cfg.torch_dtype,
    "bnb_4bit_quant_storage": torch.bfloat16,
}
```

- There is no `quantization_type` / `double_quantization` key to set — nf4 and double
  quantization are unconditional on this path. Use `bnb_config_kwargs:` only to deviate.
- `adapter: lora` with `load_in_4bit: true` builds **no** 4-bit config; the flag is
  ignored and you silently get bf16 LoRA at twice the memory. Axolotl's schema rejects
  `load_in_4bit` with no adapter at all, but not this combination.
- `bf16: true` is not only a training-precision flag here — it *is* the 4-bit compute
  dtype. Leaving it off gives you fp32 compute over 4-bit weights.
- bitsandbytes is **not NVIDIA-only**: 0.49.x documents 4-bit QLoRA across CUDA, AMD
  ROCm, Intel XPU, Intel Gaudi (partial) and CPU, but maturity varies by backend — check
  its [install matrix](https://huggingface.co/docs/bitsandbytes/main/en/installation).
  Where 4-bit is unavailable, drop to `adapter: lora` with `load_in_4bit: false`.
- Granite ships pre-quantized `-fp8`, `-mxfp4` and `-nvfp4` variants. For LoRA, prefer
  quantizing the bf16 base yourself — adapter support over pre-quantized checkpoints is
  patchier. *(guidance)*
- `optimizer: adamw_bnb_8bit` is the cheapest further memory saving, since bitsandbytes
  is already installed. Axolotl's default is `adamw_torch_fused`.

**Sample packing** is available (`sample_packing: true`); sdpa, eager, flash-attn-2 and
flex-attention all decontaminate packed samples in 0.18.0, so you are not forced onto
flash-attn. It changes what a training step means, so re-tune the effective batch size if
you enable it.

Single-GPU figures for rank-32 QLoRA, 4-bit, `micro_batch_size: 1` + grad-accum, gradient
checkpointing on, `sequence_len: 4096`. The 3b row is **measured** (H100, Axolotl 0.18.0);
the others remain estimates — measure your own. Context length dominates past ~8k.

| | Peak allocated | Reserved | Notes |
| --- | --- | --- | --- |
| 3b | **4.7 GiB** | 5.12 GiB | *(verified)* — 62,259,200 trainable params, 1.67% of 3.72B |
| 8b | ~16-20 GB | | *(guidance)* |
| 30b | ~40+ GB | | *(guidance)*, or shard it |

The 3b measurement came in well under the ~10-12 GB previously estimated here, which is worth
knowing before you size a node: an 8 GB card is enough for the 3b recipe.

Also measured on 3b, for planning: **~1.6 s/step** at effective batch 8 on 2×H100
(0.60 steps/s), ~650-750 trainable tokens/s/GPU, and a rank-32 adapter over all 7 projections
lands at **249 MB** on disk (fp32 — roughly 4 bytes × 62.3M params, so don't size your
artifact store off the 4-bit base).

### 7.1 Multi-GPU: `world_size` multiplies your effective batch *(verified)*

Multi-GPU needs no separate launcher: `axolotl train cfg.yaml` goes through
`accelerate launch` by default, with `--launcher torchrun` and `--launcher python` as
alternatives. Nothing about Granite 4.2 requires a custom entrypoint, since no template has
to be registered in-process before argument parsing.

**But "the command still works" is not "the config still means what it said."** Axolotl's
effective batch is:

```
micro_batch_size x gradient_accumulation_steps x world_size
```

A config tuned to effective batch 8 on one GPU trains at **8N on N GPUs**, with the learning
rate you chose for 8. Nothing warns you — the job succeeds, the loss falls, and the recipe you
validated is not the recipe you ran. Confirmed on a real 2-GPU job: `micro=1 x grad_accum=4 x
gpus=2 = effective 8` only because the accumulation was scaled down deliberately.

Scale `gradient_accumulation_steps` inversely to the GPU count:

| GPUs | `micro_batch_size` | `gradient_accumulation_steps` | Effective |
| --: | --: | --: | --: |
| 1 | 1 | 8 | 8 |
| 2 | 1 | 4 | 8 |
| 8 | 1 | 1 | 8 |

Two consequences that bite in practice. **A step count that looks stable isn't**: holding the
effective batch fixed is also what keeps the optimizer-step count constant, so a "same config,
more GPUs" run silently gets fewer steps and a shorter schedule. And **shrinking the input for
a smoke test compounds with this** — frameworks generally require the sample count to reach at
least one global batch, so a small `max_steps` or a truncated corpus on many GPUs can yield
*zero* optimizer steps and a job that exits 0 having trained nothing. Assert a nonzero step
count in the log before believing a fast success.

### 7.2 Trap O — state your attention kernel, or inherit an invisible one *(verified)*

**SDPA's backward pass emits non-finite gradients for granite-4.2-3b on `transformers`
≤ 5.6.0.** Isolated by single-GPU probes varying one thing at a time: sdpa diverges, eager
trains, and removing gradient checkpointing or switching to fp32 changes nothing — so it is
the kernel, not the memory saving or the dtype. `granite-3.1-2b` is unaffected in the same
environment, which makes it checkpoint-specific rather than a broken stack.

Two things make this worse than an ordinary bad default.

**The failure is silent.** No exception, no warning. The loss reads `0` rather than `nan`,
because HF's `logging_nan_inf_filter` (default true) substitutes the running mean for a NaN
step — so the tell is `grad_norm: nan`, not the loss (§7.1, Trap N). Training then saves a
normal-looking adapter and **exits 0**. Benchmarked, that adapter can score worse than the
un-tuned base.

**Under Axolotl the kernel you got is unrecorded.** Axolotl has no attention banner of its
own, and it dumps its resolved config through `model_dump(exclude_none=True)`, so a key nobody
set is *omitted* rather than shown as null. `normalize_attn_implementation` also strips the
legacy per-kernel booleans after mapping them. The consequence: grep a training log of a
config that named no kernel for `attn_implementation`, `sdp_attention`, `eager_attention` and
`flash_attention` and you get **nothing at all** — no artefact of that run says which backward
pass computed its gradients.

So state it:

```yaml
attn_implementation: eager      # or sdpa, if your transformers is above the affected band
```

`attn_implementation` is the canonical key in 0.18.0. The per-kernel booleans still work but
are deprecated — each warns, is rewritten to the equivalent `attn_implementation` value and
stripped — and setting both forms raises rather than picking one.

Which value: `eager` cannot reach this failure on any version. `sdpa` is healthy well above
the affected band — Axolotl 0.18.0's own pin (`transformers==5.14.1`) is above it — but that
makes SDPA's safety a property of your pin rather than of the kernel, so a downgrade
reintroduces the bug. Choose eager unless you are willing to re-probe on every dependency
bump. flash-attn-2 avoids it too, if you have a build: the prebuilt wheels lag the newest
torch, so ask for it only where a source build (which needs `nvcc`) is acceptable.

**Do not assume eager costs you throughput — measure it.** The reflex is to treat eager as the
slow fallback, and at long context with large batches it generally is. But a controlled A/B of
this recipe (rank-32 QLoRA, `sequence_len: 4096`, `micro_batch_size: 1`, gradient checkpointing
on, 2 GPUs) found the two kernels within run-to-run noise of each other, with eager marginally
ahead. At that shape the attention matrices are small relative to everything else, and
gradient checkpointing is recomputing them anyway. Time your own configuration before paying
for SDPA's risk with a throughput argument that may not apply to it.

---

## 8. Version pinning *(verified)*

Axolotl pins its entire stack with `==`. From `axolotl==0.18.0`'s metadata:

| Package | Pin |
| --- | --- |
| `torch` | `>=2.11.0,<=2.12.1` |
| `transformers` | `==5.14.1` |
| `peft` | `==0.19.1` |
| `accelerate` | `==1.13.0` |
| `datasets` | `==4.8.4` |
| `trl` | `==1.8.0` |
| `bitsandbytes` | `==0.49.1` |
| `pydantic` | `==2.12.5` |

So: **do not add your own `transformers` / `peft` / `accelerate` pin.** A second pin does
not narrow the resolution, it breaks the install. If you are used to trainers that ship
*ranges* and expect you to supply a model-compatible `transformers` bound, unlearn that
here. Granite 4.2 needs `transformers >= 4.57.1` for the `rope_parameters` / `dtype` config
keys, which Axolotl's pin clears by a wide margin — nothing extra is required.

Pin Axolotl itself to an exact release, not `main`: the boundary-diff mechanism in
`prompt_strategies/chat_template.py` is an implementation detail, and §3.2 depends on it.

Note the **torch ceiling**. `torch>=2.13` is outside the supported range, so a sandbox or
image built around newer torch cannot host Axolotl 0.18.0 without downgrading. Install
torch from your vendor's index *within* that range first, then Axolotl.

---

## 9. Verification recipes

All CPU-only and tokenizer-only except §9.2's authoritative form, which needs Axolotl
installed. None needs model weights.

### 9.1 Template parity — is the training text a prefix-extension of the prompt?

The load-bearing invariant. Under `tokenizer_default` this should hold by construction,
which is exactly why it is worth asserting: it is the thing that silently stops being
true when something upstream changes.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b")

s, u = "You are helpful.", "Why is the sky blue?"
a = "<think>\nRayleigh scattering.\n</think>\n\nShorter wavelengths scatter more."
msgs = [{"role": "system", "content": s}, {"role": "user", "content": u}]

full = tok.apply_chat_template(
    msgs + [{"role": "assistant", "content": a}],
    add_generation_prompt=False,
    tokenize=False,
)
gen = tok.apply_chat_template(
    msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True
)

assert gen.endswith("<|im_start|>assistant\n<think>\n")
assert full.startswith(gen), "inference prompt is not a training prefix"
assert f"<|im_start|>assistant\n{a}<|im_end|>\n" in full, (
    "content was not passed through"
)
print("template parity OK")
```

### 9.2 The loss mask — is the reasoning actually being trained?

**Authoritative form**, with Axolotl installed:

```bash
axolotl preprocess config.yaml --debug
```

That prints each token with its label, colourised. What you are checking:

- the system and user turns are masked,
- the reasoning **and** `</think>` are unmasked,
- the opening `<think>` is **masked**,
- `<|im_end|>` is unmasked.

**Without Axolotl** (CPU, tokenizer only) you can reproduce its boundary search directly.
This is what `src/triage/ax_template.py` does, and it is worth having because it runs
anywhere:

```python
DUMMY = "[[dummy_message]]"  # the literal Axolotl substitutes


def find_turn(tok, turns, i):
    enc = lambda m: tok.apply_chat_template(m, tokenize=True, return_dict=False)
    dummy = enc(list(turns[:i]) + [{"role": turns[i]["role"], "content": DUMMY}])
    full = enc(turns[: i + 1])
    n = min(len(dummy), len(full))
    start = next(k for k in range(n) if dummy[k] != full[k])
    end = next(
        len(full) - k
        for k in range(n)
        if dummy[len(dummy) - 1 - k] != full[len(full) - 1 - k]
    )
    return start, end


start, end = find_turn(tok, msgs + [{"role": "assistant", "content": a}], 2)
span = tok.decode(
    tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": a}], tokenize=True, return_dict=False
    )[start:end]
)
assert "</think>" in span, "reasoning is NOT in the loss span"
assert "<think>" not in span, "the prefilled opening tag is in the loss span"
```

Keep both. The Axolotl form is the truth; the local form is the one you can run before
you have an environment.

**The two agree — verified 2026-09-02, Axolotl 0.18.0, granite-4.2-3b.** The same example run
both ways gives identical figures: 749 total tokens, 291 trained, reasoning in the span, the
prefilled `<think>` outside it, `<|im_end|>` inside. `axolotl preprocess --debug` labels every
system and user token `-100`, as expected. So the local reimplementation is faithful for the
single-turn case and you can trust it before you have a GPU. Two caveats: this was checked
for **single-turn** data only (multi-turn adds `truncate_history_thinking`, §3.3), and the
agreement is a fact about 0.18.0 — re-run the authoritative form after any upgrade, because
`find_turn` is an implementation detail, not a public API.

### 9.3 Is the probe still getting an empty think block?

The single upstream behaviour §3.2 rests on. If a Granite template revision stops
prepending `<think></think>`, the mask changes and nothing errors:

```python
probe = tok.apply_chat_template(
    [{"role": "assistant", "content": "[[dummy_message]]"}], tokenize=False
)
assert "<think></think>[[dummy_message]]" in probe
```

### 9.4 Do my LoRA targets exist? (no weight download)

```python
import json, re, urllib.request

url = "https://huggingface.co/ibm-granite/granite-4.2-3b/raw/main/model.safetensors.index.json"
wm = json.load(urllib.request.urlopen(url))["weight_map"]
suffixes = {
    m.group(1) for k in wm if (m := re.search(r"layers\.\d+\.(.+)\.weight$", k))
}
for t in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
    assert any(t in s for s in suffixes), f"missing {t}"
```

---

## 10. Trap summary

| # | Trap | Symptom | Fix |
| --- | --- | --- | --- |
| A | `chat_template: chatml` | `<think>` in the loss span; saved tokenizer loses the prefill and `enable_thinking` | `tokenizer_default` (§3.1) |
| B | Trusting the mask | Reasoning silently outside the trained span | Print it (§9.2) |
| B′ | Span starts one token early | Trained-token count off by one | Expected; it's the `\n` after `<think>` (§3.2) |
| C | Mixing `content` and `reasoning_content` | Separator flips between `\n` and `\n\n` | Pick one route (§4) |
| C′ | `split_thinking: true` | Same, but invisibly | Leave it off unless you want that target |
| D | `<think>.*?</think>` regex | Reasoning metrics read 0% | Split on `</think>` (§4) |
| E | Missing reasoning in targets | Adapter never learns to think | Put `<think>…</think>` in data (§4) |
| E′ | Serving a reasoning-trained adapter with `enable_thinking=False` | Validity becomes **arbitrary** — 70% / 1.7% / 96.7% across three runs of one recipe, straddling the untuned base | Train both modes, and benchmark the one you serve, twice (§4) |
| F | `train_on_eos: none` | Model never stops generating | `turn` (§5) |
| G | `roles_to_train` without `assistant` | Nothing trained; only a warning | Include it (§5) |
| H | `adapter: lora` + `load_in_4bit` | 4-bit silently ignored, 2× memory | `adapter: qlora` (§7) |
| I | `bf16` omitted under 4-bit | fp32 compute over 4-bit weights | `bf16: true` (§7) |
| J | Own `transformers` pin | Install fails or resolves wrongly | Let Axolotl pin it (§8) |
| K | torch ≥ 2.13 | Axolotl 0.18.0 refuses to install | torch `>=2.11,<=2.12.1` (§8) |
| L | Suppressed-thinking arm scored as truncated | Reasoning metrics look broken | `think_prefilled=False` for that arm (§4) |
| M | Reusing a single-GPU config on N GPUs | Effective batch silently becomes 8N; fewer steps, lr now mistuned | Scale `gradient_accumulation_steps` down by GPU count (§7.1) |
| N | Judging training health by final `train_loss` | NaN steps average in as zeros and *lower* the reported loss | `grep -ci "grad_norm.*: *nan"`; expect 0 (§7.1) |
| O | No attention key in the config | On `transformers` ≤ 5.6.0, SDPA's backward NaNs this checkpoint: `loss: 0`, dead adapter, exit 0 — and no log records which kernel ran | `attn_implementation: eager` (§7.2) |

The through-line: **Granite 4.2's prefilled `<think>` tag breaks tooling that assumes the
model emits its own opening tag.** In Axolotl it does not break the template — it shifts the
loss mask, silently and in your favour, which is a harder thing to notice than an error.
Almost every trap above is a variation on it. When something behaves oddly, check where the
opening tag lives first.
