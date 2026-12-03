# Granite 4.2 in LLaMA Factory: traps and verification recipes

Reference companion to [TUTORIAL.md](TUTORIAL.md). Nothing here is specific to a task or
dataset — it applies to any `ibm-granite/granite-4.2-*` fine-tune.

Verified against **LLaMA Factory v0.9.5** and the **2026-08-25** revision of the Granite
4.2 checkpoints. Several of these are version-sensitive by nature, so re-run
[§7](#7-verification-recipes) after any upgrade.

---

## 1. The one-screen version

| Do | Don't |
| --- | --- |
| Register a ChatML template (§2) | `template: granite4` — Granite **3.x** tokens, absent from this vocab |
| Set `template:` explicitly | Omit it — auto-parse mangles the prefilled `<think>` tag |
| `template_class=ReasoningTemplate` | Plain `Template` — silently ignores `enable_thinking` |
| `thought_words=("<think>", "</think>")` | Newline-pad them — the injected empty block stops matching Granite's |
| Put `<think>…</think>` in your targets | Expect LLaMA Factory to add reasoning for you |
| `flash_attn: disabled` | Omit it — `auto` hands the choice to transformers, which picks SDPA |
| Evaluate thinking-on **and** thinking-off (§4) | Assume a thinking-on fine-tune keeps the base model's suppressed-path behaviour |
| Verify the loss mask before training (§7.2) | Trust that the template "looks right" |
| Leave `format_prefix` empty | Add a BOS token — this tokenizer emits none |
| Pin `transformers <=5.6.0` (§6) | Take latest transformers |
| List `bitsandbytes`, `jieba`, `nltk`, `rouge-chinese` explicitly | Rely on extras — v0.9.5 declares none |

---

## 2. The template problem

Granite 4.2 uses ChatML and **prefills the opening think tag**. With thinking on the
generation prompt ends:

```
<|im_start|>assistant\n<think>\n
```

and with thinking suppressed:

```
<|im_start|>assistant\n<think></think>
```

The model never generates `<think>` — it generates reasoning, then `</think>`, then the
answer. That one fact breaks both stock options.

### Trap A — `template: granite4` is the wrong model generation

`granite3` and `granite4` in LLaMA Factory 0.9.5 (and upstream `main`) both emit
Granite 3.x role markup: `<|start_of_role|>`, `<|end_of_role|>`, `<|end_of_text|>`. None
are tokens in granite-4.2's vocabulary — `<|start_of_role|>` shatters into 9 BPE pieces.
Training succeeds and teaches the model control-token noise.

### Trap B — omitting `template` triggers a broken auto-parse

With no `template`, LLaMA Factory calls `parse_template()`, which derives slots by
*slicing* rendered strings. The prefilled tag puts `<think>\n` at the end of the user
slot while the assistant render has `<think></think>` at that offset, so the slice lands
mid-tag and yields the assistant slot:

```
'/think>{{content}}<|im_end|>\n'
```

Worse: because `"<think>"` is no longer *in* that mangled slot, the class selector picks
plain `Template` instead of `ReasoningTemplate` — so `enable_thinking` and
`preserve_thinking` are parsed and silently ignored. It also bakes a spurious empty
`<|im_start|>system\n<|im_end|>\n` into the user slot.

### The fix

`template/granite42.py`, installed into the package by `tools/register_template.py`.
The block itself:

```python
register_template(
    name="granite42",
    format_user=StringFormatter(
        slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]
    ),
    format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
    format_system=StringFormatter(
        slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]
    ),
    format_observation=StringFormatter(
        slots=["<|im_start|>tool\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]
    ),
    format_function=FunctionFormatter(
        slots=["{{content}}<|im_end|>\n"], tool_format="default"
    ),
    format_tools=ToolFormatter(tool_format="default"),
    stop_words=["<|im_end|>"],
    thought_words=("<think>", "</think>"),
    default_system="",
    template_class=ReasoningTemplate,
)
```

Note the split: `format_user` carries the `<|im_start|>assistant\n` header, and the
think tag belongs to the **response**, not the prompt. That is what puts the reasoning
inside the loss-bearing span.

`eos_token` is already `<|im_end|>`, so no `replace_eos` — and do not add one, since
that also rewrites the tokenizer's saved config.

### Trap E — newline-padded `thought_words`

LLaMA Factory joins the pair to build the empty reasoning block it injects when thinking
is suppressed (`add_thought()` returns `thought_words[0] + thought_words[1]`). So:

| `thought_words` | Injected block | Matches Granite? |
| --- | --- | --- |
| `("<think>", "</think>")` | `<think></think>` | **yes** |
| `("<think>\n", "\n</think>\n\n")` | `<think>\n\n</think>\n\n` | no |

The thinking-on path is identical either way, because presence detection strips
whitespace and a target carrying both tags is used verbatim. The difference only appears
on the suppressed path — where the padded form trains a marker no served model emits.

### Getting a registered template into a CLI run

`register_template` mutates a module-global dict, so registration must happen in the
same process **before** argument parsing — LLaMA Factory validates `template` against
the registry. There is no config key, entry point or env var for it. Three ways, in
descending order of how well they hold up:

1. **Install it into the package** (`tools/register_template.py`). Works for every
   subcommand and for the worker processes a multi-GPU run spawns. Must be re-applied
   after any LLaMA Factory reinstall.
2. **A launcher module** that registers and then delegates:
   `register(); from llamafactory.launcher import launch; launch()`. No package edit,
   but LLaMA Factory's multi-GPU path re-execs `torchrun launcher.py` directly, which
   bypasses your launcher — so you must invoke `torchrun -m your_module` yourself.
3. **A `.pth` or `sitecustomize` shim.** Avoid: importing `llamafactory` takes tens of
   seconds, and this pays that on every Python start in the environment.

---

## 3. Family facts

All three sizes are dense `GraniteForCausalLM` — no MoE keys, no `layer_types` — which
is why one recipe covers the family.

| | 3b | 8b | 30b |
| --- | --: | --: | --: |
| Layers | 40 | 40 | 64 |
| Hidden | 2560 | 4096 | 4096 |
| Attn heads / KV heads | 40 / 8 | 32 / 8 | 32 / 8 |
| Intermediate | 8192 | 12800 | 32768 |
| `rope_theta` | 1e7 | 1e7 | **5e7** |

Shared: `vocab_size` 100352, `max_position_embeddings` 131072, bf16 weights,
Apache-2.0. **`rope_theta` is not shared** — it is the one number here that does not
generalize between sizes.

**The chat templates are byte-identical across 3b/8b/30b** (same md5), so a template
verified on 3b is correct for 8b and 30b. Use the 3b tokenizer for local checks: a few
MB, no GPU.

### Tokenizer

| Token | ID | Single token? |
| --- | --: | --- |
| `<\|im_start\|>` | 100256 | yes |
| `<\|im_end\|>` | 100257 | yes (this is `eos`) |
| `<think>` | 100274 | yes |
| `</think>` | 100275 | yes |
| `<tool_call>` / `</tool_call>` | — | yes |
| `<\|start_of_role\|>` | — | **no — 9 BPE pieces** |

Two consequences:

- `eos_token` is already `<|im_end|>`, so you do not need `replace_eos`.
- `tokenizer.encode("") == []` — **no BOS or EOS is auto-added.** Keep `format_prefix`
  empty, and pass `add_special_tokens=False` when you tokenize an already-templated
  string.

`<think>` and `</think>` are added tokens but *not* special tokens, so
`skip_special_tokens=True` does not strip them — which is why LLaMA Factory's default
decode of `generated_predictions.jsonl` keeps the reasoning intact.

### LoRA targets

```
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

Standard LLaMA-style naming, present at every layer in all three sizes. `lora_target:
all` works; name them explicitly when you want to exclude some.

---

## 4. Controlling thinking

At training time, `enable_thinking` only does anything on a `ReasoningTemplate`:

| `enable_thinking` | Target carries `<think>` | Result |
| --- | --- | --- |
| `true` | yes | Trained verbatim, reasoning inside the loss span |
| `true` | no | Empty block prepended to the **response** (so it is trained) |
| `false` | yes | Reasoning stripped from the target; empty block goes in the **prompt** |
| `false` | no | Empty block in the prompt; model is not taught to reason |

`preserve_thinking` controls whether reasoning survives in *historical* turns of
multi-turn data. Irrelevant for single-turn corpora.

### Trap N — a thinking-on adapter loses the thinking-off path

Train with `enable_thinking: true` and every target opens with a reasoning block, so the
adapter learns *the assistant turn begins by reasoning*. Query it with thinking
suppressed and the prompt hands it an already-closed block — a position it never saw.
Structured output collapses on that path, often to no parseable object at all, while the
base model handles it fine.

This is family-wide, not corpus-specific. Two consequences:

- **Evaluate all four arms** — `{tuned, base} × {thinking, nothink}`. A two-arm
  evaluation hides this completely.
- **If you will serve with thinking off, train for it**: `enable_thinking: false` over
  targets with no `<think>` block, or a mixture so the adapter sees both shapes.

### Trap C — the reasoning-detection regex

Which regex is right depends on where the opening tag lives, and that differs between
LLaMA Factory's own generation and the tokenizer's chat template:

| Generating via | Prompt ends | Completion contains `<think>`? |
| --- | --- | --- |
| `llamafactory-cli train` (`do_predict`) or `chat` | `assistant\n` | yes — the model emits it |
| `tokenizer.apply_chat_template(...)` | `assistant\n<think>\n` | **no** — it was in the prompt |

So `re.search(r"<think>(.*?)</think>", completion)` reports **0% reasoning on flawless
output** on the second path. Split on the closing tag and treat the opening tag as
optional.

### Trap K — scoring the suppressed arm as truncated

On the suppressed path the prompt ends `<think></think>`, already closed, so a
completion with no `</think>` is correct. Score it like the thinking arm and the whole
arm reads as 100% truncated.

---

## 5. Quantization and attention

```yaml
quantization_bit: 4
quantization_method: bnb          # not `bitsandbytes`
quantization_type: nf4
double_quantization: true
flash_attn: disabled              # eager; see Trap M
upcast_layernorm: true            # LLaMA Factory only warns if this is off
use_reentrant_gc: false
```

### Trap M — no `flash_attn` key

LLaMA Factory 0.9.5 defaults `flash_attn` to `auto`, and
`configure_attn_implementation` (`model/model_utils/attention.py`) *returns early* on
`auto` without setting `_attn_implementation` at all — so the choice falls through to
transformers, whose default is SDPA. SDPA's backward pass produces non-finite gradients
for granite-4.2-3b on transformers 5.6.0. A config with no `flash_attn` key is therefore
an active choice of the broken path, made two layers away from anything you wrote.

The NaN appears in the **first** backward, before any weight update — with the learning
rate still at 0 in warmup. So no explanation involving step size can be right a priori:
not the learning rate, not clipping, not `lora_alpha`, not warmup.

`disabled` is LLaMA Factory's name for eager, and eager trains. This is
checkpoint-specific — granite-3.1-2b trains fine on SDPA in the same environment — so
re-test after a transformers upgrade. Note that LLaMA Factory 0.9.5 caps transformers at
5.6.0 while other frameworks run this model's SDPA path successfully on much newer
versions, which is the reason to retry once an upgrade lifts the cap.

`upcast_layernorm` and `use_reentrant_gc` are cheap preconditions for quantized
training, and LLaMA Factory asks for the first. Neither is a cure for the divergence
above.

### Trap L — `logging_steps` hides the shape of the failure

Use `logging_steps: 1` until a recipe has converged once. The divergence can happen
within the first few steps, and at `logging_steps: 5` every logged datapoint reads
`loss: 0, grad_norm: nan` — which looks like "training never started" rather than
"training diverged". Those are opposite diagnoses.

And read the right column: HF's `logging_nan_inf_filter` (default true) substitutes the
running mean for a non-finite loss, so the console prints `0` and the word `nan` never
appears there. `grad_norm` is **not** filtered. A plausible loss beside a `nan` gradient
means diverged.

---

## 6. Version pinning

| Pin | Why |
| --- | --- |
| `llamafactory == v0.9.5` | Floor: v0.9.4 has no `preserve_thinking`. Tag rather than `main` because this depends on `register_template`'s `template_class` argument, `ReasoningTemplate` and `thought_words`, which are not a stable public API. |
| `transformers >= 4.57.1` | Granite 4.2's `config.json` uses `rope_parameters` and `dtype`. |
| `transformers <= 5.6.0` | LLaMA Factory 0.9.5's ceiling. Above it, the first import fails with `Could not import module 'PreTrainedModel'`. |
| `bitsandbytes` explicit | v0.9.5 declares **no extras**, so `llamafactory[bitsandbytes]` silently installs nothing; you find out at model load. |
| `jieba`, `nltk`, `rouge-chinese` explicit | Same reason. `predict_with_generate` attaches LLaMA Factory's BLEU/ROUGE metric unconditionally, so without them any `do_predict` run dies in argument validation. |
| torch, torchvision, torchaudio from **one** index | Mixed builds give `operator torchvision::nms does not exist` or a `_torchaudio.abi3.so` load failure, usually at an unrelated-looking import much later. |

---

## 7. Verification recipes

### 7.1 Does my template match the official one?

```bash
python tools/check_template.py
python tools/check_template.py --model ibm-granite/granite-4.2-8b
```

Tokenizer only. Checks vocabulary facts, that training text equals the tokenizer's own
render, that the generation prompt is a prefix of it, that the suppressed prompt is
byte-exact, and that the auto-parse is still broken.

### 7.2 Is the reasoning actually being trained?

```bash
python tools/show_mask.py
```

Runs LLaMA Factory's own preprocessing and printer with no weights loaded. `labels:` is
the trained span and must begin with `<think>`. The same block appears at the top of
every real training run, before the model loads.

### 7.3 Which attention kernel did I actually get?

```bash
grep -E "Using (vanilla|torch SDPA|FlashAttention)" train.log
```

`print_attn_implementation` emits exactly one of three lines and is never silent, so
this is always answerable:

```
eager -> Using vanilla attention implementation.        <- NOT the word "eager"
sdpa  -> Using torch SDPA for faster training and inference.
fa2   -> Using FlashAttention-2 for faster training and inference.
```

Grepping for "eager" finds nothing, which looks exactly like the setting being ignored.

### 7.4 Is the template registered?

```bash
python tools/register_template.py --check
```

Checks presence, that the class is `ReasoningTemplate`, and that `thought_words` match.
Run it after every LLaMA Factory install.

### 7.5 Do my LoRA targets exist?

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import json
p = hf_hub_download("ibm-granite/granite-4.2-3b", "model.safetensors.index.json")
keys = json.load(open(p))["weight_map"].keys()
for t in ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]:
    print(f"{t:10} {sum(1 for k in keys if f'.{t}.' in k)} tensors")
PY
```

No weight download — the index file is a few hundred KB.

---

## 8. Trap summary

| # | Trap | Symptom | Fix |
| --- | --- | --- | --- |
| A | `template: granite4` | Trains on 9-piece BPE noise; no error | Register a ChatML template (§2) |
| B | No `template` | `/think>` slot; `enable_thinking` ignored; duplicated system block | Register a ChatML template (§2) |
| C | `<think>.*?</think>` regex | Reasoning metrics read 0% | Split on `</think>` (§4) |
| D | No reasoning in targets | Adapter never learns to think | Put `<think>…</think>` in the data (§4) |
| E | Newline-padded `thought_words` | Suppressed-path marker never occurs in production | `("<think>", "</think>")` (§2) |
| F | `tool_format: default` | Model learns a format nothing parses | Custom `ToolUtils` |
| G | LLaMA Factory v0.9.4 | `preserve_thinking` rejected | Pin >= v0.9.5 (§6) |
| H | Latest transformers | `Could not import module 'PreTrainedModel'` | `<= 5.6.0` (§6) |
| I | Mixed torch builds | `torchvision::nms does not exist` | One index for all three (§6) |
| J | Added BOS | Off-by-one prefix vs the official template | `format_prefix` empty (§3) |
| K | Suppressed arm scored as truncated | Reasoning metrics look broken | Score the arms differently (§4) |
| L | `logging_steps: 5` on a new recipe | `loss: 0, grad_norm: nan` from the first logged step — reads as "never started", is divergence | `logging_steps: 1`; watch `grad_norm` (§5) |
| M | No `flash_attn` key | `auto` → transformers → SDPA → non-finite gradients; job exits 0 with a dead adapter | `flash_attn: disabled` (§5) |
| N | Thinking-on adapter queried with thinking off | Structured output collapses below the base model | Evaluate four arms; train for both paths (§4) |
| O | Relying on extras | Missing bitsandbytes / jieba, discovered late | List them explicitly (§6) |

The through-line for A–E, J, K and N: **Granite 4.2's prefilled `<think>` tag breaks
tooling — and fine-tunes — that assume the model emits its own opening tag.** When
something behaves oddly, check where the opening tag lives first.

L and M are a different through-line: **the settings you did not write down are the ones
that cost you a week.** Neither appears in a diff of the thing that broke.
