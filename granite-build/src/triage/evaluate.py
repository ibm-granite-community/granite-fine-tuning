"""Benchmark the un-tuned base model against the LoRA adapter granite.build produced.

Four arms: {base, tuned} x {thinking enabled, thinking suppressed}.

Three methodology choices worth knowing about:

1. The base arms are produced by wrapping the model in a `PeftModel` once and then
   running under `model.disable_adapter()`. Loading the same weights twice would leave
   latency comparisons at the mercy of allocator state; this way every arm shares one
   base, so the tokens/sec delta reflects the thinking budget rather than memory layout.

2. Thinking is toggled through the tokenizer's own `enable_thinking` flag, which changes
   how the prompt *terminates*: `...assistant\\n<think>\\n` when enabled,
   `...assistant\\n<think></think>` when suppressed. That is also why `think_prefilled`
   is set to the arm's thinking flag -- with thinking suppressed the block is already
   closed in the prompt, so an absent `</think>` in the completion is correct rather than
   a truncation.

3. Default precision is bf16 on GPU, matching what the tuning step trained in, and
   float32 on CPU, where bf16 matmuls are slower. `--dtype` overrides that -- forcing
   bfloat16 on CPU halves the memory a 3B base needs, which is the difference between
   fitting in a small container and not. `--load-4bit` reproduces the original
   QLoRA-style evaluation but needs bitsandbytes; the adapter is the same either way, so
   the arms stay comparable as long as all four share one load.

Decoding is greedy so that repeated runs are comparable; batch size is 1 so that
per-sample latency is not distorted by padding.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

from .metrics import GenerationRecord, MetricSummary, summarize
from .prompts import TRIAGE_SYSTEM_PROMPT, build_user_prompt

DEFAULT_MODEL = "ibm-granite/granite-4.2-3b"


def load_eval_set(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def resolve_adapter_dir(path: str | Path) -> Path:
    """Find the directory holding `adapter_config.json`.

    `gb artifact download` reconstructs the checkpoint under a subdirectory named after
    the artifact, so the path a human passes is usually one or two levels above the
    adapter itself. Searching is friendlier than making them go looking.
    """
    root = Path(path)
    if (root / "adapter_config.json").is_file():
        return root
    candidates = sorted(root.rglob("adapter_config.json"))
    if not candidates:
        raise FileNotFoundError(f"no adapter_config.json under {root}")
    if len(candidates) > 1:
        print(f"[warn] {len(candidates)} adapters under {root}; using {candidates[0].parent}")
    return candidates[0].parent


def build_prompt(tokenizer: Any, vignette: str, *, thinking: bool) -> str:
    messages = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(vignette)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=thinking,
    )


def resolve_dtype(name: str) -> Any:
    """Map a `--dtype` choice onto a torch dtype.

    `auto` is bf16 on GPU, where it matches the tuning step, and float32 on CPU, where
    bf16 matmuls are slower. Forcing bfloat16 on CPU gives that speed up in exchange for
    halving the weights, which is how a 3B base fits under a small memory cap.
    """
    import torch

    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def load_model(
    model_name: str,
    adapter: str | None,
    *,
    load_4bit: bool = False,
    dtype: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Load the base model, optionally 4-bit, optionally wrapped in a PeftModel.

    The awkward part is a token the tuning step adds behind your back. fms-hf-tuning
    appends a `<PAD>` token even though Granite 4.2 already has `pad_token = <|im_end|>`,
    which resizes the embedding table from 100352 to 100353 and makes `embed_tokens` a
    PEFT `modules_to_save` module. Two consequences:

    - The "LoRA adapter" ships a full embedding table: 3.3 GB, of which only ~250 MB is
      LoRA. Nothing is wrong; it is just not the ~250 MB you expect. `modules_to_save`
      names `embed_tokens`, and `ensure_weight_tying` pulls `lm_head` along with it, so
      the checkpoint carries six 100353x2560 bf16 tables -- `weight`, `original_module`
      and `modules_to_save` for each -- i.e. 1.54 B of its 1.60 B parameters.
    - Those duplicates are also the inference memory ceiling. PEFT materialises the extra
      tables on top of the base, so base+adapter is ~8 GB in bf16 before any KV cache.
      Evaluating a 3B here wants a GPU, or a container with room to spare.
    - The base model must be resized to the adapter's vocabulary *before* the adapter is
      attached, or the `embed_tokens` weights do not fit. `mean_resizing=False` matches
      what granite.build's own LoRA-merge step does.

    The adapter directory carries its own tokenizer, so we use that one for every arm --
    same prompts, and `pad_token_id` then agrees with the embedding table.

    Returns `(model, tokenizer, peft_model_or_None)`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = resolve_adapter_dir(adapter) if adapter else None
    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_dir) if adapter_dir else model_name, trust_remote_code=True
    )

    on_gpu = torch.cuda.is_available()
    kwargs: dict[str, Any] = {
        "dtype": dtype if dtype is not None else resolve_dtype("auto"),
        "trust_remote_code": True,
    }
    if on_gpu:
        kwargs["device_map"] = "auto"
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    peft_model = None
    if adapter_dir:
        from peft import PeftModel

        if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
            print(
                f"[info] resizing embeddings "
                f"{model.get_input_embeddings().weight.shape[0]} -> {len(tokenizer)} "
                "for the token the tuning step added"
            )
            model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=1, mean_resizing=False)
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
        peft_model.eval()
        model = peft_model

    model.eval()
    return model, tokenizer, peft_model


def generate_arm(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    thinking: bool,
    use_adapter: bool,
    peft_model: Any | None,
    max_new_tokens: int,
    warmup: bool = True,
) -> list[GenerationRecord]:
    """Run one arm, one sample at a time, recording wall time and new-token counts."""
    import torch

    device = next(model.parameters()).device
    # `disable_adapter()` is the base arm; a plain no-op context is the tuned arm.
    ctx = nullcontext() if (use_adapter or peft_model is None) else peft_model.disable_adapter()

    records: list[GenerationRecord] = []
    with torch.inference_mode(), ctx:
        if warmup and rows:
            # The first generation pays for kernel autotuning; keep it out of the numbers.
            warm = tokenizer(
                build_prompt(tokenizer, rows[0]["vignette"], thinking=thinking),
                return_tensors="pt",
                add_special_tokens=False,
            ).to(device)
            model.generate(**warm, max_new_tokens=8, do_sample=False)

        for row in rows:
            prompt = build_prompt(tokenizer, row["vignette"], thinking=thinking)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            input_len = inputs["input_ids"].shape[-1]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            pad_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            new_ids = out[0][input_len:]
            completion = tokenizer.decode(new_ids, skip_special_tokens=True)
            records.append(
                GenerationRecord(
                    index=row.get("index", len(records)),
                    vignette=row["vignette"],
                    completion=completion,
                    new_tokens=int(new_ids.shape[-1]),
                    latency_s=elapsed,
                    thinking=thinking,
                    gold=row.get("gold"),
                    # With thinking suppressed the prompt already closes the block.
                    think_prefilled=thinking,
                )
            )
    return records


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_report(summaries: Sequence[MetricSummary], *, precision: str = "bf16") -> str:
    """Markdown report: the four required metrics plus the thinking-cost deltas."""
    lines = [
        "# Granite 4.2 3B triage benchmark",
        "",
        f"Greedy decoding, batch size 1, one shared {precision} base. `tuned` arms have the",
        "granite.build LoRA adapter active; `base` arms run the same weights with the",
        "adapter disabled.",
        "",
        "| arm | n | JSON validity | +repair | reasoning present | mean think chars | mean think tokens | tok/s | mean latency | triage acc |",
        "| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for s in summaries:
        think_tokens = f"{s.mean_reasoning_tokens:.0f}" if s.mean_reasoning_tokens is not None else "-"
        acc = _fmt_pct(s.triage_accuracy) if s.triage_accuracy is not None else "-"
        lines.append(
            f"| {s.arm} | {s.n} | {_fmt_pct(s.json_validity_rate)} | "
            f"{_fmt_pct(s.json_validity_rate_after_repair)} | "
            f"{_fmt_pct(s.reasoning_presence_rate)} | {s.mean_reasoning_chars:.0f} | "
            f"{think_tokens} | {s.tokens_per_second:.1f} | {s.mean_latency_s:.2f}s | {acc} |"
        )

    by_arm = {s.arm: s for s in summaries}
    lines += ["", "## Cost of thinking", ""]
    for variant in ("base", "tuned"):
        on, off = by_arm.get(f"{variant}/thinking"), by_arm.get(f"{variant}/nothink")
        if not on or not off or off.mean_latency_s <= 0:
            continue
        validity_delta = 100.0 * (on.json_validity_rate - off.json_validity_rate)
        lines.append(
            f"- **{variant}**: thinking costs {on.mean_latency_s / off.mean_latency_s:.2f}x "
            f"latency ({off.mean_latency_s:.2f}s -> {on.mean_latency_s:.2f}s) and "
            f"{on.mean_new_tokens:.0f} vs {off.mean_new_tokens:.0f} new tokens, "
            f"for a {validity_delta:+.1f} point change in JSON validity."
        )

    lines += ["", "## Failure modes (strict parse, no repair)", ""]
    for s in summaries:
        lines.append(f"- `{s.arm}`: {s.status_breakdown}")

    lines += [
        "",
        "## Reading these numbers",
        "",
        "- `tok/s` is aggregate (total new tokens / total wall time), not a mean of",
        "  per-sample rates, which would over-weight short generations.",
        "- `+repair` applies cosmetic JSON fixes (trailing commas, smart quotes). A wide",
        "  gap from `JSON validity` means the model has the right content but sloppy syntax.",
        "- `triage acc` counts a sample correct only if it parsed strictly AND matched",
        "  gold, over every sample carrying a gold label -- an unparseable output counts",
        "  as wrong, not as excluded. So `triage acc` can never exceed `JSON validity`,",
        "  and the two being equal means every payload the model did emit was correct.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Base vs LoRA adapter benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None, help="Path to the downloaded LoRA adapter.")
    parser.add_argument("--eval-file", type=Path, default=Path("data/med_triage_eval.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--max-samples", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--load-4bit", action="store_true", help="Load the base in 4-bit NF4 (needs bitsandbytes).")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "bfloat16", "float16"),
        help="Base precision. `auto` is bf16 on GPU, float32 on CPU.",
    )
    parser.add_argument(
        "--arms",
        default="base/thinking,base/nothink,tuned/thinking,tuned/nothink",
        help="Comma-separated arms to run.",
    )
    args = parser.parse_args(argv)

    rows = load_eval_set(args.eval_file, args.max_samples)
    if not rows:
        parser.error(f"no eval rows in {args.eval_file}")

    requested = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.adapter is None:
        dropped = [a for a in requested if a.startswith("tuned")]
        requested = [a for a in requested if not a.startswith("tuned")]
        if dropped:
            print(f"[warn] no --adapter given; skipping {dropped}")

    dtype = resolve_dtype(args.dtype)
    precision = "4bit-nf4" if args.load_4bit else str(dtype).removeprefix("torch.")
    model, tokenizer, peft_model = load_model(
        args.model, args.adapter, load_4bit=args.load_4bit, dtype=dtype
    )

    summaries: list[MetricSummary] = []
    per_sample_all: dict[str, list[dict[str, Any]]] = {}

    for arm in requested:
        variant, _, mode = arm.partition("/")
        thinking = mode != "nothink"
        use_adapter = variant == "tuned"
        print(f"[run] {arm}  (n={len(rows)}, thinking={thinking}, adapter={use_adapter})")
        records = generate_arm(
            model,
            tokenizer,
            rows,
            thinking=thinking,
            use_adapter=use_adapter,
            peft_model=peft_model,
            max_new_tokens=args.max_new_tokens,
        )
        summary, per_sample = summarize(arm, records, tokenizer=tokenizer)
        summaries.append(summary)
        per_sample_all[arm] = per_sample
        print(
            f"       json_valid={_fmt_pct(summary.json_validity_rate)} "
            f"reasoning={_fmt_pct(summary.reasoning_presence_rate)} "
            f"tok/s={summary.tokens_per_second:.1f}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "adapter": args.adapter,
                "precision": precision,
                "n_samples": len(rows),
                "max_new_tokens": args.max_new_tokens,
                "summaries": [s.to_dict() for s in summaries],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "generations.json").write_text(
        json.dumps(per_sample_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = render_report(summaries, precision="4-bit NF4" if args.load_4bit else precision)
    (args.out_dir / "report.md").write_text(report + "\n", encoding="utf-8")

    print()
    print(report)
    print(f"artifacts -> {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
