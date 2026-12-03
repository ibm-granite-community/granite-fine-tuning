"""Score the `generated_predictions.jsonl` files that `do_predict` runs produce.

    python tools/score.py outputs/predict-*

Each directory is one arm, named after the directory. For every record LLaMA Factory
writes `{prompt, predict, label}`, where `predict` is the new tokens only and `label`
is the reference response -- so the gold triage level travels with the predictions and
no separate answer key is needed.

Throughput comes from LLaMA Factory's own `predict_results.json`. It records total
runtime rather than per-sample latency, so the latency column is a per-sample average
of the arm's wall clock, not a measurement of any individual generation.

Two things this deliberately does not do:

- Repair is reported beside the strict number, never instead of it, so the headline
  measures the model rather than a regex.
- Triage accuracy counts an unparseable generation as wrong. The denominator is every
  sample carrying a gold label, so accuracy can never exceed JSON validity, and the
  two being equal means every payload the model did emit was right.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.triage.metrics import GenerationRecord, MetricSummary, summarize  # noqa: E402
from src.triage.schema import parse_triage_payload  # noqa: E402

PREDICTIONS = "generated_predictions.jsonl"
METRICS = "predict_results.json"


def load_arm(directory: Path, tokenizer=None) -> tuple[list[GenerationRecord], dict]:
    """Read one arm's predictions and LLaMA Factory's own predict metrics."""
    path = directory / PREDICTIONS
    if not path.is_file():
        sys.exit(f"{path} not found -- has `llamafactory-cli train` run with do_predict?")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    lf_metrics = {}
    metrics_path = directory / METRICS
    if metrics_path.is_file():
        lf_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    runtime = float(lf_metrics.get("predict_runtime", 0.0))
    per_sample_latency = runtime / len(rows) if rows and runtime else 0.0

    records = []
    for i, row in enumerate(rows):
        completion = row.get("predict", "") or ""
        reference = parse_triage_payload(row.get("label", "") or "", allow_repair=True)
        gold = None
        if reference.valid and reference.assessment is not None:
            gold = {"triage_level": reference.assessment.triage_level.value}

        new_tokens = (
            len(tokenizer.encode(completion, add_special_tokens=False)) if tokenizer is not None else 0
        )
        records.append(
            GenerationRecord(
                index=i,
                vignette=row.get("prompt", "")[-400:],
                completion=completion,
                new_tokens=new_tokens,
                latency_s=per_sample_latency,
                thinking="<think></think>" not in (row.get("prompt", "") or ""),
                gold=gold,
                # LLaMA Factory's prompt ends at the assistant header, so the model
                # emits its own opening tag -- unlike the tokenizer's chat template,
                # which prefills it.
                think_prefilled=False,
            )
        )

    return records, lf_metrics


def render(summaries: list[MetricSummary]) -> str:
    lines = [
        "| arm | n | JSON validity | +repair | reasoning | triage acc | think chars / tokens | tok/s | mean latency |",
        "| --- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for s in summaries:
        chars = f"{s.mean_reasoning_chars:.0f}" if s.mean_reasoning_chars else "-"
        tokens = f"{s.mean_reasoning_tokens:.0f}" if s.mean_reasoning_tokens else "-"
        acc = f"{s.triage_accuracy:.1%}" if s.triage_accuracy is not None else "-"
        lines.append(
            f"| `{s.arm}` | {s.n} | {s.json_validity_rate:.1%} | "
            f"{s.json_validity_rate_after_repair:.1%} | {s.reasoning_presence_rate:.1%} | {acc} | "
            f"{chars} / {tokens} | {s.tokens_per_second:.1f} | {s.mean_latency_s:.2f}s |"
        )

    lines.append("\n**Failure modes** (strict parse, no repair)\n")
    for s in summaries:
        breakdown = ", ".join(f"`{k}` {v}" for k, v in s.status_breakdown.items())
        lines.append(f"- `{s.arm}`: {breakdown}")

    # Pair think/nothink arms of the same variant, where both were run.
    by_variant: dict[str, dict[str, MetricSummary]] = {}
    for s in summaries:
        for suffix in ("nothink", "think"):
            if s.arm.endswith(suffix):
                by_variant.setdefault(s.arm[: -len(suffix)].rstrip("-_"), {})[suffix] = s
                break

    pairs = {k: v for k, v in by_variant.items() if len(v) == 2}
    if pairs:
        lines.append("\n**Cost of thinking**\n")
        for variant, arms in sorted(pairs.items()):
            on, off = arms["think"], arms["nothink"]
            ratio = on.mean_latency_s / off.mean_latency_s if off.mean_latency_s else 0.0
            delta = on.json_validity_rate - off.json_validity_rate
            lines.append(
                f"- `{variant}`: {ratio:.1f}x latency, "
                f"{delta:+.1%} JSON validity, {on.mean_reasoning_tokens or 0:.0f} reasoning tokens"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs", nargs="+", type=Path, help="one or more do_predict output_dirs")
    parser.add_argument("--model", default="ibm-granite/granite-4.2-3b", help="tokenizer for token counts")
    parser.add_argument("--no-tokenizer", action="store_true", help="skip token counts (no download)")
    parser.add_argument("--out", type=Path, help="also write the report here")
    args = parser.parse_args(argv)

    tokenizer = None
    if not args.no_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    summaries, payload = [], {}
    for directory in args.dirs:
        records, lf_metrics = load_arm(directory, tokenizer)
        summary, per_sample = summarize(directory.name, records, tokenizer=tokenizer)
        summaries.append(summary)
        payload[directory.name] = {
            "summary": summary.to_dict(),
            "llamafactory_predict_metrics": lf_metrics,
            "samples": per_sample,
        }

    report = render(summaries)
    print(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        args.out.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.out} and {args.out.with_suffix('.json')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
