"""Every benchmark table in the docs must satisfy `triage acc` <= `JSON validity`.

`src/triage/metrics.py` computes accuracy over *every* gold-labelled sample, so an unparseable
output counts as wrong rather than as excluded. Accuracy therefore cannot exceed the strict
validity rate. The three per-framework `test_accuracy_denominator.py` files pin that against
`summarize()`; this file pins it against the numbers the docs actually publish.

The two checks are not redundant, because the failure modes are different. A behavioural test
catches a change to the metric. It cannot catch a table that was hand-transcribed from a run
log, or copied from a sibling framework, or updated in one column and not the other -- and
this repo has a documented history of exactly that: five stale copies of a test count, a
`rope_theta` value wrong in two TIPS files at once, and a metric sentence that was wrong in
fourteen places because it was written once and propagated. A published table is the most
copied artefact here and the least checked.

An impossible row is also a *legible* signal about which mistake was made. accuracy > validity
cannot be produced by any run, so seeing it means the row was mis-transcribed or the two cells
came from different runs -- which is worth knowing precisely because reading such a row as real
is what produced the withdrawn "accuracy rises while validity falls" conclusion in
docs/comparison.md.

## Cells may hold more than one figure

Several tables now report two or three runs per cell, separated by `/`, because one benchmark
arm spans 57 of 60 samples across runs of the same recipe -- and straddles the untuned base, so
a single figure there was actively misleading about the direction as well as the size.
So a cell is parsed as a *list*. When validity and accuracy have the same number of figures
they are compared pairwise (run 1 against run 1); when they do not, every accuracy figure is
checked against the largest validity figure, which is the strongest claim that stays sound
without guessing an alignment.

Scans markdown only -- no framework imports, no network. See the root pytest.ini for why that
matters.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: A markdown table row: leading pipe, cells, trailing pipe.
_ROW = re.compile(r"^\s*\|(.+)\|\s*$")

#: A percentage, possibly bolded, possibly one of several in a `a / b` cell.
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _cells(line: str) -> list[str]:
    m = _ROW.match(line)
    return [c.strip() for c in m.group(1).split("|")] if m else []


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(set(c) <= set("-: ") and "-" in c for c in cells)


def _markdown_files() -> list[Path]:
    out = []
    for path in REPO.rglob("*.md"):
        if any(part in {".venv", "node_modules", ".git"} for part in path.parts):
            continue
        out.append(path)
    return sorted(out)


def _benchmark_rows() -> list[tuple[str, int, str, list[float], list[float]]]:
    """(file, line, arm, validity figures, accuracy figures) for every benchmark table row."""
    found = []
    for path in _markdown_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        vi = ai = None
        for lineno, line in enumerate(lines, 1):
            cells = _cells(line)
            if not cells:
                vi = ai = None
                continue
            lowered = [c.lower() for c in cells]
            # A header establishes the column positions for the rows that follow it.
            if any("json validity" in c for c in lowered) and any(
                "triage acc" in c for c in lowered
            ):
                vi = next(i for i, c in enumerate(lowered) if "json validity" in c)
                ai = next(i for i, c in enumerate(lowered) if "triage acc" in c)
                continue
            if vi is None or _is_separator(cells):
                continue
            if max(vi, ai) >= len(cells):
                continue
            validity = [float(x) for x in _PCT.findall(cells[vi])]
            accuracy = [float(x) for x in _PCT.findall(cells[ai])]
            if validity and accuracy:
                arm = cells[0] or f"row at line {lineno}"
                found.append((str(path.relative_to(REPO)), lineno, arm, validity, accuracy))
    return found


def test_at_least_one_benchmark_table_was_found():
    """Guards every assertion below from passing by finding nothing.

    The parser keys off a header containing both "JSON validity" and "triage acc". Rename
    either column and this file would silently check zero rows while still reporting green,
    which is the failure mode of every doc-scanning test in this directory.
    """
    rows = _benchmark_rows()
    assert len(rows) >= 8, (
        f"expected benchmark rows across the framework docs and docs/comparison.md, found "
        f"{len(rows)}. If a column was renamed, update the header match in this file."
    )


def test_published_accuracy_never_exceeds_published_validity():
    bad = []
    for doc, lineno, arm, validity, accuracy in _benchmark_rows():
        if len(validity) == len(accuracy):
            pairs = list(zip(validity, accuracy))
        else:
            pairs = [(max(validity), a) for a in accuracy]
        for v, a in pairs:
            if a > v + 1e-9:
                bad.append(f"{doc}:{lineno}: {arm} claims {a}% accuracy at {v}% validity")
    assert not bad, (
        "published rows that no run could have produced:\n  "
        + "\n  ".join(bad)
        + "\n\n`triage acc` counts an unparseable output as wrong, not as excluded, so its "
        "denominator is every gold-labelled sample and it cannot exceed `JSON validity`. A row "
        "breaking that was mis-transcribed, or its two cells came from different runs. Check the "
        "run's metrics.json rather than adjusting the number to fit."
    )
