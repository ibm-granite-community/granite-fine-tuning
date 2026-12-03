"""The `GRANITE-4.2-*-TIPS.md` files are framework knowledge, not experiment records.

The root README makes a promise about these three files: each one is "framework-wide
knowledge about Granite 4.2, independent of this example." That promise is what makes them
worth lifting into another project. It is also, being prose, unenforced -- and this repo has
now lost or corrupted a shared fact three separate times, each time because nothing asserted
it:

  1. `python -u`. granite-build hit block-buffered output on a multi-hour cluster run, fixed
     it, and pinned it in its own suite. Its siblings never got the fix and produced 90
     minutes of invisible output. Repaired by a *cross-framework* assertion, not by an edit.

  2. `flash_attn`. The pre-merge llama-factory repo shipped `flash_attn: disabled` under a
     comment recording the probes that justified it. The merge carried over neither the value
     nor the reason, and QLoRA training diverged for ten days -- `grad_norm: nan`, a dead
     adapter, exit code 0. See tests/test_attention_impl.py.

  3. `rope_theta`. Both llama-factory's and axolotl's TIPS listed `rope_theta` 1e7 as shared
     across 3b/8b/30b. It is not: 30b uses 5e7. The claim sat wrong in two sibling files
     under a heading reading *(verified)*, and was found only because someone re-checked a
     claim nobody had flagged -- not by a week of debugging, which is the point. Anyone
     copying a rope setting across a size change would have paid for it.

The third one is why this file exists. It cost nothing to find and it would have cost a lot
to hit, which is the cheapest possible version of the same failure -- and the clearest
argument that "we wrote it down in the README" is not a mechanism.

## What is asserted

Two properties, both structural rather than editorial:

**Independence.** A TIPS file must not name a cluster build, a commit, this repo's config
paths, or a metric measured by this repo's experiment. Those are how the separation rots: a
debugging session lands in the nearest open document, and a year later the reader cannot tell
which claims are about Granite and which are about one afternoon on one corpus. The record
belongs in `llama-factory/README.md` (the per-directory record) and `docs/comparison.md` (the
cross-framework lessons), both of which are free to name anything.

**Consistency.** Where two TIPS files state the same family fact, they must not disagree.
Only `rope_theta` is checked by value, because it is the one number in the family table that
genuinely does not generalize between sizes and therefore the one most likely to be copied
wrong. The general principle is the reason; this is the instance that has actually bitten.

Imports no framework code -- text and pathlib only. See the root pytest.ini for why that
matters.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: Every framework's framework-knowledge file, discovered rather than listed, so that adding
#: a fourth framework directory cannot quietly opt out of the contract.
#:
#: Two naming conventions, one contract: llama-factory calls its file TRAPS.md, the others
#: GRANITE-4.2-*-TIPS.md. The glob covers both deliberately rather than renaming one to match
#: the other -- what these assertions are about is the *content* separation, and a rename
#: would be the kind of churn that breaks inbound links for no gain.
TIPS_FILES = sorted(
    [*REPO.glob("*/GRANITE-4.2-*TIPS.md"), *REPO.glob("*/TRAPS.md")]
)

#: Where content removed by these assertions is supposed to go. Named in failure messages,
#: because "delete this" is bad advice when the fact is worth keeping somewhere.
RECORD_FILES = "llama-factory/README.md (per-directory record) or docs/comparison.md"

#: An abbreviated git SHA or a gbserver build-ID prefix: hex, 7-12 chars, containing at least
#: one letter and one digit. The mixed requirement keeps decimal constants out (`100352`) and
#: the length floor keeps short tokens out (`bf16`, `1e7`). Deliberately narrower than "any
#: hex string" so that a legitimate full-length digest would not trip it.
_ID_TOKEN = re.compile(
    r"(?<![0-9a-zA-Z])(?=[0-9a-f]{7,12}(?![0-9a-zA-Z]))(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])"
    r"[0-9a-f]{7,12}"
)

#: A full build UUID, in case someone pastes one rather than the short form.
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")

#: Tokens that are unambiguously this repo's experiment rather than Granite 4.2 knowledge.
_EXPERIMENT_TOKENS = (
    "granite42_3b_qlora_triage",
    "med_triage",
    "build-bv.yaml",
    "byoc_run.sh",
    "byoc_bisect.sh",
    "byoc_nanscan.sh",
    "find_nan_examples.py",
)

#: Metrics measured by this repo's runs. A TIPS file may describe a *shape* of failure or
#: success; it may not quote this corpus's numbers, because a reader cannot reproduce them
#: and will mistake them for properties of the model. Chosen to be distinctive enough that a
#: coincidental match is not plausible.
_EXPERIMENT_METRICS = (
    "1.078e-05",  # final train loss, full run
    "0.003053",  # final train loss, eager A/B arm
    "0.0032",  # eval_loss, eager A/B arm
    "2.248",  # first train loss, full run
    "2.165",  # first train loss, eager A/B arm
    "2.167",  # first train loss, sdpa control arm
    "43.3%",  # tuned/nothink JSON validity
    "61.7%",  # base/nothink triage accuracy
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_tips_files_were_found():
    """A glob that matches nothing would make every assertion below vacuously true."""
    assert len(TIPS_FILES) >= 3, (
        f"expected a TIPS file per framework directory, found {[p.name for p in TIPS_FILES]}"
    )


@pytest.mark.parametrize("path", TIPS_FILES, ids=lambda p: p.parent.name)
def test_tips_names_no_build_or_commit(path: Path):
    """No cluster builds, no commits.

    A build ID is the clearest marker that experiment history has leaked in: it is
    meaningless outside this cluster and unverifiable outside this account.
    """
    text = _read(path)
    found = sorted(set(_ID_TOKEN.findall(text)) | set(_UUID.findall(text)))
    assert not found, (
        f"{path.relative_to(REPO)} names build IDs or commits: {found}\n"
        f"TIPS is framework knowledge; move the provenance to {RECORD_FILES}.\n"
        "State the finding and how it was established, not which job established it."
    )


@pytest.mark.parametrize("path", TIPS_FILES, ids=lambda p: p.parent.name)
def test_tips_names_no_repo_specific_paths(path: Path):
    """No paths to this repo's configs or wrapper scripts.

    A reader lifting TIPS into their own project cannot run these, and a reference to one
    silently converts general advice into instructions for this repo only.
    """
    text = _read(path)
    found = [tok for tok in _EXPERIMENT_TOKENS if tok in text]
    assert not found, (
        f"{path.relative_to(REPO)} references this repo's files: {found}\n"
        f"Describe what to do; leave the invocation to TUTORIAL.md or {RECORD_FILES}."
    )


@pytest.mark.parametrize("path", TIPS_FILES, ids=lambda p: p.parent.name)
def test_tips_quotes_no_experiment_metrics(path: Path):
    """No numbers measured by this repo's runs.

    The corpus here is synthetic and label-first, and its eval split shares a generator with
    its training split -- so its losses and accuracies are properties of that arrangement,
    not of Granite 4.2. Quoting them in TIPS invites a reader to check their own run against
    a number that cannot apply to it.
    """
    text = _read(path)
    found = [tok for tok in _EXPERIMENT_METRICS if tok in text]
    assert not found, (
        f"{path.relative_to(REPO)} quotes this experiment's metrics: {found}\n"
        f"Describe the shape of the result; put the measurements in {RECORD_FILES}."
    )


@pytest.mark.parametrize("path", TIPS_FILES, ids=lambda p: p.parent.name)
def test_tips_carries_no_pending_markers(path: Path):
    """No `PENDING-*` markers.

    These track work outstanding on *this repo's* runs. Their presence in a framework
    document means the document is being used as a worklist, which is how the separation
    erodes in the first place.
    """
    text = _read(path)
    assert "PENDING-" not in text, (
        f"{path.relative_to(REPO)} carries a PENDING- marker. Outstanding work on this "
        f"repo's runs belongs in {RECORD_FILES}, not in framework documentation."
    )


@pytest.mark.parametrize("path", TIPS_FILES, ids=lambda p: p.parent.name)
def test_rope_theta_is_not_claimed_to_be_shared(path: Path):
    """`rope_theta` differs by size, and both TIPS files once said it did not.

    30b uses 5e7 where 3b and 8b use 1e7 -- read from the published `config.json` of all
    three. A file that mentions `rope_theta` at all must record the 30b value, and must not
    list it among the facts shared across sizes. This is the one family number that does not
    generalize, so it is the one worth pinning by value.
    """
    text = _read(path)
    if "rope_theta" not in text:
        pytest.skip("this TIPS file does not discuss rope_theta")

    assert "5e7" in text or "50000000" in text, (
        f"{path.relative_to(REPO)} discusses rope_theta without recording 30b's 5e7. "
        "3b and 8b use 1e7; 30b does not. A reader copying a rope setting across a size "
        "change needs to see the difference."
    )

    # The failure mode being pinned: `rope_theta` appearing inside a sentence that
    # enumerates what is shared across sizes.
    #
    # Checked per *paragraph*, not per line, and that distinction is the whole value of this
    # assertion. The historical bug read:
    #
    #     Shared across all sizes: `vocab_size` **100352**, `max_position_embeddings` **131072**,
    #     `rope_theta` **1e7**, bf16 weights, Apache-2.0.
    #
    # -- the claim and the offending term on adjacent lines, because the paragraph was
    # wrapped at 88 columns. A line-scoped version of this check passed that file cleanly.
    # Any prose assertion in a wrapped document has this hazard; scope to the paragraph.
    paragraphs = re.split(r"\n\s*\n", text)
    for para in paragraphs:
        if "rope_theta" in para and re.search(r"shared across all sizes", para, re.I):
            pytest.fail(
                f"{path.relative_to(REPO)} lists rope_theta among the facts shared across "
                "all sizes. It is not: 30b uses 5e7 where 3b and 8b use 1e7. This exact "
                "claim was wrong in two sibling TIPS files simultaneously -- see this "
                f"module's docstring.\nOffending paragraph:\n{para.strip()}"
            )
