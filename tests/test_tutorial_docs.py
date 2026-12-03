"""Assert the tutorials still describe this repo.

Three tutorials were written as standalone repos and then moved into subdirectories. Every
`cd`, every relative path, every `python -m`, every markdown link and every repo URL in them
was correct before the move and is a candidate for having silently stopped being correct
after it. Prose does not fail loudly; this file makes it fail loudly.

Design notes:

- **Nothing here imports framework code.** Argparse options are read out of the source with
  `ast`, not by importing the module: `evaluate.py` pulls in torch, and importing any of it
  would reintroduce exactly the `src.triage` collision the root pytest.ini exists to avoid.
- Checks are deliberately conservative about what counts as a claim. A doc full of
  illustrative snippets will produce false positives if you match too eagerly, and a test
  that cries wolf gets deleted. Where a check cannot be precise it is narrow instead.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FRAMEWORKS = ("axolotl", "llama-factory", "granite-build")

#: Names of the three standalone repos this one was merged from. They must not reappear.
RETIRED_NAMES = ("axo-med", "llamaf-example", "gbexample")

#: Empty, and worth keeping as an empty set rather than deleting: it is the mechanism that
#: retires exemptions, and `test_the_allowlist_is_not_stale` below is what emptied it. Two
#: entries have passed through and left. The build YAMLs went once their github_ref was
#: re-pinned to a post-merge SHA. granite-build/RUN.md went when the granite.build example
#: was rewritten for a reader who already knows granite.build: it was a verbatim transcript
#: of one run made from the old standalone repo, which is why the retired name was allowed to
#: stand inside it, and the rewrite deleted the file rather than correcting it.
RETIRED_NAME_ALLOWLIST: set[str] = set()

#: This repo's slug. Every self-reference -- the public github.com/ibm-granite-community/...
#: clone URL, and the github.ibm.com/hludwig/... URLs granite.build's custom_code steps
#: still need -- must use it.
REPO_SLUG = "granite-fine-tuning"

#: Directories the corpus and artifacts are generated into. Gitignored, so absent in a fresh
#: clone: a doc referencing them is correct even when they do not exist.
GENERATED_ROOTS = ("data", "outputs")

#: Verified by running each suite. Docs claiming a test count must claim these.
EXPECTED_TEST_COUNTS = {
    # Each bump below was measured, not inferred. Note the limit of this guard: it checks the
    # docs against *this constant*, not against a live run -- so both can drift from reality
    # together, and did once. If you change a suite, run it and update both.
    #   86 -> 90, 68 -> 78 -> 82, 121 -> 125: the attention-implementation regression tests,
    #   then test_accuracy_denominator.py in all three frameworks.
    #   128 -> 102 (granite-build): the rewrite for a granite.build-fluent reader deleted the
    #   build-YAML *renderer* and its 352-line test module, replacing it with checked-in build
    #   YAMLs and tests/test_build_files.py that assert on those files instead; three tests
    #   covering an error-message parser went with the wrapper that needed it.
    #   91 -> 92 (llama-factory): test_shipped_config_pins_eager_and_refuses_sdpa, added when a
    #   merge deleted the module a PR's test imported, to keep that test's intent as a
    #   config-level assertion. It is also the clearest demonstration of this guard's blind
    #   spot: the test landed, the constant did not move, and because the docs agreed with the
    #   *constant* rather than with a run, five documents said 91 while the suite said 92 and
    #   nothing failed. Only running the suite finds this. Run it.
    "axolotl": 90,
    "llama-factory": 92,
    "granite-build": 105,
}

#: The lower figure a suite legitimately reports when the optional extras are absent, so a doc
#: naming it is not stale. Only granite-build has one: `pytest -q` there is `103 passed, 2
#: skipped`.
#:
#: Two independent conditions produce the lower figure, which is why it is a documented
#: number rather than a broken install: `fms-hf-tuning` absent, or `transformers` 5.x (the
#: step's own handler cannot run there). Either one skips the same two parity tests.
#:
#: This used to be a blanket tolerance -- `expected` minus anything up to 4 -- and that window
#: was itself the reason three stale counts survived. `86` is exactly `90 - 4`, so an axolotl
#: doc three suite-revisions out of date sat inside the allowance; `121` is `125 - 4`, same
#: story. A guard whose slack is wider than the drift it is looking for reports success on the
#: thing it exists to find. Naming the two real figures costs one dict entry and removes the
#: slack entirely: run the suite, write down what it says.
EXPECTED_TEST_COUNTS_WITHOUT_EXTRAS = {
    "granite-build": 103,
}

#: A count qualified like "(64 tests at that commit)" is a statement about a past run, not a
#: claim about the suite as it stands, so it must not be updated when the suite grows --
#: llama-factory/README.md's account of the divergence would stop being an account of it.
#: Kept narrow deliberately: it exempts the sentence, not the file.
HISTORICAL_COUNT = "at that commit"

#: TRAPS.md is here because two directories now use that name for their framework-knowledge
#: file instead of GRANITE-4.2-*-TIPS.md, and the glob below only catches the latter -- so
#: both traps files were escaping every check in this module, commands and links included.
DOC_NAMES = ("README.md", "TUTORIAL.md", "RUN.md", "TRAPS.md")

#: Where each framework keeps the file a reader edits. granite-build submits build YAMLs
#: directly, so its is `builds/`; the other two render a framework config from `configs/`.
CONFIG_DIRS = {
    "axolotl": "configs",
    "llama-factory": "configs",
    "granite-build": "builds",
}


# --- collecting the text ----------------------------------------------------------------


def _framework_docs(fw: str) -> dict[str, str]:
    """Markdown docs in a framework directory, by repo-relative path."""
    out = {}
    for name in DOC_NAMES:
        p = REPO / fw / name
        if p.is_file():
            out[f"{fw}/{name}"] = p.read_text(encoding="utf-8")
    for p in sorted((REPO / fw).glob("GRANITE-4.2-*-TIPS.md")):
        out[f"{fw}/{p.name}"] = p.read_text(encoding="utf-8")
    return out


FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
SHELL_LANGS = {"bash", "sh", "shell", "console", ""}


def _shell_lines(text: str) -> list[str]:
    """Lines from shell-ish fenced blocks, with prompts and comments stripped."""
    lines = []
    for lang, body in FENCE.findall(text):
        if lang.lower() not in SHELL_LANGS:
            continue
        for raw in body.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = re.sub(r"^\$\s+", "", line)
            line = re.sub(r"^>\s+", "", line)  # continuation-of-prose quoting in the docs
            lines.append(line)
    return lines


def _all_shell_lines(fw: str) -> list[tuple[str, str]]:
    out = []
    for doc, text in _framework_docs(fw).items():
        out.extend((doc, ln) for ln in _shell_lines(text))
    return out


# --- 1. cd targets ----------------------------------------------------------------------

CD = re.compile(r"\bcd\s+([^\s;&|]+)")


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_every_cd_target_exists(fw):
    bad = []
    for doc, line in _all_shell_lines(fw):
        for target in CD.findall(line):
            if target.startswith(("$", "~", '"$', "'")) or "*" in target:
                continue
            # Written from the parent of the clone, e.g. `cd granite-fine-tuning/axolotl`.
            rel = target
            if rel.startswith(f"{REPO_SLUG}/"):
                rel = rel[len(REPO_SLUG) + 1 :]
            elif rel == REPO_SLUG:
                rel = "."
            candidates = [REPO / rel, REPO / fw / rel]
            if not any(c.is_dir() for c in candidates):
                bad.append(f"{doc}: cd {target}")
    assert not bad, "cd targets that do not exist:\n  " + "\n  ".join(bad)


# --- 2. repo-relative paths in commands -------------------------------------------------


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_each_framework_has_configs_and_src(fw):
    """Every framework directory must hold its config directory and `src/`.

    The config directory is not the same name in all three. granite-build's rewrite replaced
    a flat hyperparameter file under `configs/` with checked-in build YAMLs under `builds/`,
    because the thing its reader edits and submits *is* the build definition -- there is no
    longer an intermediate config to render. Hence CONFIG_DIRS rather than a literal.

    Inherited from tests/test_notebooks.py, which was deleted along with the last two
    committed notebooks. There it guarded a sentinel: each notebook found its own working
    directory by walking up from cwd looking for the first directory containing both, so the
    pair had to exist per framework and must *not* have existed at the repo root.

    The root half of that is now genuinely moot -- nothing walks up looking for the sentinel
    any more, so a `configs/` and `src/` appearing at the root would capture nothing. This
    half is not, and it is kept deliberately rather than dropped with the file: every
    documented command in all three tutorials is either `python -m src.triage.*` or names a
    path under `configs/`, so the two directories are load-bearing for the docs whether or
    not anything walks up to find them.

    Overlaps `test_paths_named_in_commands_exist` below, which would catch a deleted `src/`
    via the commands that reference it. Cheap structural assertions are worth stating
    directly anyway -- this one names the invariant, where the other infers it.
    """
    for name in (CONFIG_DIRS[fw], "src"):
        assert (REPO / fw / name).is_dir(), f"{fw}/{name}/ is missing"


PATH_TOKEN = re.compile(
    r"(?<![\w./-])((?:builds|configs|src|scripts|tests|docs|tools)/[\w./-]+)"
)


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_paths_named_in_commands_exist(fw):
    bad = []
    for doc, line in _all_shell_lines(fw):
        for tok in PATH_TOKEN.findall(line):
            tok = tok.rstrip(".,:;)")
            if any(ch in tok for ch in "*?${"):
                continue
            if "..." in tok:
                continue  # elided in prose, e.g. `axolotl train configs/...yaml`
            if (REPO / fw / tok).exists() or (REPO / tok).exists():
                continue
            bad.append(f"{doc}: {tok}")
    assert not bad, "paths referenced in commands but absent:\n  " + "\n  ".join(bad)


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_generated_paths_have_a_documented_generator(fw):
    """Paths under data/ and outputs/ need not exist -- they are gitignored and generated.

    What must exist is the instruction that makes them. A reader who hits a missing
    `data/med_triage_eval.jsonl` in a fresh clone has to be able to find out what to run.
    """
    lines = _all_shell_lines(fw)
    refs_generated = [
        (doc, ln)
        for doc, ln in lines
        for root in GENERATED_ROOTS
        if re.search(rf"(?<![\w/.]){root}/", ln)
    ]
    if not refs_generated:
        pytest.skip(f"{fw} docs reference nothing under {'/, '.join(GENERATED_ROOTS)}/")

    joined = "\n".join(_framework_docs(fw).values())
    assert "build_dataset" in joined, (
        f"{fw} docs reference {len(refs_generated)} generated path(s) but never name "
        f"build_dataset, so a reader with an empty data/ has nothing to go on"
    )


# --- 3 & 4. `python -m` modules, and their flags ----------------------------------------

DASH_M = re.compile(r"python[\d.]*\s+(?:-\w+\s+)*-m\s+([\w.]+)((?:\s+--?[\w-]+)*)")


def _module_file(fw: str, dotted: str) -> Path | None:
    if not dotted.startswith("src.triage."):
        return None  # third-party entrypoints (pytest, axolotl.cli.main, venv, pip)
    return REPO / fw / (dotted.replace(".", "/") + ".py")


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_every_dash_m_module_resolves(fw):
    bad = []
    for doc, line in _all_shell_lines(fw):
        for dotted, _flags in DASH_M.findall(line):
            path = _module_file(fw, dotted)
            if path is not None and not path.is_file():
                bad.append(f"{doc}: python -m {dotted} -> {path.relative_to(REPO)}")
    assert not bad, "`python -m` targets that do not exist:\n  " + "\n  ".join(bad)


def _argparse_options(path: Path) -> set[str]:
    """Option strings passed to add_argument(), read with ast rather than by importing."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    opts: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("-"):
                    opts.add(arg.value)
    return opts


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_documented_flags_are_real_options(fw):
    bad = []
    for doc, line in _all_shell_lines(fw):
        for dotted, flags in DASH_M.findall(line):
            path = _module_file(fw, dotted)
            if path is None or not path.is_file():
                continue
            known = _argparse_options(path)
            if not known:
                continue  # module takes no options; nothing to check against
            for flag in re.findall(r"(?<!\w)--[\w-]+", flags):
                if flag not in known:
                    bad.append(f"{doc}: `python -m {dotted} {flag}` is not an option")
    assert not bad, "flags that argparse would reject:\n  " + "\n  ".join(bad)


# --- 5. retired repo names --------------------------------------------------------------

#: `.ipynb` is kept although no notebooks are committed any more. These sweeps -- retired repo
#: names, repo URLs -- are the ones whose whole job is to find a stale string wherever it hides,
#: so the set should cover file kinds this repo *might* grow rather than only the ones it has.
TEXT_SUFFIXES = {".md", ".py", ".yaml", ".yml", ".sh", ".txt", ".ini", ".ipynb"}


#: This file necessarily spells out the names and URL shapes it is banning, so scanning it
#: would always find them. It is the vocabulary, not a violation.
SELF = Path(__file__).resolve()


#: Pruned during the walk, not filtered afterwards. `rglob` would descend into a
#: developer's `.venv` (tens of thousands of files) before discarding it, which took the
#: repo-level suite from ~2s to ~140s the moment anyone followed a tutorial's Step 1.
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "outputs",
             ".ipynb_checkpoints"}


def _tracked_text_files() -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix not in TEXT_SUFFIXES or p.resolve() == SELF:
                continue
            out.append(p)
    return out


def test_no_retired_repo_names_outside_the_allowlist():
    bad = []
    for path in _tracked_text_files():
        rel = str(path.relative_to(REPO))
        if rel in RETIRED_NAME_ALLOWLIST:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in RETIRED_NAMES:
            if name in text:
                lineno = next(
                    (i for i, ln in enumerate(text.splitlines(), 1) if name in ln), "?"
                )
                bad.append(f"{rel}:{lineno} mentions {name!r}")
    assert not bad, (
        "the three pre-merge repo names must not appear outside the allowlist:\n  "
        + "\n  ".join(bad)
    )


def test_the_allowlist_is_not_stale():
    """Every allowlisted file must still contain a retired name, or the entry should go."""
    for rel in sorted(RETIRED_NAME_ALLOWLIST):
        path = REPO / rel
        if not path.is_file():
            pytest.fail(f"allowlisted {rel} no longer exists; drop it from the allowlist")
        text = path.read_text(encoding="utf-8", errors="replace")
        assert any(n in text for n in RETIRED_NAMES), (
            f"{rel} is allowlisted for a retired repo name but no longer contains one -- "
            f"remove it from RETIRED_NAME_ALLOWLIST so the exemption does not outlive its "
            f"reason"
        )


# --- 6. markdown links ------------------------------------------------------------------

MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _markdown_sources() -> list[tuple[str, Path, str]]:
    """(label, directory the links are relative to, text) for every markdown surface."""
    out = [("README.md", REPO, (REPO / "README.md").read_text(encoding="utf-8"))]
    for p in sorted((REPO / "docs").glob("*.md")):
        out.append((f"docs/{p.name}", REPO / "docs", p.read_text(encoding="utf-8")))
    for fw in FRAMEWORKS:
        for label, text in _framework_docs(fw).items():
            out.append((label, REPO / fw, text))
    return out


def test_every_relative_markdown_link_resolves():
    """This is what keeps each framework's docs in its own directory.

    All the intra-framework links are bare same-directory filenames, so moving any doc --
    hoisting a TIPS file into docs/, say -- breaks its inbound links silently on GitHub. Here
    it breaks a test instead.
    """
    bad = []
    for label, base, text in _markdown_sources():
        for target in MD_LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue  # pure anchor
            if not (base / path_part).exists():
                bad.append(f"{label} -> {target}")
    assert not bad, "broken relative markdown links:\n  " + "\n  ".join(bad)


# --- 7. self-referencing URLs ------------------------------------------------------------

SELF_URL = re.compile(
    r"(github\.com/ibm-granite-community|github\.ibm\.com/hludwig)/([\w.-]+)"
)


def test_all_self_references_point_at_this_repo():
    bad = []
    for path in _tracked_text_files():
        rel = str(path.relative_to(REPO))
        if rel in RETIRED_NAME_ALLOWLIST:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for owner, slug in SELF_URL.findall(text):
            if slug.removesuffix(".git") != REPO_SLUG:
                bad.append(f"{rel}: {owner}/{slug}")
    assert not bad, (
        f"self-references not pointing at {REPO_SLUG}:\n  " + "\n  ".join(bad)
    )


# --- 10. `expect:` and test-count claims ------------------------------------------------

#: "90 passed", "125 tests", "90 assertions" -- all three are suite-size claims in this repo.
#: `assertions` was added after a doc was found claiming "the 86 assertions that pin all of it"
#: while the suite had 90. Two independent reasons that was invisible: the file it lived in was
#: not scanned at all, and the noun was one this pattern did not list. Either alone would have
#: hidden it, which is why both were fixed -- the noun list is the half that still earns its
#: keep, since "N assertions" is a phrasing any doc might reach for.
COUNT_CLAIM = re.compile(r"(\d+)\s+(?:passed|tests|assertions)\b")


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_documented_test_counts_are_current(fw):
    """Every doc in a framework must claim the same, correct, number of tests.

    The counts drifted before: three separate places named it and only some were updated.

    Scope note, kept because it is the lesson rather than the mechanism: this check once
    missed a stale count entirely because it only looked at the file *names* in `DOC_NAMES`.
    Two committed notebooks carried the number too, one of them three suite revisions out of
    date in the same "further reading" sentence its TUTORIAL.md got right. The notebooks have
    since been removed, so there is nothing extra to scan -- but the failure mode was "a copy
    of the number living somewhere this function does not look", and that is still the thing
    to check when adding a new kind of document.
    """
    expected = EXPECTED_TEST_COUNTS[fw]
    allowed = {expected}
    if fw in EXPECTED_TEST_COUNTS_WITHOUT_EXTRAS:
        allowed.add(EXPECTED_TEST_COUNTS_WITHOUT_EXTRAS[fw])
    docs = dict(_framework_docs(fw))
    bad = []
    for doc, text in docs.items():
        # RUN.md is a transcript of one past execution. Its counts were true at that commit
        # and are not claims about the suite as it stands; see its provenance header.
        if doc.endswith("/RUN.md"):
            continue
        for m in COUNT_CLAIM.finditer(text):
            claimed = int(m.group(1))
            # Only treat it as a suite-size claim if something nearby says it is one.
            # `tests/` and `suite` are here because the count also appears in the
            # file-inventory tables, as a bare cell like "| `tests/` | 125 tests; ... |",
            # which names no command and so escaped the pytest-only trigger.
            window = text[max(0, m.start() - 120) : m.end() + 40].lower()
            if not any(w in window for w in ("pytest", "expect", "tests/", "suite")):
                continue
            # "(64 tests at that commit)" is history, not a claim about the suite today.
            if HISTORICAL_COUNT in window:
                continue
            if claimed not in allowed:
                bad.append(f"{doc}: claims {claimed}, suite has {expected}")
    assert not bad, (
        "stale test-count claims:\n  " + "\n  ".join(bad)
        + f"\n(expected {sorted(allowed)} for {fw}; run the suite and update "
        f"EXPECTED_TEST_COUNTS -- and EXPECTED_TEST_COUNTS_WITHOUT_EXTRAS if the "
        f"skipped-extras figure moved too)"
    )


def test_root_readme_agrees_with_the_expected_counts():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    for fw, n in EXPECTED_TEST_COUNTS.items():
        assert f"{n} passed" in text, (
            f"root README does not state '{n} passed' for {fw}; the status table and the "
            f"suites have drifted apart"
        )


def test_comparison_offline_test_counts_match():
    """docs/comparison.md's one-screen table states the three suite sizes too.

    It needs its own assertion for two reasons, and both are why it went stale unnoticed
    while every other copy was updated: `DOC_NAMES` above covers only each framework's
    README/TUTORIAL/RUN, so `docs/` is never scanned for counts at all -- and even if it
    were, `test_documented_test_counts_are_current` only treats a number as a suite-size
    claim when "pytest" or "expect" appears within ~120 characters, which a bare table cell
    like `| **Offline tests** | 90 | 82 | 125 |` does not satisfy.

    So the general heuristic could not see this row by construction. A fifth copy of a number
    in a place no guard reaches is exactly the shape of the four other drifts this repo has
    had; the fix is a specific assertion rather than a wider net.

    Column order is read from the table header rather than assumed, so reordering the
    frameworks cannot silently transpose the values.
    """
    text = (REPO / "docs" / "comparison.md").read_text(encoding="utf-8")

    header = next(
        (ln for ln in text.splitlines() if all(f"../{fw}/" in ln for fw in EXPECTED_TEST_COUNTS)),
        None,
    )
    assert header, (
        "could not find comparison.md's one-screen table header (a row linking all three "
        "framework directories); if the table was restructured, update this test with it"
    )
    order = [fw for _, fw in sorted((header.index(f"../{fw}/"), fw) for fw in EXPECTED_TEST_COUNTS)]

    row = next((ln for ln in text.splitlines() if "Offline tests" in ln), None)
    assert row, "comparison.md no longer has an 'Offline tests' row"

    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    claimed = [int(c) for c in cells if c.isdigit()]
    assert len(claimed) == len(order), (
        f"expected {len(order)} numeric cells in the Offline tests row, got {claimed} "
        f"from {row!r}"
    )

    actual = dict(zip(order, claimed))
    bad = {fw: n for fw, n in actual.items() if n != EXPECTED_TEST_COUNTS[fw]}
    assert not bad, (
        "docs/comparison.md's Offline tests row is stale: "
        + ", ".join(f"{fw} claims {n}, suite has {EXPECTED_TEST_COUNTS[fw]}" for fw, n in bad.items())
    )
