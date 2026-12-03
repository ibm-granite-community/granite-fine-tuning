"""Every framework must *choose* an attention implementation, not inherit one.

This file exists because the same lesson has now been lost twice in this repo, both times
the same way: one framework learned something expensive, wrote it down, and the knowledge
did not reach its siblings -- so the next person to touch a sibling reintroduced the bug.

**First instance: `python -u`.** granite-build hit block-buffered output on a multi-hour
cluster run, fixed it, and pinned it in its own suite. axolotl/ and llama-factory/ never got
the fix; their wrappers produced 90 minutes of invisible output before anyone noticed. The
repair was not just adding `-u` -- it was a *cross-framework* assertion, so the fix could
not survive in one framework and be absent in another.

**Second instance: attention.** The pre-merge llama-factory repo shipped
`flash_attn: disabled` under a 20-line comment recording four single-GPU probes from
2026-08-29 that isolated the attention implementation as the only variable that mattered for
granite-4.2-3b.
Merge commit 0203d71 dropped the key and the comment together, and QLoRA training diverged
for ten days -- `grad_norm: nan`, `loss: 0`, a dead adapter, exit code 0. Nothing caught it,
because nothing asserted it. This file is the cross-framework assertion, written in the shape
of the `-u` one for the same reason.

## What is asserted, and why it is not "they must all agree"

The three frameworks legitimately run *different* attention kernels, because they run on
different stacks:

  granite-build   `use_flash_attn: true`   -- its step image ships flash-attn, so FA2 is available
  llama-factory   `flash_attn: disabled`   -- no nvcc for a flash-attn build, and SDPA's backward
                                              is broken for this checkpoint on transformers 5.6.0
  axolotl         `attn_implementation: eager`
                                           -- the one value that cannot hit that backward bug on
                                              any transformers version it might be pinned to

So value parity is the wrong invariant. The right one is that the choice is **explicit**:
written in the config where a reviewer can see it, a reader can grep it, and a merge cannot
silently drop it.

That is precisely the property the llama-factory bug violated. LLaMA Factory 0.9.5 defaults
`flash_attn` to `AttentionFunction.AUTO`, and on AUTO `configure_attn_implementation` does a
bare `return` without setting anything -- so transformers falls back to its own default,
`sdpa`. Nobody ever wrote "sdpa" anywhere. It was selected *by omission*, which is why
deleting a line was enough to change the kernel, and why no reviewer could have spotted the
change by reading the diff for a value. An inherited default is invisible; an inherited
default that differs per dependency version is worse than invisible.

## The axolotl gap, and how it was closed

axolotl's config used to set no attention key at all, and this test carried a strict xfail
marking that a known gap. It now sets `attn_implementation: eager`, so the xfail is gone. The
reasoning is recorded here rather than in a commit message, because the earlier revision of
this docstring argued *against* closing it by picking a value, and a reader deserves to see
why that argument was answered rather than ignored.

The objection was sound as stated: axolotl's evidence -- a real 225-step run, 0 NaN steps,
`grad_norm` 0.027-0.65 -- is evidence about `sdpa` under `transformers==5.14.1`, which is what
axolotl 0.18.0 pins. llama-factory is capped at `<= 5.6.0`, so the two ran *the same kernel
name against different code*, and the honest reading of the combined evidence is "SDPA is
broken for granite-4.2 on transformers 5.6.0 and fixed by 5.14.1", not "SDPA is fine". Pinning
`sdpa` on that basis would convert a version-dependent accident into a deliberate-looking
commitment, and would pin the *broken* path the moment anyone moved axolotl's transformers
downward.

`eager` is not the same kind of choice. It is the one value that cannot reach the known
failure on any transformers version axolotl might be pinned to, so it needs no version
evidence to justify -- which is what distinguishes it from guessing a value to silence a
test.

**And the objection that eager costs throughput did not survive measurement.** When the key
was added, this docstring and axolotl's own docs said eager would be slower, on nothing but
the usual reputation of the kernel. A controlled 2-GPU A/B settled it: build `f36b8e89`
(eager) ran 360.7 s of `train_runtime` against `cd3b0bcd` (sdpa, same commit and corpus,
overridden with `--attn-implementation sdpa`) at 363.7 s, both with 0 non-finite gradients
over 225 steps -- eager marginally *faster*, well inside the spread that separates either
from `1b4e1afa`'s 369.8 s on the inherited default. At rank-32 QLoRA, 4k context and
micro-batch 1 with gradient checkpointing on, the kernel is not where the time goes. So the
choice costs nothing here and the prediction is deleted rather than softened; a larger batch
or longer context could still reverse it, which is an argument for measuring, not for
guessing again.

### Why the gap was worse than "undeclared": under axolotl it was unobservable

Confirmed against a real 2-GPU cluster run of axolotl's own pipeline, and it changes how
urgent this is. In llama-factory the inherited kernel was at least *printed* -- transformers
logs "Using torch SDPA for faster training and inference.", which is what eventually made the
ten-day bug findable at all. Axolotl logs no equivalent banner. It does print its entire
resolved config at startup, but via `model_dump(exclude_none=True)`
(axolotl/utils/config/__init__.py), so a key nobody set is *omitted* rather than rendered as
null. And `normalize_attn_implementation` strips the legacy per-kernel booleans after mapping
them, so those never appear either.

The consequence, verified on the run's log: grepping it for `attn_implementation`,
`sdp_attention`, `eager_attention` and `flash_attention` returns nothing whatsoever. Not "it
says sdpa" -- nothing. There is no artefact of that run, anywhere, that records which backward
pass computed its gradients. Setting the key is therefore not only how you choose the kernel,
it is the only way to make the choice appear in the record afterwards.

That was the second reason to close it: leaving the key unset cost observability on top of
determinism. With `attn_implementation: eager` in the config, the same grep over a run's log
now returns the value, so an artefact of the run records which backward pass computed its
gradients.

The xfail that used to sit below was `strict=True` for exactly this moment -- adding the key
made the case XPASS, which pytest reports as a failure, so the marker could not outlive the
gap it documented.

Imports no framework code -- yaml and text only. See the root pytest.ini for why that matters.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: The triage training config, per framework. llama-factory's is named for the command that
#: consumes it (`llamafactory-cli train configs/granite42_qlora.yaml`) rather than for the
#: task, since its tutorial is organised around LLaMA Factory's own CLI.
CONFIG_REL = {
    "axolotl": "configs/granite42_3b_qlora_triage.yaml",
    "granite-build": "builds/triage-tune-eval.yaml",
    "llama-factory": "configs/granite42_qlora.yaml",
}

#: Per framework, the config keys that constitute an explicit choice of attention kernel.
#: Each framework's config schema is different, so there is no single key to look for.
#:
#: - llama-factory: LLaMA Factory's own `flash_attn` (auto | disabled | sdpa | fa2 | fa3).
#: - granite-build: `use_flash_attn`, this project's own key, rendered into the tuning step's
#:   config by src/triage/gb_build.py.
#: - axolotl: `attn_implementation` is the canonical field in Axolotl 0.18.0 and is listed
#:   first because it is the one to reach for. The per-kernel booleans after it are accepted
#:   but **deprecated**: `normalize_attn_implementation` in axolotl/utils/schemas/config.py
#:   warns, rewrites each to the equivalent `attn_implementation` value, and strips it -- and
#:   raises if both forms are set. They are still listed so that a config written against an
#:   older example satisfies this test; the point is that some choice is stated, not which.
#:
#:   An earlier revision of this comment said Axolotl "exposes one boolean per kernel rather
#:   than one enum", and named `sdp_attention` as the key its docs use. Both were read off
#:   this repo's own prose rather than off the pinned Axolotl source, in the one file whose
#:   subject is claims about attention that nobody checked. Verified against the 0.18.0 sdist.
ATTENTION_KEYS = {
    "axolotl": (
        "attn_implementation",
        "sdp_attention",
        "flash_attention",
        "eager_attention",
        "xformers_attention",
        "flex_attention",
    ),
    "llama-factory": ("flash_attn",),
    "granite-build": ("use_flash_attn",),
}


def _scalar_keys(text: str) -> dict[str, tuple[int, str]]:
    """`key: value` pairs at any nesting depth, by key -> (1-based line number, raw value).

    Deliberately a regex over the text rather than `yaml.safe_load`, for two reasons: the
    line number is needed for the failure message, and the comment attached to a key -- which
    is the thing whose loss caused this bug -- does not survive a YAML parse.

    Indentation is tolerated because granite-build's config is now a build YAML, where
    `use_flash_attn` legitimately lives several levels down inside `tuning_config` rather than
    at column 0. Matching at any depth does not weaken the guard: it is strictly more likely to
    find a stated choice, and the invariant being defended is "the config says", not "the
    config says at the top level". Checked when this was widened -- axolotl still sets none of
    its six keys at any indentation, so its strict xfail is unaffected.
    """
    out: dict[str, tuple[int, str]] = {}
    for i, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^\s*([A-Za-z_][\w.-]*)\s*:\s*(.*)$", line)
        if m:
            out[m.group(1)] = (i, m.group(2).split("#", 1)[0].strip())
    return out


def _attention_choice(fw: str) -> tuple[str, int, str] | None:
    """(key, line, value) for the attention key this framework's config sets, or None."""
    text = (REPO / fw / CONFIG_REL[fw]).read_text(encoding="utf-8")
    keys = _scalar_keys(text)
    for key in ATTENTION_KEYS[fw]:
        if key in keys:
            line, value = keys[key]
            return key, line, value
    return None


@pytest.mark.parametrize("fw", ("axolotl", "llama-factory", "granite-build"))
def test_framework_config_states_its_attention_implementation(fw):
    """The cross-framework guard. An unset attention key is an active choice of the default.

    Not "all three must match" -- they legitimately differ. "All three must say." The
    llama-factory divergence was caused by a key that was absent rather than wrong, so
    absence is what this test rejects.
    """
    choice = _attention_choice(fw)
    assert choice is not None, (
        f"{fw}/{CONFIG_REL[fw]} sets none of {', '.join(ATTENTION_KEYS[fw])}, so its attention "
        f"kernel is whatever the installed transformers happens to default to -- today "
        f"`sdpa`, whose backward pass produces nan gradients for granite-4.2-3b on at least "
        f"one of this repo's three stacks. State the choice in the config; see "
        f"{Path(__file__).name} for why absence is not neutral."
    )
    key, line, value = choice
    assert value, f"{fw}/{CONFIG_REL[fw]}:{line}: `{key}` is present but has no value"


def test_every_framework_has_a_triage_config():
    """Guards the parametrization above from silently testing nothing after a rename."""
    for fw in ATTENTION_KEYS:
        assert (REPO / fw / CONFIG_REL[fw]).is_file(), f"{fw}/{CONFIG_REL[fw]} is missing"


def test_llama_factory_chooses_eager_and_says_why_in_the_config():
    """The one framework whose value is load-bearing, pinned here as well as in its own suite.

    Duplicated across the two suites on purpose. `llama-factory/tests/` is where a developer
    working in that directory sees it; this file is where someone auditing all three
    frameworks at once sees it. The bug being guarded was invisible in exactly the gap
    between those two viewpoints.

    The comment requirement is not decoration. The value and its 20-line justification were
    dropped by the same merge hunk, and a bare `flash_attn: disabled` invites the next reader
    to "clean up" an unexplained non-default -- which is how the key came to be missing in the
    first place. A grep-able reason is what makes the setting survive contact with a merge.
    """
    path = REPO / "llama-factory" / CONFIG_REL["llama-factory"]
    text = path.read_text(encoding="utf-8")
    choice = _attention_choice("llama-factory")
    assert choice is not None, f"llama-factory/{CONFIG_REL['llama-factory']} does not set flash_attn"
    key, line, value = choice
    assert value == "disabled", (
        f"llama-factory/{CONFIG_REL['llama-factory']}:{line}: {key} is {value!r}, expected 'disabled' (eager). "
        f"`auto` resolves to sdpa, and sdpa's backward is nan for this checkpoint on "
        f"transformers 5.6.0."
    )

    lines = text.splitlines()
    # The comment block immediately above the key, plus any trailing comment on it.
    # Deliberately does not skip blank lines: a blank line means the comment belongs to
    # something else, and accepting it would let this pass on a neighbouring key's
    # justification -- the `### Numerical stabilizers` block a few lines up mentions
    # `grad_norm: nan`, so a looser walk would find a reason that is not about attention.
    block = []
    i = line - 2  # 0-based index of the line above
    while i >= 0 and lines[i].lstrip().startswith("#"):
        block.append(lines[i])
        i -= 1
    if "#" in lines[line - 1]:
        block.append(lines[line - 1].split("#", 1)[1])
    context = "\n".join(block).lower()

    assert any(w in context for w in ("nan", "grad_norm", "sdpa", "eager")), (
        f"llama-factory/{CONFIG_REL['llama-factory']}:{line} sets `{key}: {value}` with no adjacent comment "
        f"explaining why.\n\n"
        f"This is not a style rule. Merge 0203d71 removed the value and its 20-line "
        f"provenance in one hunk, and ten days of nan-gradient training followed -- the value "
        f"and the reason were lost together, and neither was recoverable from the other. A "
        f"non-default setting with no stated reason reads as clutter, so the next reader is "
        f"free to delete it in good faith, which is exactly what happened. Pinning only the "
        f"value would leave that door open.\n\n"
        f"Record the reason next to the key. The controlled GPU A/B is builds 720528a3 "
        f"(eager: 30/30 finite grads) vs 117bc336 (sdpa: 0/30, nan at step 1 with LR still "
        f"0), and the 2026-08-29 four-probe table is the original evidence."
    )
