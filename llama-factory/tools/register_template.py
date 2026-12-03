"""Install the `granite42` chat template into LLaMA Factory's template registry.

LLaMA Factory resolves `template:` against a dict populated at import time of
`llamafactory/data/template.py`. There is no config key, entry point or env var that
loads a user template, so the registration has to live inside the package for
`llamafactory-cli` to see it -- including the worker processes that a multi-GPU run
spawns.

This script copies `template/granite42.py` into the package and appends four lines to
`template.py` that call it. Idempotent: re-run it any time, and always after
reinstalling or upgrading LLaMA Factory, which overwrites both files.

    python tools/register_template.py              # install or refresh
    python tools/register_template.py --check      # report status, exit 1 if absent
    python tools/register_template.py --uninstall  # remove

The appended block is also what an upstream pull request would contain.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MARKER_BEGIN = "# --- granite42 template (installed by tools/register_template.py) ---"
MARKER_END = "# --- end granite42 template ---"

BLOCK = f"""

{MARKER_BEGIN}
from .granite42 import register_granite42 as _register_granite42  # noqa: E402

_register_granite42()
{MARKER_END}
"""

HERE = Path(__file__).resolve().parent.parent
SOURCE = HERE / "template" / "granite42.py"


def locate_llamafactory() -> Path:
    """Return the installed `llamafactory` package directory."""
    try:
        import llamafactory
    except ImportError:
        sys.exit("LLaMA Factory is not importable. Install it first: pip install -r requirements.txt")

    pkg = Path(llamafactory.__file__).resolve().parent
    if not (pkg / "data" / "template.py").is_file():
        sys.exit(f"{pkg}/data/template.py not found -- unexpected LLaMA Factory layout.")

    return pkg


def strip_block(text: str) -> str:
    """Remove a previously installed block, if any."""
    if MARKER_BEGIN not in text:
        return text

    head, rest = text.split(MARKER_BEGIN, 1)
    if MARKER_END in rest:
        rest = rest.split(MARKER_END, 1)[1]
    else:  # truncated install; drop everything after the marker
        rest = ""

    return head.rstrip("\n") + "\n" + rest.lstrip("\n")


def install(pkg: Path) -> None:
    target_module = pkg / "data" / "granite42.py"
    template_py = pkg / "data" / "template.py"

    shutil.copyfile(SOURCE, target_module)

    text = template_py.read_text(encoding="utf-8")
    was_present = MARKER_BEGIN in text
    template_py.write_text(strip_block(text).rstrip("\n") + BLOCK, encoding="utf-8")

    verb = "refreshed" if was_present else "installed"
    print(f"granite42 {verb}:")
    print(f"  {target_module}")
    print(f"  {template_py}  (+4 lines)")


def uninstall(pkg: Path) -> None:
    target_module = pkg / "data" / "granite42.py"
    template_py = pkg / "data" / "template.py"

    text = template_py.read_text(encoding="utf-8")
    if MARKER_BEGIN in text:
        template_py.write_text(strip_block(text), encoding="utf-8")
        print(f"removed block from {template_py}")

    if target_module.is_file():
        target_module.unlink()
        print(f"removed {target_module}")


def check(pkg: Path) -> int:
    """Verify the template resolves through LLaMA Factory's own registry."""
    from llamafactory.data.template import TEMPLATES, ReasoningTemplate

    sys.path.insert(0, str(HERE / "template"))
    from granite42 import GRANITE42, THOUGHT_WORDS  # noqa: PLC0415

    if GRANITE42 not in TEMPLATES:
        print(f"granite42 is NOT registered. Run: python {Path(__file__).name}")
        return 1

    tpl = TEMPLATES[GRANITE42]
    problems = []
    if not isinstance(tpl, ReasoningTemplate):
        problems.append(f"template class is {type(tpl).__name__}, expected ReasoningTemplate")
    if tuple(tpl.thought_words) != tuple(THOUGHT_WORDS):
        problems.append(f"thought_words are {tpl.thought_words!r}, expected {THOUGHT_WORDS!r}")

    if problems:
        print("granite42 is registered but wrong:")
        for problem in problems:
            print(f"  {problem}")
        return 1

    print(f"granite42 registered: {type(tpl).__name__}, thought_words={tpl.thought_words!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report status without changing anything")
    mode.add_argument("--uninstall", action="store_true", help="remove the template from the package")
    args = parser.parse_args(argv)

    pkg = locate_llamafactory()

    if args.check:
        return check(pkg)

    if args.uninstall:
        uninstall(pkg)
        return 0

    install(pkg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
