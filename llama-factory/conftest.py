import sys
from pathlib import Path

HERE = Path(__file__).parent

# Make `src.triage` and `tools.*` importable without installing the project, and
# `granite42` importable the way tools/ and LLaMA Factory both see it.
for path in (HERE, HERE / "template"):
    sys.path.insert(0, str(path))
