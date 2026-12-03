import sys
from pathlib import Path

# Make `src.triage` importable without installing the project.
sys.path.insert(0, str(Path(__file__).parent))
