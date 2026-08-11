"""Repository experiment scripts importable for guarded orchestration.

The shared Conda environment may contain an editable installation from another
checkout. Running ``python -m scripts...`` must always bind to this checkout's
source tree, so insert its ``src`` directory before importing script modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_SRC = Path(__file__).resolve().parents[1] / "src"
_source = str(_REPOSITORY_SRC)
if sys.path[0] != _source:
    sys.path.insert(0, _source)
