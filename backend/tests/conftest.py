"""Shared pytest configuration.

Makes ``vi`` importable when the package has not been pip-installed, so the suite runs
straight from a checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
