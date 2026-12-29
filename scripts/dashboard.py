"""
Launch the Shiny dashboard.

Usage:
    shiny run scripts/dashboard.py
    shiny run scripts/dashboard.py --port 8080
"""

from pathlib import Path
import sys

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print(f'{60*'—'}\n {PROJECT_ROOT} \n{60*'—'}')
from jf_dashboard.app import app  # noqa: F401  (Shiny auto-discovers `app`)