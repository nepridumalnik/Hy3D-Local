"""Make the MCP package and scripts importable from tests without installing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for pkg in (ROOT / "mcp", ROOT / "scripts"):
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
