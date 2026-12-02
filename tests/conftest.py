"""Make the MCP package importable from tests without installing it."""

import sys
from pathlib import Path

MCP_DIR = Path(__file__).resolve().parent.parent / "mcp"
if str(MCP_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_DIR))
