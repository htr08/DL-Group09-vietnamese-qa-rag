#!/usr/bin/env python3
"""Deprecated compatibility alias. Use scripts/recalculate_week5_review.py."""
import subprocess
import sys
from pathlib import Path

target = Path(__file__).resolve().parent / "recalculate_week5_review.py"
raise SystemExit(subprocess.call([sys.executable, str(target), *sys.argv[1:]]))
