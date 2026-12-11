r"""Run from host_v1:  .venv313\Scripts\python.exe -m pytest -q tests"""
import sys
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
# Precedence: host_v1 > experiments > gateway_v1 > tests
for path in (Path(__file__).resolve().parent,
             HOST.parent / 'gateway_v1',
             HOST / 'experiments',
             HOST):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
