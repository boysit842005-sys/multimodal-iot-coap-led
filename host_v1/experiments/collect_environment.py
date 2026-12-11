"""Capture Windows host environment and source SHA-256 hashes for reproducibility."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

HOST_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    'vosk', 'sounddevice', 'mediapipe', 'opencv-contrib-python',
    'numpy', 'scipy', 'matplotlib', 'pytest', 'hypothesis',
)
SOURCE_FILES = (
    'main.py', 'arbitration.py', 'command_seq.py', 'voice.py',
    'gesture.py', 'audio_frontend.py', 'config.json',
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(vm_software: str = 'UNRECORDED') -> dict:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    hashes = {}
    for name in SOURCE_FILES:
        file = HOST_ROOT / name
        if file.is_file():
            hashes[name] = sha256(file)
    for script in sorted((HOST_ROOT / 'experiments').glob('*.py')):
        hashes['experiments/' + script.name] = sha256(script)
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        os=platform.platform(),
        python=sys.version,
        executable=sys.executable,
        vm_software_user_recorded=vm_software,
        packages=packages,
        source_sha256=hashes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path,
                        default=HOST_ROOT.parent / 'results' / 'environment_windows.json')
    parser.add_argument('--vm-software', default='UNRECORDED')
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(collect(args.vm_software), indent=2) + '\n', encoding='utf-8')
    print(args.out)


if __name__ == '__main__':
    main()
