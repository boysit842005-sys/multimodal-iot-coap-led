"""Python 3.4+-compatible Ubuntu VM environment snapshot for reproducibility."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime


def run_cmd(args):
    try:
        return subprocess.check_output(args, stderr=subprocess.STDOUT).decode('utf-8', errors='replace').strip()
    except Exception as exc:
        return 'UNAVAILABLE: ' + str(exc)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contiki', default=os.path.expanduser('~/contiki'))
    parser.add_argument('--project', default=None,
                        help='Path to multimodal-led project (default: <contiki>/examples/multimodal-led)')
    parser.add_argument('--simulation', default=None, help='Optional extra .csc file to hash')
    parser.add_argument('--out', default='environment_vm.json')
    args = parser.parse_args()

    contiki_root = os.path.abspath(args.contiki)
    project_dir = os.path.abspath(args.project) if args.project else os.path.join(
        contiki_root, 'examples', 'multimodal-led')
    gateway_dir = os.path.dirname(os.path.abspath(__file__))

    build_info_path = os.path.join(project_dir, 'build', 'current', 'build-info.txt')
    build_info = None
    if os.path.isfile(build_info_path):
        with open(build_info_path, 'r') as f:
            build_info = f.read().strip()

    result = {
        'utc': datetime.utcnow().isoformat() + 'Z',
        'os': platform.platform(),
        'python': sys.version,
        'contiki_path': contiki_root,
        'project_path': project_dir,
        'contiki_git': run_cmd(['git', '-C', contiki_root, 'describe', '--always', '--tags', '--dirty']),
        'contiki_commit': run_cmd(['git', '-C', contiki_root, 'rev-parse', 'HEAD']),
        'compiler': run_cmd(['msp430-gcc', '--version']),
        'java': run_cmd(['java', '-version']),
        'ipv6_route': run_cmd(['ip', '-6', 'route']),
        'build_info': build_info,
        'file_sha256': {},
        'mote_type': 'Sky (verify in simulation .csc)',
        'virtualizer': 'Record VMware/VirtualBox name and version on Windows manually',
    }

    candidates = [
        os.path.join(gateway_dir, 'gateway.py'),
        os.path.join(gateway_dir, 'load_gen.py'),
        os.path.join(gateway_dir, 'test_coap.py'),
        os.path.join(project_dir, 'project-conf.h'),
        os.path.join(project_dir, 'Makefile'),
        os.path.join(project_dir, 'build.sh'),
        os.path.join(project_dir, 'er-example-server.c'),
        os.path.join(project_dir, 'resources', 'res-actuator.c'),
        os.path.join(project_dir, 'multimodal-v3.csc'),
        os.path.join(project_dir, 'powertracker_dump.js'),
        os.path.join(project_dir, 'build', 'current', 'node.sky'),
        os.path.join(project_dir, 'build', 'current', 'border-router.sky'),
    ]
    if args.simulation:
        candidates.append(args.simulation)

    for path in candidates:
        if os.path.isfile(path):
            result['file_sha256'][os.path.abspath(path)] = sha256(path)

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(args.out)


if __name__ == '__main__':
    main()
