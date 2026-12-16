#!/usr/bin/env python3
"""Build and run named renderer tests without a game checkout."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument('--lock', action='store_true', help='resolve workspace dependency versions')
mode.add_argument('--test', nargs=argparse.REMAINDER, help='cargo test arguments')
mode.add_argument('--build', action='store_true', help='build both libraries')
args = parser.parse_args()
if args.lock:
    command = ['generate-lockfile']
elif args.build:
    command = ['build', '--locked']
else:
    command = ['test', '--locked', *args.test]
raise SystemExit(subprocess.run(['cargo', *command], cwd=ROOT).returncode)
