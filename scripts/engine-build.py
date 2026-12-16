#!/usr/bin/env python3
"""Build and run named renderer tests without a game checkout."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument('--lock', action='store_true', help='resolve workspace dependency versions')
mode.add_argument('--test', action='store_true', help='pass remaining arguments to cargo test')
mode.add_argument('--build', action='store_true', help='build both libraries')
# Retain the separator between Cargo options and named test filters.
argv = sys.argv[1:]
split = argv.index('--test') + 1 if '--test' in argv else len(argv)
args = parser.parse_args(argv[:split])
if args.lock:
    command = ['generate-lockfile']
elif args.build:
    command = ['build', '--locked']
else:
    command = ['test', '--locked', *argv[split:]]
raise SystemExit(subprocess.run(['cargo', *command], cwd=ROOT).returncode)
