# -*- coding: utf-8 -*-
"""CLI entry point for V8.1 Edge GAN-VAE + EEFP (Torch-free ONNX FP32/INT8)."""
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'runtime'

for flag in ['--early-session-alerts', '--preserve-unverified-source-alerts']:
    if '--resume' not in sys.argv and flag not in sys.argv:
        sys.argv.append(flag)
if '--resume' not in sys.argv and '--early-probe-policy' not in sys.argv:
    sys.argv.extend(['--early-probe-policy', 'event'])
if '--freeze-marker' not in sys.argv:
    sys.argv.extend(['--freeze-marker', str(HERE / 'STOP_REQUESTED.json')])

sys.path.insert(0, str(HERE))
runpy.run_path(str(RUNTIME / 'run.py'), run_name='__main__')
