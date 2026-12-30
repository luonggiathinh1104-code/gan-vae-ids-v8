# -*- coding: utf-8 -*-
"""Standalone CLI entrypoint for Dual V5.3.1 Deployment Clean (Q8_0 W8A32 + Stage-2 Early Exit)."""
import os
for _k, _v in {
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE",
    "PYTHONDONTWRITEBYTECODE": "1",
}.items():
    os.environ[_k] = _v

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dual_v531_runtime.artifacts import PRECISIONS, load_runtime_bundle
from dual_v531_runtime.env_guard import verify_single_thread_blas
from dual_v531_runtime.processor import DEPLOYMENT_MODES, run_offline_pcaps, run_replay_or_live_stream


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dual V5.3.1 Deployment Clean GAN-VAE IDS (Q8_0 W8A32 + Stage-2 EE)")
    ap.add_argument("--precision", choices=PRECISIONS, default="q8_0_w8a32")
    ap.add_argument("--mode", choices=DEPLOYMENT_MODES, default="kish-dual-ee-s2")
    ap.add_argument("--ort-threads", type=int, default=1)
    ap.add_argument("--pcap", nargs="*", type=Path, default=None)
    ap.add_argument("--replay", nargs="*", type=Path, default=None)
    ap.add_argument("--stdin-pcap", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=HERE / "artifacts")
    ap.add_argument("--max-packets", type=int, default=512)
    ap.add_argument("--max-buffer-seconds", type=float, default=10.0)
    ap.add_argument("--limit-packets", type=int, default=0)
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--strict-threads", action="store_true")
    args = ap.parse_args(argv)

    verify_single_thread_blas(strict=bool(args.strict_threads))
    bundle = load_runtime_bundle(args.artifacts_dir, precision=args.precision, ort_threads=args.ort_threads)
    if args.stdin_pcap:
        res = run_replay_or_live_stream("stdin_pcap", bundle, args.out, mode=args.mode, max_packets=args.max_packets, max_buffer_seconds=args.max_buffer_seconds, limit_packets=args.limit_packets)
    elif args.replay:
        res = run_replay_or_live_stream("replay_pcap", bundle, args.out, mode=args.mode, pcap_paths=args.replay, max_packets=args.max_packets, max_buffer_seconds=args.max_buffer_seconds, limit_packets=args.limit_packets)
    elif args.pcap:
        res = run_offline_pcaps(args.pcap, bundle, args.out, mode=args.mode, max_packets=args.max_packets, max_buffer_seconds=args.max_buffer_seconds, limit_packets=args.limit_packets, stop_after=args.stop_after, resume_dir=args.resume, write_traces=(not args.no_traces))
    else:
        ap.error("Specify one of --pcap, --replay, or --stdin-pcap")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
