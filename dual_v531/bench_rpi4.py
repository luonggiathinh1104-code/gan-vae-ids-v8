# -*- coding: utf-8 -*-
"""Same-codebase alternating paired benchmark for Raspberry Pi 4 & PC (FP32 vs Q8_0 W8A32 x EE OFF/S2, ORT/BLAS=1).
Automatically cross-checks Linux Peak RSS with /usr/bin/time -v alongside /proc/self/status VmHWM and ru_maxrss."""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SINGLE_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def _parse_usr_bin_time_max_rss_mib(stderr_text: str):
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    return round(float(m.group(1)) / 1024.0, 3) if m else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paired alternating FP32 vs Q8_0 W8A32 benchmark (ORT/BLAS=1)")
    ap.add_argument("--pcap", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--limit-packets", type=int, default=0)
    ap.add_argument("--save-preds-dir", type=Path, default=None, help="Optional dir to save predictions.npz from round 1 for parity check")
    args = ap.parse_args(argv)

    out_dir = args.out.absolute()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_preds_dir is not None:
        args.save_preds_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ); env.update(SINGLE_THREAD_ENV)
    usr_time = shutil.which("/usr/bin/time") if os.name != "nt" else None
    configs = (
        ("fp32", "kish-dual-joint"),
        ("fp32", "kish-dual-ee-s2"),
        ("q8_0_w8a32", "kish-dual-joint"),
        ("q8_0_w8a32", "kish-dual-ee-s2"),
    )
    rounds_data = {f"{p}__{m}": [] for p, m in configs}

    with tempfile.TemporaryDirectory(prefix="dual_v531_bench_") as td:
        for r_idx in range(1, max(1, int(args.rounds)) + 1):
            order = list(configs) if (r_idx % 2 == 1) else list(reversed(configs))
            print(f"--- Round {r_idx}/{args.rounds} ---", flush=True)
            for prec, mode in order:
                key = f"{prec}__{mode}"
                od = Path(td) / f"r{r_idx}_{key}"
                base_cmd = [
                    sys.executable, "-B", "-X", "utf8", str(HERE / "ids.py"),
                    "--precision", prec, "--mode", mode, "--ort-threads", "1",
                    "--pcap", *[str(p) for p in args.pcap], "--out", str(od), "--no-traces",
                ]
                if args.limit_packets > 0:
                    base_cmd += ["--limit-packets", str(args.limit_packets)]
                cmd = ([usr_time, "-v"] + base_cmd) if usr_time else base_cmd
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                sm = json.loads((od / "summary.json").read_text("utf-8"))
                t_rss_mib = _parse_usr_bin_time_max_rss_mib(proc.stderr) if usr_time else None
                mem = sm["memory_mib"]
                rec = {
                    "round": r_idx, "precision": prec, "mode": mode,
                    "packets": sm["counters"]["emitted"], "alerts": sm["alerts_positive"],
                    "wall_seconds": sm["wall_seconds"], "cpu_seconds": sm["cpu_seconds"],
                    "throughput_pkt_s": sm["throughput_pkt_s"],
                    "peak_rss_mib": mem["peak_rss_mib"], "current_rss_mib": mem["current_rss_mib"],
                    "ru_maxrss_mib": mem["ru_maxrss_mib"], "peak_rss_source": mem["peak_rss_source"],
                    "usr_bin_time_max_rss_mib": t_rss_mib,
                    "decoder_skip_rate": sm["early_exit_telemetry"]["decoder_skip_rate"],
                    "decoder_rows_executed": sm["early_exit_telemetry"]["decoder_rows_executed"],
                    "decoder_calls": sm["early_exit_telemetry"]["decoder_calls"],
                }
                rounds_data[key].append(rec)
                if r_idx == 1 and args.save_preds_dir is not None:
                    shutil.copy2(od / "predictions.npz", args.save_preds_dir / f"{key}_predictions.npz")
                print(
                    f"  [R{r_idx} {key:28s}] wall={rec['wall_seconds']:.3f}s | {rec['throughput_pkt_s']:,.1f} pkt/s | "
                    f"peakRSS={rec['peak_rss_mib']} MiB (time-v={t_rss_mib}, curr={rec['current_rss_mib']}) | "
                    f"dec_skip={rec['decoder_skip_rate']*100:.2f}% | alerts={rec['alerts']}",
                    flush=True,
                )

    medians = {}
    for key, rows in rounds_data.items():
        ws = [x["wall_seconds"] for x in rows]
        tp = [x["throughput_pkt_s"] for x in rows]
        pk = [x["peak_rss_mib"] for x in rows if x["peak_rss_mib"] is not None]
        tv = [x["usr_bin_time_max_rss_mib"] for x in rows if x["usr_bin_time_max_rss_mib"] is not None]
        medians[key] = {
            "rounds": len(rows), "packets": rows[0]["packets"], "alerts": rows[0]["alerts"],
            "wall_seconds_median": round(float(np.median(ws)), 4),
            "wall_seconds_min": round(float(np.min(ws)), 4),
            "wall_seconds_max": round(float(np.max(ws)), 4),
            "throughput_pkt_s_median": round(float(np.median(tp)), 2),
            "peak_rss_mib_median": round(float(np.median(pk)), 3) if pk else None,
            "usr_bin_time_max_rss_mib_median": round(float(np.median(tv)), 3) if tv else None,
            "peak_rss_source": rows[0]["peak_rss_source"],
            "decoder_skip_rate": rows[0]["decoder_skip_rate"],
            "decoder_rows_executed": rows[0]["decoder_rows_executed"],
            "decoder_calls": rows[0]["decoder_calls"],
        }

    # Paired speedups
    w_fj = medians["fp32__kish-dual-joint"]["wall_seconds_median"]
    w_qj = medians["q8_0_w8a32__kish-dual-joint"]["wall_seconds_median"]
    w_qe = medians["q8_0_w8a32__kish-dual-ee-s2"]["wall_seconds_median"]
    w_fe = medians["fp32__kish-dual-ee-s2"]["wall_seconds_median"]

    rep = {
        "schema_version": "dual_v531_benchmark_v1",
        "host": {
            "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "usr_bin_time_used": bool(usr_time),
        },
        "pcaps": [str(p) for p in args.pcap],
        "rounds": int(args.rounds),
        "medians": medians,
        "paired_comparisons": {
            "q80_ee_s2_vs_q80_joint_time_reduction_pct": round((1.0 - w_qe / w_qj) * 100.0, 2),
            "fp32_ee_s2_vs_fp32_joint_time_reduction_pct": round((1.0 - w_fe / w_fj) * 100.0, 2),
            "q80_ee_s2_vs_fp32_joint_time_reduction_pct": round((1.0 - w_qe / w_fj) * 100.0, 2),
        },
        "per_round": rounds_data,
    }
    (out_dir / "BENCHMARK_SUMMARY.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[BENCH DONE] -> {out_dir / 'BENCHMARK_SUMMARY.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
