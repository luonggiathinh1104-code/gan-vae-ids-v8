# -*- coding: utf-8 -*-
"""Atomic checkpoint save/load for Dual V5.3.1 Deployment Clean runtime."""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

CHECKPOINT_SCHEMA = "dual_v531_checkpoint_v1"
META_NAME = "checkpoint_meta.json"
STATE_NAME = "checkpoint_state.npz"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, p)


def save_checkpoint_atomic(ckpt_dir: Path, meta: dict, arrays: Dict[str, np.ndarray]) -> dict:
    d = Path(ckpt_dir); d.mkdir(parents=True, exist_ok=True)
    sp = d / STATE_NAME; tmp_npz = d / (STATE_NAME + ".tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    with tmp_npz.open("r+b") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp_npz, sp)
    out = dict(meta)
    out["schema_version"] = CHECKPOINT_SCHEMA
    out["state_npz_sha256"] = _sha256_file(sp)
    out["state_npz_bytes"] = int(sp.stat().st_size)
    _write_text_atomic(d / META_NAME, json.dumps(out, indent=2) + "\n")
    return out


def load_and_validate_checkpoint(
    ckpt_dir: Path,
    expected_stream_config: dict,
    expected_artifact_hashes: Dict[str, str],
    expected_input_files: list,
) -> Tuple[dict, Dict[str, np.ndarray]]:
    d = Path(ckpt_dir); mp = d / META_NAME; sp = d / STATE_NAME
    if not mp.is_file() or not sp.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint in {d}")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Incompatible checkpoint schema: {meta.get('schema_version')!r}")
    if _sha256_file(sp) != meta.get("state_npz_sha256"):
        raise ValueError("Checkpoint NPZ SHA-256 mismatch")
    if meta.get("stream_config") != expected_stream_config:
        raise ValueError("Checkpoint stream_config mismatch")
    if meta.get("artifact_hashes") != expected_artifact_hashes:
        raise ValueError("Checkpoint artifact_hashes mismatch")
    if meta.get("input_files") != expected_input_files:
        raise ValueError("Checkpoint input_files mismatch")
    with np.load(sp, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    return meta, arrays
