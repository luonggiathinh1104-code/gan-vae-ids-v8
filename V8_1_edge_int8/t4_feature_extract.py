# -*- coding: utf-8 -*-
"""Shared Torch-free 71-feature extractor, normalizer, and mmap dataset cache for T4 baselines.

Uses the exact packet parser and 71-feature window aggregator (`runtime.core.features.record`
+ `window_features`) so every T4 baseline runs on the identical 71-feature representation as V8.1.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
DATN_ROOT = EDGE_ROOT.parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.core.features import FEATURES, record, window_features
from runtime.io.packet_io import open_capture

WINDOW_SIZE_DEFAULT = 1000
N_FEATURES = len(FEATURES)  # 71


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pcaps_to_features(pcap_specs, window_size: int = WINDOW_SIZE_DEFAULT):
    """Extract 71 float32 features per packet in bounded `window_size` windows.

    `pcap_specs` is an iterable of either:
      - Path / str (read full capture), or
      - (Path, skip_packets, limit_packets) tuple.
    Returns `(X_f32 [N, 71], extract_seconds)`.
    """
    t0 = time.perf_counter()
    chunks = []
    pending_raw = []
    pending_flow = []
    pending_dir = []

    def _flush():
        if not pending_raw:
            return
        feats = window_features(pending_raw, pending_flow, pending_dir)
        chunks.append(np.ascontiguousarray(feats, dtype=np.float32))
        pending_raw.clear()
        pending_flow.clear()
        pending_dir.clear()

    for spec in pcap_specs:
        if isinstance(spec, (str, Path)):
            path, skip_n, limit_n = Path(spec), 0, 0
        else:
            path, skip_n, limit_n = Path(spec[0]), int(spec[1]), int(spec[2])
        if not path.is_file():
            raise FileNotFoundError(f'Missing PCAP file: {path}')
        seen = 0
        taken = 0
        with path.open('rb') as src:
            link, packets, _ = open_capture(src)
            for _ts, pkt in packets:
                if seen < skip_n:
                    seen += 1
                    continue
                if limit_n and taken >= limit_n:
                    break
                raw, flow, direction = record(pkt, link)
                pending_raw.append(raw)
                pending_flow.append(flow)
                pending_dir.append(direction)
                taken += 1
                seen += 1
                if len(pending_raw) >= window_size:
                    _flush()
    _flush()
    elapsed = time.perf_counter() - t0
    if not chunks:
        return np.empty((0, N_FEATURES), dtype=np.float32), elapsed
    return np.concatenate(chunks, axis=0), elapsed


def fit_benign_normalizer(X_raw: np.ndarray) -> dict:
    """Fit log1p mean/std normalizer strictly on training slice."""
    lx = np.log1p(np.maximum(np.asarray(X_raw, dtype=np.float64), 0.0))
    center = np.mean(lx, axis=0)
    scale = np.std(lx, axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    return {
        'center': np.ascontiguousarray(center, dtype=np.float32),
        'scale': np.ascontiguousarray(scale, dtype=np.float32),
    }


def transform_71(X_raw: np.ndarray, norm: dict, clip_val: float = 20.0) -> np.ndarray:
    lx = np.log1p(np.maximum(np.asarray(X_raw, dtype=np.float32), np.float32(0.0)))
    z = (lx - norm['center']) / norm['scale']
    if clip_val is not None:
        np.clip(z, -float(clip_val), float(clip_val), out=z)
    return np.ascontiguousarray(z, dtype=np.float32)


def get_or_build_dataset_cache(
    cache_dir: Path,
    name: str,
    pcap_paths,
    y_u8: np.ndarray,
    expected_sha256s=None,
    window_size: int = WINDOW_SIZE_DEFAULT,
    force_rebuild: bool = False,
):
    """Build or reuse uncompressed memory-mappable `.npy` cache for a dataset."""
    ds_dir = Path(cache_dir) / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    x_path = ds_dir / 'X.npy'
    y_path = ds_dir / 'y.npy'
    meta_path = ds_dir / 'cache_meta.json'

    pcaps = [Path(p) for p in pcap_paths]
    if expected_sha256s is None:
        expected_sha256s = [sha256_file(p) for p in pcaps]
    else:
        expected_sha256s = list(expected_sha256s)
    y_arr = np.ascontiguousarray(y_u8, dtype=np.uint8)
    y_sha = sha256_bytes(y_arr.tobytes())

    if not force_rebuild and x_path.is_file() and y_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if (
                meta.get('pcap_sha256s') == expected_sha256s
                and meta.get('y_sha256') == y_sha
                and int(meta.get('packets', -1)) == int(len(y_arr))
                and int(meta.get('window_size', -1)) == int(window_size)
            ):
                X_mm = np.load(x_path, mmap_mode='r')
                if X_mm.shape == (len(y_arr), N_FEATURES):
                    return x_path, y_path, meta
        except Exception:
            pass

    X_f32, extract_sec = extract_pcaps_to_features(pcaps, window_size=window_size)
    if len(X_f32) != len(y_arr):
        raise ValueError(
            f'Feature/label length mismatch for {name}: X={len(X_f32)} vs y={len(y_arr)}'
        )
    np.save(x_path, np.ascontiguousarray(X_f32, dtype=np.float32))
    np.save(y_path, y_arr)
    meta = {
        'name': name,
        'packets': int(len(y_arr)),
        'n_features': N_FEATURES,
        'window_size': int(window_size),
        'extract_seconds': float(extract_sec),
        'extract_pkt_s': float(len(y_arr) / max(1e-9, extract_sec)),
        'pcap_paths': [str(p) for p in pcaps],
        'pcap_sha256s': expected_sha256s,
        'y_sha256': y_sha,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return x_path, y_path, meta


def load_4ds_specs() -> list:
    """Return specs for the 4 official datasets (`1,243,801` packets)."""
    cross_dir = DATN_ROOT / 'datasets' / 'eval_4ds'
    ids2020_dir = cross_dir / 'mqtt_ids2020_260k'

    m_ids = json.loads((ids2020_dir / 'INPUT.json').read_text(encoding='utf-8'))
    ids_pcap = (ids2020_dir / m_ids['pcap']) if not Path(m_ids['pcap']).is_absolute() else Path(m_ids['pcap'])
    ids_labels_bytes = (ids_pcap.parent / 'evaluation_labels.u8').read_bytes()
    ids_y = np.frombuffer(ids_labels_bytes, dtype=np.uint8).copy()

    specs = [
        {
            'name': 'mqtt_ids2020_260k',
            'pcaps': [ids_pcap],
            'y_u8': ids_y,
            'expected_sha256s': [sha256_file(ids_pcap)],
            'packets': int(len(ids_y)),
            'file_packets': [int(len(ids_y))],
        }
    ]

    plan = json.loads((cross_dir / 'PLAN.json').read_text(encoding='utf-8'))
    for ds_name in ('gothx_v1', 'mqttset', 'edge'):
        case = plan['datasets'][ds_name]
        pcaps = []
        y_parts = []
        shas = []
        file_packets = []
        for f in case['files']:
            p = (cross_dir / f['test_pcap']) if not Path(f['test_pcap']).is_absolute() else Path(f['test_pcap'])
            n_pkt = int(f['packets'])
            lbl = int(f['capture_label'])
            pcaps.append(p)
            shas.append(f.get('test_sha256') or sha256_file(p))
            y_parts.append(np.full(n_pkt, lbl, dtype=np.uint8))
            file_packets.append(n_pkt)
        y_ds = np.concatenate(y_parts)
        specs.append(
            {
                'name': ds_name,
                'pcaps': pcaps,
                'y_u8': y_ds,
                'expected_sha256s': shas,
                'packets': int(len(y_ds)),
                'file_packets': file_packets,
            }
        )
    return specs


def _resolve_locked_pcap(lock_dir: Path, entry: dict) -> Path:
    raw = Path(entry['file'])
    if raw.is_file():
        return raw
    name = entry.get('name') or raw.name
    for cand in (
        lock_dir.parent / 'pcaps' / 'benign' / name,
        lock_dir.parent / 'pcaps' / name,
        lock_dir / name,
    ):
        if cand.is_file():
            return cand
    return raw


def verify_and_load_locked_dir(lock_dir: Path) -> dict:
    """Verify LOCK.json SHA-256 digests and return locked dataset spec."""
    lock_dir = Path(lock_dir)
    lock_path = lock_dir / 'LOCK.json'
    if not lock_path.is_file():
        raise FileNotFoundError(f'Missing LOCK.json: {lock_path}')
    lock_doc = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock_doc.get('locked_before_first_model_run') is not True:
        raise ValueError('LOCK.json check failed: locked_before_first_model_run != true')

    pcaps = []
    shas = []
    for entry in lock_doc.get('inputs_pcaps', []):
        p = _resolve_locked_pcap(lock_dir, entry)
        if not p.is_file():
            raise FileNotFoundError(f'Missing locked PCAP: {p}')
        actual = sha256_file(p)
        if actual != entry['sha256']:
            raise ValueError(f'PCAP SHA-256 mismatch for {p}: {actual} != {entry["sha256"]}')
        entry['file'] = str(p)
        pcaps.append(p)
        shas.append(actual)

    artifacts = lock_doc.get('artifacts', {})
    for req_name in ('flow_labels.csv', 'packet_labels.u8', 'sample_50_flows_audit.csv'):
        exp = artifacts.get(req_name)
        ap = lock_dir / req_name
        if not exp or not ap.is_file() or sha256_file(ap) != exp:
            raise ValueError(f'Locked artifact missing or SHA-256 mismatch: {req_name}')
    tid_sha = artifacts.get('packet_type_ids.u8')
    if tid_sha:
        tp = lock_dir / 'packet_type_ids.u8'
        if not tp.is_file() or sha256_file(tp) != tid_sha:
            raise ValueError('Locked artifact SHA-256 mismatch: packet_type_ids.u8')

    y_bytes = (lock_dir / 'packet_labels.u8').read_bytes()
    y_u8 = np.frombuffer(y_bytes, dtype=np.uint8).copy()
    if int(lock_doc.get('total_packets', len(y_u8))) != int(len(y_u8)):
        raise ValueError(
            f'Locked total_packets mismatch: {lock_doc.get("total_packets")} vs {len(y_u8)}'
        )

    return {
        'name': f'locked_{lock_dir.name}',
        'lock_doc': lock_doc,
        'pcaps': pcaps,
        'expected_sha256s': shas,
        'y_u8': y_u8,
        'packets': int(len(y_u8)),
    }
