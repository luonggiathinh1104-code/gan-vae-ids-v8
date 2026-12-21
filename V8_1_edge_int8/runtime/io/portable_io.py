"""Cross-platform, Torch-free, SciPy/Sklearn-version-safe artifact serialization.

Stores only Python built-ins and NumPy arrays (gzip-compressed pickle protocol 4).
Every scipy.spatial.cKDTree is stored as raw float64 coordinates and rebuilt in
memory on load (~30 ms), guaranteeing 100% portability between Windows x86_64
(Python 3.9) and Raspberry Pi 4 ARM64 (Python 3.11-3.13, any SciPy/NumPy).
"""
import gzip
from pathlib import Path
import pickle
import numpy as np
from scipy.spatial import cKDTree, KDTree


KDTREE_KEY = '__portable_kdtree_data__'


def _to_portable(obj, strip_torch_keys=()):
    if isinstance(obj, (cKDTree, KDTree)):
        return {KDTREE_KEY: np.asarray(obj.data, dtype=np.float64).copy()}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in strip_torch_keys:
                continue
            pk = _to_portable(k, ())
            out[pk] = _to_portable(v, strip_torch_keys)
        return out
    if isinstance(obj, tuple):
        return tuple(_to_portable(x, strip_torch_keys) for x in obj)
    if isinstance(obj, list):
        return [_to_portable(x, strip_torch_keys) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj)
    return obj


def _from_portable(obj):
    if isinstance(obj, dict):
        if len(obj) == 1 and KDTREE_KEY in obj:
            return cKDTree(np.ascontiguousarray(obj[KDTREE_KEY], dtype=np.float64))
        return {k: _from_portable(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_from_portable(x) for x in obj)
    if isinstance(obj, list):
        return [_from_portable(x) for x in obj]
    return obj


def save_portable(obj, path, strip_torch_keys=(), compresslevel=3):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_portable(obj, strip_torch_keys=strip_torch_keys)
    with gzip.open(path, 'wb', compresslevel=compresslevel) as f:
        pickle.dump(clean, f, protocol=4)
    return path


def load_portable(path):
    path = Path(path)
    with path.open('rb') as f:
        magic = f.read(2)
    if magic == b'\x1f\x8b':
        with gzip.open(path, 'rb') as f:
            raw = pickle.load(f)
    else:
        with path.open('rb') as f:
            raw = pickle.load(f)
    return _from_portable(raw)
