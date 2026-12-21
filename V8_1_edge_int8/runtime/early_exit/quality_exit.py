"""Benign-only one-class early decision on the frozen source encoder.

No decoder score, address, filename or true attack label enters this head.
Unsupported groups and uncertain distances fall back to the parent pipeline.
"""
from runtime.paths import RUNTIME_DIR
from pathlib import Path
import numpy as np
from runtime.early_exit.diversity import categories, embeddings
from runtime.io.portable_io import load_portable

COLS = np.asarray([0, 1, 12, 13, 20, 21, 36, 37, 47, 48, 49, 50, 51, 52, 53, 54])


def group_keys(raw, subtypes=None):
    # Service plus exact TCP flags and payload presence; never network identity.
    cat = categories(raw).astype(int)
    flags = (raw[:, 14:20] > 0).astype(int) @ (2 ** np.arange(6))
    return cat * 256 + flags * 2 + (raw[:, 12] > 0).astype(int)


def representation(source, raw):
    _, mu, _, _ = embeddings(source, raw, False)
    return np.c_[mu, np.log1p(raw[:, COLS])].astype(np.float32)


class QualityExit:
    def __init__(self, source):
        self.source = source
        self.artifact = load_portable(RUNTIME_DIR / 'artifacts' / 'quality_exit.pkl')

    def predict(self, raw, allowed):
        accepted = np.zeros(len(raw), bool)
        scores = np.full(len(raw), np.inf)
        keys = group_keys(raw)
        ix = np.flatnonzero(allowed & np.isin(keys, list(self.artifact['groups'])))
        if not len(ix):
            return accepted, scores
        values = representation(self.source, np.asarray(raw)[ix])
        for key, state in self.artifact['groups'].items():
            take = np.flatnonzero(keys[ix] == key)
            if not len(take):
                continue
            rr = raw[ix[take]]
            constant_ok = (np.abs(rr[:, state['constant_cols']] - state['constant_values']) <= 1e-6).all(1)
            scaled = (values[take] - state['center']) / state['scale']
            distance = state['tree'].query(scaled, k=3, workers=1)[0][:, -1]
            normalized = distance / state['cut']
            ok = constant_ok & (normalized <= 1.)
            accepted[ix[take[ok]]] = True
            scores[ix[take[ok]]] = normalized[ok]
        return accepted, scores
