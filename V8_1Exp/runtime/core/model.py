"""One benign-trained GAN-VAE (ONNX FP32/INT8, Torch-free), learned constant support and canonical prototypes."""
from pathlib import Path
from collections import OrderedDict
import numpy as np
from sklearn.neighbors import NearestNeighbors
from runtime.core.features import HERE, PROJECT, FEATURES
from runtime.core.onnx_backend import OnnxVAE
from runtime.io.portable_io import load_portable


def transform(raw, norm):
    return ((np.log1p(raw) - norm['center']) / norm['scale']).astype(np.float32)


def _resolve_bundle(bundle):
    if bundle is None:
        return load_portable(HERE / 'artifacts' / 'model.pkl')
    if isinstance(bundle, (str, Path)):
        p = Path(bundle)
        if not p.is_file() or p.suffix == '.joblib':
            alt = HERE / 'artifacts' / f'{p.stem}.pkl'
            if alt.is_file():
                p = alt
        return load_portable(p)
    return bundle


class BenignIDS:
    def __init__(self, bundle=None):
        bundle = _resolve_bundle(bundle)
        self.bundle = bundle
        self.vae = OnnxVAE()
        self.knn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree', n_jobs=1).fit(bundle['prototypes'])
        self._embedding_cache = OrderedDict()
        self._channel_cache = OrderedDict()
        self._row_cache = {}
        self.embedding_hits = 0
        self.embedding_misses = 0
        self.pure_ai = True

    def begin_window(self):
        self._embedding_cache.clear()
        self._channel_cache.clear()
        self._row_cache.clear()
        self.embedding_hits = 0
        self.embedding_misses = 0
        self.pure_ai = True

    def _populate_rows(self, raw, reconstruct=True, track_hit=True):
        row_keys = [r.tobytes() for r in raw]
        miss_idx = []
        miss_seen = set()
        for i, rk in enumerate(row_keys):
            if rk not in self._row_cache and rk not in miss_seen:
                miss_seen.add(rk)
                miss_idx.append(i)
        if miss_idx:
            sub = raw[miss_idx]
            x_sub = transform(sub, self.bundle['normalizer'])
            mu_sub = self.vae.encode(x_sub)
            for j, i in enumerate(miss_idx):
                self._row_cache[row_keys[i]] = [x_sub[j], mu_sub[j], None, None, None, None]
            self.embedding_misses += 1
        elif track_hit:
            self.embedding_hits += 1
        if reconstruct:
            dec_keys = []
            dec_seen = set()
            for rk in row_keys:
                if self._row_cache[rk][2] is None and rk not in dec_seen:
                    dec_seen.add(rk)
                    dec_keys.append(rk)
            if dec_keys:
                x_dec = np.stack([self._row_cache[rk][0] for rk in dec_keys], axis=0)
                mu_dec = np.stack([self._row_cache[rk][1] for rk in dec_keys], axis=0)
                x_hat = self.vae.decode(mu_dec)
                diff_sq = (x_hat - x_dec) ** 2
                rec_sub = np.log1p(np.mean(diff_sq, axis=1))
                for j, rk in enumerate(dec_keys):
                    self._row_cache[rk][2] = np.float32(rec_sub[j])
                    self._row_cache[rk][5] = diff_sq[j].astype(np.float32, copy=False)
        return row_keys

    def embedding(self, raw, reconstruct=True):
        raw = np.ascontiguousarray(raw, dtype=np.float32)
        if len(raw) == 0:
            return (
                np.empty((0, raw.shape[1]), np.float32),
                np.empty((0, self.bundle['latent']), np.float32),
                (np.empty(0, np.float32) if reconstruct else None),
            )
        key = (raw.shape, raw.tobytes())
        state = self._embedding_cache.get(key)
        if state is not None and (not reconstruct or state[2] is not None):
            self.embedding_hits += 1
            self._embedding_cache.move_to_end(key)
            return state[0], state[1], state[2]
        row_keys = self._populate_rows(raw, reconstruct=reconstruct, track_hit=(state is None))
        x = np.stack([self._row_cache[rk][0] for rk in row_keys], axis=0)
        mu = np.stack([self._row_cache[rk][1] for rk in row_keys], axis=0)
        rec = np.asarray([self._row_cache[rk][2] for rk in row_keys], dtype=np.float32) if reconstruct else None
        self._embedding_cache[key] = [x, mu, rec]
        self._embedding_cache.move_to_end(key)
        while len(self._embedding_cache) > 32:
            self._embedding_cache.popitem(last=False)
        return x, mu, rec

    def channels(self, raw):
        raw = np.ascontiguousarray(raw, dtype=np.float32)
        if len(raw) == 0:
            return np.empty((0, 3), np.float64)
        key = (raw.shape, raw.tobytes())
        cached = self._channel_cache.get(key)
        if cached is not None:
            self._channel_cache.move_to_end(key)
            return cached.copy()
        b = self.bundle
        row_keys = self._populate_rows(raw, reconstruct=True, track_hit=True)
        ch_keys = []
        seen = set()
        for rk in row_keys:
            if self._row_cache[rk][3] is None and rk not in seen:
                seen.add(rk)
                ch_keys.append(rk)
        if ch_keys:
            xx_sub = np.stack([self._row_cache[rk][0] for rk in ch_keys], axis=0)
            mu_sub = np.stack([self._row_cache[rk][1] for rk in ch_keys], axis=0)
            d = mu_sub - b['latent_center']
            maha_sub = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', d, b['latent_precision'], d), 0))
            nearest_sub = np.log1p(self.knn.kneighbors(xx_sub[:, :56], return_distance=True)[0][:, 0])
            for j, rk in enumerate(ch_keys):
                self._row_cache[rk][3] = maha_sub[j]
                self._row_cache[rk][4] = nearest_sub[j]
        rec = np.asarray([self._row_cache[rk][2] for rk in row_keys], dtype=np.float32)
        maha = np.asarray([self._row_cache[rk][3] for rk in row_keys])
        nearest = np.asarray([self._row_cache[rk][4] for rk in row_keys])
        result = np.column_stack([rec, maha, nearest])
        self._channel_cache[key] = result.copy()
        while len(self._channel_cache) > 32:
            self._channel_cache.popitem(last=False)
        return result

    def predict(self, raw):
        raw = np.asarray(raw, np.float32)
        if raw.ndim != 2 or raw.shape[1] != len(FEATURES) or (raw < 0).any() or not np.isfinite(raw).all():
            raise ValueError('Invalid canonical feature contract')
        b = self.bundle
        score = (self.channels(raw) / b['divisors']).max(1)
        unsupported = (np.abs(raw[:, b['constant_indices']] - b['constant_values']) > 1e-6).any(1)
        if not getattr(self, 'pure_ai', True):
            score[unsupported] = np.maximum(score[unsupported], b['threshold'] + 1.0)
        return dict(attack=score > b['threshold'], score=score, unsupported=unsupported)

    def cached_xai_vectors(self, raw_rows):
        """Return (x_norm, mu, sq_err_list) for attack rows with zero extra Decoder calls."""
        raw_rows = np.ascontiguousarray(raw_rows, dtype=np.float32)
        n = len(raw_rows)
        if n == 0:
            return (
                np.empty((0, len(FEATURES)), np.float32),
                np.empty((0, self.bundle['latent']), np.float32),
                [],
            )
        row_keys = [r.tobytes() for r in raw_rows]
        miss_idx = []
        miss_seen = set()
        for i, rk in enumerate(row_keys):
            if rk not in self._row_cache and rk not in miss_seen:
                miss_seen.add(rk)
                miss_idx.append(i)
        if miss_idx:
            self._populate_rows(raw_rows[miss_idx], reconstruct=False, track_hit=False)
        x_norm = np.stack([self._row_cache[rk][0] for rk in row_keys], axis=0)
        mu = np.stack([self._row_cache[rk][1] for rk in row_keys], axis=0)
        sq_err_list = [self._row_cache[rk][5] for rk in row_keys]
        return x_norm, mu, sq_err_list


def metrics(y, p):
    y = np.asarray(y, bool)
    p = np.asarray(p, bool)
    tp = int((y & p).sum())
    fn = int((y & ~p).sum())
    fp = int((~y & p).sum())
    tn = int((~y & ~p).sum())
    return dict(
        tp=tp, fn=fn, fp=fp, tn=tn,
        recall=tp / (tp + fn) if tp + fn else None,
        fpr=fp / (fp + tn) if fp + tn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )


def count_decoder_rows(module, inputs):
    module.measured_forward_rows += int(inputs[0].shape[0])
