"""Benign-diversity teacher and calibrated decoder-free normal exit (Torch-free ONNX).

Frozen source GAN-VAE; additional head learns reconstruction score, not attack
labels. A rejection falls back to R743. Calibration bounds are empirical only.
"""
from collections import OrderedDict
import numpy as np
from runtime.core.features import HERE
from runtime.core.onnx_backend import OnnxRunner
from runtime.io.portable_io import load_portable


def categories(raw):
    service = np.where(raw[:, 24:34].any(1), raw[:, 24:34].argmax(1) + 1, 0)
    return np.where(raw[:, 6] > 0, 1, np.where(raw[:, 7] > 0, 2, 3)) + 4 * service


def embeddings(source, raw, reconstruct=False):
    view = np.asarray(raw, np.float32).copy()
    view[:, 56:] = 0
    x, m, rec = source.embedding(view, reconstruct)
    h = np.c_[m, np.log1p((x * x).mean(1)), np.log1p(np.abs(x).max(1))].astype(np.float32)
    return x, m, h, rec


class DiversityExit:
    def __init__(self, source, artifact=None):
        self.source = source
        self.a = load_portable(artifact or HERE / 'artifacts' / 'diversity.pkl')
        self.head = OnnxRunner('diversity_head')
        self.fast_templates = OrderedDict()
        self.template_limit = 4096

    def _predict_groupwise(self, raw, allowed, early=True, subtypes=None):
        n = len(raw)
        accepted = np.zeros(n, bool)
        isearly = np.zeros(n, bool)
        scores = np.full(n, np.inf)
        rec_rows = 0
        attempted = 0
        cat = categories(raw)
        if subtypes is not None:
            typed = np.asarray(subtypes)
            cat = np.where((typed > 0) & np.isin(typed, list(self.a['groups'])), typed, cat)
        for k, state in self.a['groups'].items():
            ix = np.flatnonzero(allowed & (cat == k))
            if not len(ix):
                continue
            attempted += len(ix)
            r = raw[ix]
            x, mu, h, _ = embeddings(self.source, r)
            q = (np.log1p(r[:, state['cols']]) - state['center']) / state['scale']
            near = state['knn'].query(q, k=1, workers=1)[0] / state['near_cut']
            d = mu - state['mu_center']
            maha = np.maximum(np.einsum('ij,jk,ik->i', d, state['precision'], d), 0) / state['maha_cut']
            support = np.maximum(near, maha)
            possible = support <= 1.0
            bad = (np.abs(r[:, state['constant_cols']] - state['constant_values']) > 1e-6).any(1)
            possible &= ~bad
            est = np.zeros(len(ix))
            fast = np.zeros(len(ix), bool)
            if early:
                h_in = ((h - self.a['head_center']) / self.a['head_scale']).astype(np.float32)
                est = self.head(h_in).ravel()
                upper = np.exp(np.clip(est + state.get('error_bound', self.a['error_bound']), -30, 30)) if self.a.get('log_reconstruction_target') else np.maximum(est + self.a['error_bound'], 0)
                fast = possible & (upper < state['rec_cut'])
                scores[ix[fast]] = np.maximum(support[fast], upper[fast] / state['rec_cut'])
                accepted[ix[fast]] = True
                isearly[ix[fast]] = True
            todo = np.flatnonzero(possible & ~fast)
            if len(todo):
                x_hat = self.source.vae.decode(mu[todo])
                rec = np.log1p(np.mean((x_hat - x[todo]) ** 2, axis=1))
                rec_rows += len(todo)
                score = np.maximum(support[todo], rec / state['rec_cut'])
                ok = score <= 1.0
                accepted[ix[todo[ok]]] = True
                scores[ix[todo[ok]]] = score[ok]
        return dict(accepted=accepted, early=isearly, score=scores, decoder_rows=rec_rows, attempted=attempted)

    def _predict_teacher(self, raw, allowed, early=True, subtypes=None):
        n = len(raw)
        accepted = np.zeros(n, bool)
        fast = np.zeros(n, bool)
        scores = np.full(n, np.inf)
        cat = categories(raw)
        if subtypes is not None:
            typed = np.asarray(subtypes)
            cat = np.where((typed > 0) & np.isin(typed, list(self.a['groups'])), typed, cat)
        ix = np.flatnonzero(np.asarray(allowed, bool) & np.isin(cat, list(self.a['groups'])))
        attempted = len(ix)
        cache_hits = 0
        if early and len(ix):
            missing = []
            for j in ix:
                key = (int(cat[j]), np.asarray(raw[j, :56], np.float32).tobytes())
                cached = self.fast_templates.get(key)
                if cached is None:
                    missing.append(j)
                else:
                    self.fast_templates.move_to_end(key)
                    accepted[j] = True
                    fast[j] = True
                    scores[j] = cached
                    cache_hits += 1
            ix = np.asarray(missing, dtype=int)
        if not len(ix):
            return dict(accepted=accepted, early=fast, score=scores, decoder_rows=0, attempted=attempted, template_hits=cache_hits)
        r = np.asarray(raw)[ix]
        x, mu, h, _ = embeddings(self.source, r)
        support = np.full(len(ix), np.inf)
        cut = np.ones(len(ix))
        possible = np.zeros(len(ix), bool)
        error = np.zeros(len(ix))
        for k, state in self.a['groups'].items():
            take = np.flatnonzero(cat[ix] == k)
            if not len(take):
                continue
            q = (np.log1p(r[take][:, state['cols']]) - state['center']) / state['scale']
            near = state['knn'].query(q, k=1, workers=1)[0] / state['near_cut']
            d = mu[take] - state['mu_center']
            maha = np.maximum(np.einsum('ij,jk,ik->i', d, state['precision'], d), 0) / state['maha_cut']
            support[take] = np.maximum(near, maha)
            bad = (np.abs(r[take][:, state['constant_cols']] - state['constant_values']) > 1e-6).any(1)
            possible[take] = (support[take] <= 1) & ~bad
            cut[take] = state['rec_cut']
            error[take] = state.get('error_bound', self.a['error_bound'])
        local_fast = np.zeros(len(ix), bool)
        if early and possible.any():
            todo = np.flatnonzero(possible)
            h_in = ((h[todo] - self.a['head_center']) / self.a['head_scale']).astype(np.float32)
            est = self.head(h_in).ravel()
            upper = np.exp(np.clip(est + error[todo], -30, 30)) if self.a.get('log_reconstruction_target') else np.maximum(est + error[todo], 0)
            selected = upper < cut[todo]
            ff = todo[selected]
            local_fast[ff] = True
            accepted[ix[ff]] = True
            fast[ix[ff]] = True
            scores[ix[ff]] = np.maximum(support[ff], upper[selected] / cut[ff])
            for j in ix[ff]:
                key = (int(cat[j]), np.asarray(raw[j, :56], np.float32).tobytes())
                self.fast_templates[key] = float(scores[j])
                self.fast_templates.move_to_end(key)
                while len(self.fast_templates) > self.template_limit:
                    self.fast_templates.popitem(last=False)
        todo = np.flatnonzero(possible & ~local_fast)
        if len(todo):
            x_hat = self.source.vae.decode(mu[todo])
            rec = np.log1p(np.mean((x_hat - x[todo]) ** 2, axis=1))
            score = np.maximum(support[todo], rec / cut[todo])
            ok = score <= 1
            accepted[ix[todo[ok]]] = True
            scores[ix[todo[ok]]] = score[ok]
        return dict(accepted=accepted, early=fast, score=scores, decoder_rows=len(todo), attempted=attempted, template_hits=cache_hits)

    def predict(self, raw, allowed, early=True, subtypes=None):
        quality = np.zeros(len(raw), bool)
        qs = np.full(len(raw), np.inf)
        if early:
            if not hasattr(self, 'quality_head'):
                from runtime.early_exit.quality_exit import QualityExit
                self.quality_head = QualityExit(self.source)
            quality, qs = self.quality_head.predict(np.asarray(raw), np.asarray(allowed, bool))
        result = self._predict_teacher(raw, np.asarray(allowed, bool) & ~quality, early=early, subtypes=subtypes)
        result['accepted'][quality] = True
        result['early'][quality] = True
        result['score'][quality] = qs[quality]
        result['quality_early_mask'] = quality
        result['quality_early_candidates'] = int(quality.sum())
        return result
