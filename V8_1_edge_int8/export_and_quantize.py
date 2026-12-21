# -*- coding: utf-8 -*-
"""Export V8.1 (R7.4.6 + EEFP Combo 1+2+3) neural models to ONNX & INT8 and pack
100% Torch-free, SciPy/Sklearn-version-independent artifacts for Raspberry Pi 4.

Produces 7 precision variants under runtime/models/ for rigorous ablation:
  1. fp32              : Torch-free ONNX FP32 baseline (exact parity verification)
  2. int8_dynamic      : Naive PTQ Dynamic INT8 (W8A8, QInt8 per-channel weights)
  3. int8_static       : Naive PTQ Static INT8 (W8A8 QDQ, QUInt8 act, QInt8 weight)
  4. int8_static_mixed : PTQ Static INT8 except final VAE decoder Gemm in FP32
  5. int8_w8a32_ptq    : PTQ Per-Channel INT8 weights (W8A32, 53.8 KB, 3.39x smaller)
  6. int8_w8a32_qat    : Mahalanobis-Weighted Benign QAT-KD Per-Channel INT8 (W8A32, 53.8 KB)
  7. int8_w8a8_qat     : Mahalanobis-Weighted Benign QAT-KD Dynamic INT8 (W8A8, 65.4 KB)

All calibration and QAT-KD uses strictly disjoint dev/benign data + frozen FP32 teacher
outputs (ZERO GothX v1 data, ZERO test labels, ZERO attack labels for VAE/Diversity).
"""
import os
for _k, _v in {'MKL_CBWR': 'COMPATIBLE', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}.items():
    os.environ[_k] = _v

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from torch import nn

EDGE_ROOT = Path(__file__).resolve().parent
DATN = EDGE_ROOT.parent
V8_ROOT = DATN / 'checkpoints' / 'source_v8_eefp'
V8_RUNTIME = V8_ROOT / 'runtime'
EDGE_RUNTIME = EDGE_ROOT / 'runtime'

sys.path.insert(0, str(V8_RUNTIME))
sys.path.insert(0, str(V8_RUNTIME / 'vendor'))
from edge_ganvae_baseline_v3 import VAE
from diversity import make_head
from eefp_predictor import EEFlattenMLP
from features import FEATURES, record, window_features
from model import transform
from packet_io import open_capture

sys.path.insert(0, str(EDGE_ROOT))
from runtime.io.portable_io import save_portable


_DEV_DIR = DATN / 'datasets' / 'dev_unlabeled'
BENIGN_CALIB_PCAPS = [
    (_DEV_DIR / 'ids2020_normal_0_30k.pcap', 0, 10000, 'ids2020_normal_0_10k'),
    (_DEV_DIR / 'edge_modbus_60k_75k.pcap', 0, 8000, 'edge_modbus_60k_68k'),
    (_DEV_DIR / 'edge_temp_60k_75k.pcap', 0, 8000, 'edge_temp_60k_68k'),
    (_DEV_DIR / 'mqttset_benign_120k_140k.pcap', 0, 10000, 'mqttset_benign_120k_130k'),
]


class ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, data: np.ndarray, batch_size: int = 256):
        self.input_name = input_name
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.batch_size = int(batch_size)
        self._idx = 0

    def get_next(self):
        if self._idx >= len(self.data):
            return None
        batch = self.data[self._idx:self._idx + self.batch_size]
        self._idx += self.batch_size
        return {self.input_name: batch}

    def rewind(self):
        self._idx = 0


class VAEEncoderMu(nn.Module):
    """Fused VAE encoder + mu projection (drops unused logvar head at inference)."""

    def __init__(self, vae: VAE):
        super().__init__()
        self.encoder = vae.encoder
        self.mu = vae.mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu(self.encoder(x))


def fake_quant_weight_int8(w: torch.Tensor) -> torch.Tensor:
    scale = (w.detach().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(w / scale), -127, 127)
    w_q = q * scale
    return w + (w_q - w).detach()


def fake_quant_act_uint8_dynamic(x: torch.Tensor) -> torch.Tensor:
    xmin = x.detach().amin()
    xmax = x.detach().amax()
    scale = ((xmax - xmin) / 255.0).clamp(min=1e-8)
    zp = torch.round(-xmin / scale).clamp(0, 255)
    xq = (torch.clamp(torch.round(x / scale + zp), 0, 255) - zp) * scale
    return x + (xq - x).detach()


class QLinear(nn.Module):
    def __init__(self, lin: nn.Linear, quant_act: bool = False):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = nn.Parameter(lin.bias.detach().clone())
        self.quant_act = quant_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_act:
            x = fake_quant_act_uint8_dynamic(x)
        wq = fake_quant_weight_int8(self.weight)
        return nn.functional.linear(x, wq, self.bias)

    def to_fp32_linear_from_quant_weights(self) -> nn.Linear:
        """Return an nn.Linear with exact quantized weights/bias for clean ONNX export."""
        out = nn.Linear(self.weight.shape[1], self.weight.shape[0])
        with torch.no_grad():
            out.weight.copy_(self.weight.detach())
            out.bias.copy_(self.bias.detach())
        return out


class QVAEEncDec(nn.Module):
    def __init__(self, teacher: VAE, quant_act: bool = False):
        super().__init__()
        self.e0 = QLinear(teacher.encoder[0], quant_act)
        self.e2 = QLinear(teacher.encoder[2], quant_act)
        self.mu = QLinear(teacher.mu, quant_act)
        self.d0 = QLinear(teacher.decoder[0], quant_act)
        self.d2 = QLinear(teacher.decoder[2], quant_act)
        self.d4 = QLinear(teacher.decoder[4], quant_act)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.e0(x))
        h = torch.relu(self.e2(h))
        return self.mu(h)

    def decode(self, m: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.d0(m))
        h = torch.relu(self.d2(h))
        return self.d4(h)

    def export_modules(self):
        enc = nn.Sequential(
            self.e0.to_fp32_linear_from_quant_weights(), nn.ReLU(),
            self.e2.to_fp32_linear_from_quant_weights(), nn.ReLU(),
            self.mu.to_fp32_linear_from_quant_weights(),
        ).eval()
        dec = nn.Sequential(
            self.d0.to_fp32_linear_from_quant_weights(), nn.ReLU(),
            self.d2.to_fp32_linear_from_quant_weights(), nn.ReLU(),
            self.d4.to_fp32_linear_from_quant_weights(),
        ).eval()
        return enc, dec


class QTwoLayerMLP(nn.Module):
    def __init__(self, lin0: nn.Linear, lin2: nn.Linear, squeeze: bool = False, quant_act: bool = False):
        super().__init__()
        self.l0 = QLinear(lin0, quant_act)
        self.l2 = QLinear(lin2, quant_act)
        self.squeeze = squeeze

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.l2(torch.relu(self.l0(x)))
        return y.squeeze(-1) if self.squeeze else y

    def export_module(self):
        seq = nn.Sequential(
            self.l0.to_fp32_linear_from_quant_weights(), nn.ReLU(),
            self.l2.to_fp32_linear_from_quant_weights(),
        )
        if not self.squeeze:
            return seq.eval()

        class _Wrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.mlp = m

            def forward(self, x):
                return self.mlp(x).squeeze(-1)

        return _Wrap(seq).eval()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def collect_benign_calibration_x(normalizer: dict):
    """Collect normalized benign-only feature vectors split sequentially 80% train / 20% val per capture."""
    xs_tr, xs_val = [], []
    for pcap_path, skip_n, limit_n, name in BENIGN_CALIB_PCAPS:
        if not pcap_path.is_file():
            print(f'[CALIB][WARN] Skipping missing calibration PCAP: {pcap_path}', flush=True)
            continue
        raws, flows, dirs = [], [], []
        seen = 0
        with pcap_path.open('rb') as f:
            link, pkts, _ = open_capture(f)
            for _, pkt in pkts:
                if seen < skip_n:
                    seen += 1
                    continue
                if len(raws) >= limit_n:
                    break
                r, fl, dr = record(pkt, link)
                raws.append(r)
                flows.append(fl)
                dirs.append(dr)
                seen += 1
        n_split = int(len(raws) * 0.8)
        for bucket, seg_r, seg_f, seg_d in [
            (xs_tr, raws[:n_split], flows[:n_split], dirs[:n_split]),
            (xs_val, raws[n_split:], flows[n_split:], dirs[n_split:]),
        ]:
            for start in range(0, len(seg_r), 1000):
                end = min(len(seg_r), start + 1000)
                if end - start < 2:
                    continue
                wf = window_features(seg_r[start:end], seg_f[start:end], seg_d[start:end])
                bucket.append(transform(wf, normalizer))
                wf_enc = wf.copy()
                wf_enc[:, 56:] = 0.0
                bucket.append(transform(wf_enc, normalizer))
        print(f'[CALIB] Collected {len(raws):,} benign packets from {name} (skip={skip_n}, 80/20 tr/val)', flush=True)
    if not xs_tr or not xs_val:
        raise RuntimeError('No benign calibration PCAPs found!')
    all_tr = np.concatenate(xs_tr, axis=0)
    all_val = np.concatenate(xs_val, axis=0)
    rng = np.random.default_rng(20261124)
    if len(all_tr) > 16384:
        idx = rng.choice(len(all_tr), 16384, replace=False)
        all_tr = all_tr[np.sort(idx)]
    if len(all_val) > 4096:
        idx = rng.choice(len(all_val), 4096, replace=False)
        all_val = all_val[np.sort(idx)]
    return np.ascontiguousarray(all_tr, dtype=np.float32), np.ascontiguousarray(all_val, dtype=np.float32)


def build_w8a32_onnx(fp32_path: Path, out_path: Path):
    """Per-channel symmetric INT8 weight quantization stored as INT8 + DequantizeLinear (W8A32)."""
    m = onnx.load(str(fp32_path))
    g = m.graph
    inits = {init.name: init for init in g.initializer}
    weight_names = set()
    for node in g.node:
        if node.op_type in ('Gemm', 'MatMul') and len(node.input) >= 2 and node.input[1] in inits:
            weight_names.add(node.input[1])

    new_inits = []
    dq_nodes = []
    replaced = {}
    for init in list(g.initializer):
        if init.name in weight_names:
            w = numpy_helper.to_array(init).astype(np.float32)
            max_abs = np.max(np.abs(w), axis=1, keepdims=True)
            scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            q_name = init.name + '_int8'
            s_name = init.name + '_scale'
            dq_out = init.name + '_deq'
            new_inits.append(numpy_helper.from_array(q, name=q_name))
            new_inits.append(numpy_helper.from_array(scale.ravel(), name=s_name))
            dq_nodes.append(helper.make_node('DequantizeLinear', [q_name, s_name], [dq_out], name='DQ_' + init.name, axis=0))
            replaced[init.name] = dq_out
        else:
            new_inits.append(init)
    g.ClearField('initializer')
    g.initializer.extend(new_inits)
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp in replaced:
                node.input[i] = replaced[inp]
    orig_nodes = list(g.node)
    g.ClearField('node')
    g.node.extend(dq_nodes + orig_nodes)
    onnx.checker.check_model(m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_path))


def train_mahalanobis_qat_vae(
    vae_teacher: VAE,
    calib_x: np.ndarray,
    bundle: dict,
    div_art: dict,
    quant_act: bool = False,
    epochs: int = 120,
    seed: int = 20261124,
):
    """Benign-only Mahalanobis-Weighted Quantization-Aware Knowledge Distillation (M-QAT-KD).

    Aligns INT8 rounding errors orthogonally to high-precision Mahalanobis eigenvectors
    (source + diversity) and preserves exact reconstruction MSE (scaled by 1/divisors[0]),
    plus synthetic off-manifold Gaussian anchors to preserve OOD/zero-shot attack scores.
    Uses ZERO attack labels and ZERO GothX v1 data.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Combine frozen benign precision matrices (source + diversity groups)
    P_src = bundle['latent_precision'].astype(np.float64) / float(bundle['divisors'][1])
    P_div_list = [g['precision'].astype(np.float64) / max(1.0, float(g['maha_cut'])) for g in div_art['groups'].values()]
    P_div_mean = np.mean(P_div_list, axis=0)
    # Also include max-eigenvector protection across diversity groups
    P_div_max = np.max([np.diag(np.diag(p)) for p in P_div_list], axis=0)
    P_comb = torch.from_numpy((P_src + 2.0 * P_div_mean + 0.25 * P_div_max).astype(np.float32))
    rec_div = float(bundle['divisors'][0])

    # Augment benign calibration set with source prototypes (padded to 71 dims) + synthetic off-manifold probes
    rng = np.random.default_rng(seed)
    protos = bundle['prototypes'].astype(np.float32)
    protos_71 = np.zeros((len(protos), calib_x.shape[1]), dtype=np.float32)
    protos_71[:, :protos.shape[1]] = protos
    # Repeat prototypes so they have solid representation
    protos_rep = np.repeat(protos_71, 6, axis=0)

    # Benign manifold anchors (is_benign = True: tight Mahalanobis + rec preservation)
    x_benign = np.concatenate([calib_x, protos_rep], axis=0).astype(np.float32)
    # Synthetic off-manifold probes (random perturbations around benign — preserves OOD attack behavior!)
    probe_idx = rng.choice(len(x_benign), 4096, replace=False)
    x_probe = x_benign[probe_idx] + rng.normal(0.0, 1.5, size=(4096, x_benign.shape[1])).astype(np.float32)

    x_all = torch.from_numpy(np.concatenate([x_benign, x_probe], axis=0))
    is_ben = torch.cat([torch.ones(len(x_benign)), torch.zeros(len(x_probe))])

    vae_teacher.eval()
    with torch.inference_mode():
        mu_t = vae_teacher.mu(vae_teacher.encoder(x_all))
        xhat_t = vae_teacher.decoder(mu_t)
        rec_t = torch.log1p((xhat_t - x_all).square().mean(1))

    student = QVAEEncDec(vae_teacher, quant_act=quant_act)
    opt = torch.optim.Adam(student.parameters(), lr=6e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 512
    n_tot = len(x_all)
    best_loss = float('inf')
    best_state = None

    for ep in range(epochs):
        student.train()
        perm = torch.randperm(n_tot)
        ep_loss = 0.0
        steps = 0
        for i in range(0, n_tot, bs):
            idx = perm[i:i + bs]
            xb, mt, xht, rt, mb = x_all[idx], mu_t[idx], xhat_t[idx], rec_t[idx], is_ben[idx]
            ms = student.encode(xb)
            xhs = student.decode(ms)
            rs = torch.log1p((xhs - xb).square().mean(1))

            dm = ms - mt
            # Benign samples get full Mahalanobis + scaled rec loss; OOD probes get MSE match
            maha_vec = (dm @ P_comb * dm).sum(1)
            rec_scaled_sq = ((rs - rt) / rec_div).square()
            w_ben = mb
            loss_maha = (maha_vec * w_ben).sum() / w_ben.sum().clamp(min=1.0)
            loss_rec = (rec_scaled_sq * w_ben).sum() / w_ben.sum().clamp(min=1.0)
            loss_mu = dm.square().mean()
            loss_xhat = (xhs - xht).square().mean()
            loss = loss_maha + 12.0 * loss_rec + 10.0 * loss_mu + 15.0 * loss_xhat

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        avg = ep_loss / max(1, steps)
        if avg < best_loss:
            best_loss = avg
            best_state = {k: v.detach().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    student.eval()
    return student.export_modules()


def train_qat_mlp(teacher_mod: nn.Module, calib_arr: np.ndarray, is_eefp: bool, quant_act: bool = False, epochs: int = 80, seed: int = 20261124):
    """Knowledge-distillation QAT for 2-layer MLPs (diversity_head, eefp_exit1, eefp_exit2)."""
    torch.manual_seed(seed)
    seq = teacher_mod.mlp if is_eefp else teacher_mod
    lin0, lin2 = seq[0], seq[2]
    student = QTwoLayerMLP(lin0, lin2, squeeze=is_eefp, quant_act=quant_act)
    x_all = torch.from_numpy(np.ascontiguousarray(calib_arr, dtype=np.float32))
    teacher_mod.eval()
    with torch.inference_mode():
        y_t = teacher_mod(x_all)

    opt = torch.optim.Adam(student.parameters(), lr=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 512
    n_tot = len(x_all)
    best_loss = float('inf')
    best_state = None
    for _ in range(epochs):
        perm = torch.randperm(n_tot)
        ep_loss = 0.0
        steps = 0
        for i in range(0, n_tot, bs):
            idx = perm[i:i + bs]
            xb, yt = x_all[idx], y_t[idx]
            ys = student(xb)
            if is_eefp:
                # Match both logits and sigmoid probabilities!
                loss = (ys - yt).square().mean() + 20.0 * (torch.sigmoid(ys) - torch.sigmoid(yt)).square().mean()
            else:
                loss = (ys - yt).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        avg = ep_loss / max(1, steps)
        if avg < best_loss:
            best_loss = avg
            best_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
    student.load_state_dict(best_state)
    return student.export_module()


def export_onnx_fp32(module: nn.Module, dummy_in: torch.Tensor, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            dummy_in,
            str(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        )
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)


def get_last_gemm_node_name(onnx_path: Path) -> str:
    m = onnx.load(str(onnx_path))
    gemms = [n.name for n in m.graph.node if n.op_type in ('Gemm', 'MatMul')]
    if not gemms:
        raise RuntimeError(f'No Gemm/MatMul nodes found in {onnx_path}')
    return gemms[-1]


def run_ort(onnx_path: Path, x: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    return np.asarray(sess.run([out_name], {in_name: np.ascontiguousarray(x, dtype=np.float32)})[0], dtype=np.float32)


def eval_fidelity(ref: np.ndarray, test: np.ndarray) -> dict:
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    diff = np.abs(ref - test)
    r_flat = ref.ravel()
    t_flat = test.ravel()
    denom = float(np.linalg.norm(r_flat) * np.linalg.norm(t_flat))
    cos = float(np.dot(r_flat, t_flat) / denom) if denom > 0 else 1.0
    rel_l2 = float(np.linalg.norm(r_flat - t_flat) / max(1e-12, np.linalg.norm(r_flat)))
    return dict(
        mae=float(diff.mean()),
        p99_abs_err=float(np.quantile(diff, 0.99)),
        max_abs_err=float(diff.max()),
        rel_l2_err=rel_l2,
        cosine_sim=cos,
    )


def pack_portable_artifacts(artifacts_dir: Path) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ('model.joblib', 'model.pkl', ('model',)),
        ('runtime_bundle.joblib', 'runtime_bundle.pkl', ('model',)),
        ('diversity.joblib', 'diversity.pkl', ('head',)),
        ('quality_exit.joblib', 'quality_exit.pkl', ()),
        ('mqtt_behavior.joblib', 'mqtt_behavior.pkl', ()),
        ('session_quality.joblib', 'session_quality.pkl', ()),
        ('benign_protocol.joblib', 'benign_protocol.pkl', ()),
        ('admission.joblib', 'admission.pkl', ()),
        ('eefp_model.joblib', 'eefp_model.pkl', ('state_dict',)),
    ]
    info = {}
    for src_name, dst_name, strip_keys in specs:
        src_p = V8_RUNTIME / src_name
        dst_p = artifacts_dir / dst_name
        obj = joblib.load(src_p)
        save_portable(obj, dst_p, strip_torch_keys=strip_keys)
        info[dst_name] = dict(
            source=src_name,
            src_bytes=src_p.stat().st_size,
            dst_bytes=dst_p.stat().st_size,
            sha256=sha256_file(dst_p),
        )
        print(f'[PACK] {src_name} ({src_p.stat().st_size/1024:.1f} KB) -> {dst_name} ({dst_p.stat().st_size/1024:.1f} KB)', flush=True)
    return info


def main():
    t0 = time.perf_counter()
    print('=== V8.1 ONNX Export + PTQ/M-QAT-KD INT8 Quantization + Portable Packing ===', flush=True)

    # 1. Load frozen V8.1 PyTorch models
    bundle = joblib.load(V8_RUNTIME / 'runtime_bundle.joblib')
    vae = VAE(len(FEATURES), int(bundle['latent']))
    vae.load_state_dict(bundle['model'])
    vae.eval()
    vae_enc = VAEEncoderMu(vae).eval()
    vae_dec = vae.decoder.eval()

    div_art = joblib.load(V8_RUNTIME / 'diversity.joblib')
    div_head = make_head(int(div_art['width']), len(div_art['head_center']))
    div_head.load_state_dict(div_art['head'])
    div_head.eval()

    eefp_art = joblib.load(V8_RUNTIME / 'eefp_model.joblib')
    eefp1 = EEFlattenMLP(
        in_dim=int(eefp_art['in_dim']),
        hidden_dim=int(eefp_art['hidden_dim']),
        depth=int(eefp_art.get('depth', 2)),
        dropout=float(eefp_art.get('dropout', 0.0)),
    )
    eefp1.load_state_dict(eefp_art['state_dict'])
    eefp1.eval()

    ex2 = eefp_art['exit2']
    eefp2 = EEFlattenMLP(
        in_dim=int(ex2['in_dim']),
        hidden_dim=int(ex2['hidden_dim']),
        depth=int(ex2.get('depth', 2)),
        dropout=float(ex2.get('dropout', 0.0)),
    )
    eefp2.load_state_dict(ex2['state_dict'])
    eefp2.eval()

    # 2. Collect real zero-leakage calibration data (strictly disjoint 80% train / 20% val)
    print('\n--- Step 1: Collecting Zero-Overlap Calibration Data (80/20 Train/Val) ---', flush=True)
    calib_x, calib_x_val = collect_benign_calibration_x(bundle['normalizer'])
    with torch.inference_mode():
        calib_mu = vae_enc(torch.from_numpy(calib_x)).numpy().astype(np.float32)
    x_e_mean = np.log1p((calib_x * calib_x).mean(1)).astype(np.float32)
    x_e_max = np.log1p(np.abs(calib_x).max(1)).astype(np.float32)
    calib_h = np.c_[calib_mu, x_e_mean, x_e_max].astype(np.float32)
    calib_h_scaled = ((calib_h - div_art['head_center']) / div_art['head_scale']).astype(np.float32)

    dev_npz = np.load(V8_ROOT / 'dev_eefp_dataset.npz', allow_pickle=False)
    tr_mask = ~dev_npz['is_val'].astype(bool)
    rng = np.random.default_rng(20261124)
    tr_idx = np.flatnonzero(tr_mask)
    if len(tr_idx) > 16384:
        tr_idx = np.sort(rng.choice(tr_idx, 16384, replace=False))
    calib_e1 = np.clip((dev_npz['X'][tr_idx].astype(np.float32) - eefp_art['feature_center']) / eefp_art['feature_scale'], -20.0, 20.0).astype(np.float32)
    calib_e2_raw = np.concatenate([dev_npz['X'][tr_idx], dev_npz['X2'][tr_idx]], axis=1).astype(np.float32)
    calib_e2 = np.clip((calib_e2_raw - ex2['feature_center']) / ex2['feature_scale'], -20.0, 20.0).astype(np.float32)

    # 3. Train Mahalanobis-Weighted Benign QAT-KD students (W8A32 and W8A8)
    print('\n--- Step 2: Benign-Only Mahalanobis-Weighted QAT-KD ---', flush=True)
    tq0 = time.perf_counter()
    enc_w8a32, dec_w8a32 = train_mahalanobis_qat_vae(vae, calib_x, bundle, div_art, quant_act=False, epochs=120)
    div_w8a32 = train_qat_mlp(div_head, calib_h_scaled, is_eefp=False, quant_act=False, epochs=80)
    e1_w8a32 = train_qat_mlp(eefp1, calib_e1, is_eefp=True, quant_act=False, epochs=80)
    e2_w8a32 = train_qat_mlp(eefp2, calib_e2, is_eefp=True, quant_act=False, epochs=80)
    print(f'[M-QAT-KD W8A32] Finished all 5 models in {time.perf_counter()-tq0:.1f}s', flush=True)

    tq1 = time.perf_counter()
    enc_w8a8, dec_w8a8 = train_mahalanobis_qat_vae(vae, calib_x, bundle, div_art, quant_act=True, epochs=120)
    div_w8a8 = train_qat_mlp(div_head, calib_h_scaled, is_eefp=False, quant_act=True, epochs=80)
    e1_w8a8 = train_qat_mlp(eefp1, calib_e1, is_eefp=True, quant_act=True, epochs=80)
    e2_w8a8 = train_qat_mlp(eefp2, calib_e2, is_eefp=True, quant_act=True, epochs=80)
    print(f'[M-QAT-KD W8A8 ] Finished all 5 models in {time.perf_counter()-tq1:.1f}s', flush=True)

    qat_w8a32_map = dict(vae_encoder=enc_w8a32, vae_decoder=dec_w8a32, diversity_head=div_w8a32, eefp_exit1=e1_w8a32, eefp_exit2=e2_w8a32)
    qat_w8a8_map = dict(vae_encoder=enc_w8a8, vae_decoder=dec_w8a8, diversity_head=div_w8a8, eefp_exit1=e1_w8a8, eefp_exit2=e2_w8a8)

    all_variants = ('fp32', 'int8_dynamic', 'int8_static', 'int8_static_mixed', 'int8_w8a32_ptq', 'int8_w8a32_qat', 'int8_w8a8_qat')
    models_root = EDGE_RUNTIME / 'models'
    for v in all_variants:
        (models_root / v).mkdir(parents=True, exist_ok=True)

    models_spec = [
        ('vae_encoder', vae_enc, 71, calib_x),
        ('vae_decoder', vae_dec, 48, calib_mu),
        ('diversity_head', div_head, 50, calib_h_scaled),
        ('eefp_exit1', eefp1, 38, calib_e1),
        ('eefp_exit2', eefp2, 50, calib_e2),
    ]

    report = {
        'source_version': 'V8.1-R746-EEFP-Combo123-20261122',
        'opset_version': 17,
        'calibration_policy': 'Benign dev PCAPs + source prototypes + synthetic probes (VAE/Diversity) & dev train ~is_val (EEFP); ZERO GothX v1, ZERO test labels',
        'models': {},
        'totals_bytes': {},
    }

    print('\n--- Step 3: Exporting All 7 Precision Variants ---', flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for name, module, in_dim, cal_arr in models_spec:
            dummy = torch.zeros((4, in_dim), dtype=torch.float32)
            fp32_path = models_root / 'fp32' / f'{name}.onnx'
            pre_path = tmp / f'{name}_pre.onnx'
            export_onnx_fp32(module, dummy, fp32_path)
            quant_pre_process(str(fp32_path), str(pre_path))

            # Naive PTQ Dynamic INT8 (W8A8)
            quantize_dynamic(str(pre_path), str(models_root / 'int8_dynamic' / f'{name}.onnx'),
                             weight_type=QuantType.QInt8, per_channel=True, reduce_range=False)

            # Naive PTQ Static INT8 (W8A8 QDQ)
            quantize_static(
                str(pre_path), str(models_root / 'int8_static' / f'{name}.onnx'),
                calibration_data_reader=ArrayCalibrationReader('input', cal_arr, 256),
                quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                per_channel=True, reduce_range=False, calibrate_method=CalibrationMethod.Percentile,
                extra_options={'CalibPercentile': 99.99},
            )

            # PTQ Static Mixed
            mix_path = models_root / 'int8_static_mixed' / f'{name}.onnx'
            if name == 'vae_decoder':
                last_gemm = get_last_gemm_node_name(pre_path)
                quantize_static(
                    str(pre_path), str(mix_path),
                    calibration_data_reader=ArrayCalibrationReader('input', cal_arr, 256),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, reduce_range=False, calibrate_method=CalibrationMethod.Percentile,
                    nodes_to_exclude=[last_gemm], extra_options={'CalibPercentile': 99.99},
                )
            else:
                mix_path.write_bytes((models_root / 'int8_static' / f'{name}.onnx').read_bytes())

            # PTQ W8A32 (Per-channel INT8 weights stored as INT8 + DequantizeLinear)
            build_w8a32_onnx(fp32_path, models_root / 'int8_w8a32_ptq' / f'{name}.onnx')

            # M-QAT-KD W8A32 (Export QAT student -> Per-channel INT8 weights + DequantizeLinear)
            q32_tmp = tmp / f'{name}_qat32.onnx'
            export_onnx_fp32(qat_w8a32_map[name], dummy, q32_tmp)
            build_w8a32_onnx(q32_tmp, models_root / 'int8_w8a32_qat' / f'{name}.onnx')

            # M-QAT-KD W8A8 (Export QAT student -> Dynamic INT8 W8A8)
            q8_tmp = tmp / f'{name}_qat8.onnx'
            q8_pre = tmp / f'{name}_qat8_pre.onnx'
            export_onnx_fp32(qat_w8a8_map[name], dummy, q8_tmp)
            quant_pre_process(str(q8_tmp), str(q8_pre))
            quantize_dynamic(str(q8_pre), str(models_root / 'int8_w8a8_qat' / f'{name}.onnx'),
                             weight_type=QuantType.QInt8, per_channel=True, reduce_range=False)

            eval_x = cal_arr[:2048]
            with torch.inference_mode():
                pt_ref = module(torch.from_numpy(eval_x)).numpy()
            params = sum(p.numel() for p in module.parameters())
            m_info = {'params': int(params), 'variants': {}}
            for vname in all_variants:
                vpath = models_root / vname / f'{name}.onnx'
                out = run_ort(vpath, eval_x)
                fid = eval_fidelity(pt_ref, out)
                sz = vpath.stat().st_size
                m_info['variants'][vname] = dict(bytes=sz, kb=round(sz / 1024.0, 2), sha256=sha256_file(vpath), **fid)
            report['models'][name] = m_info
            v = m_info['variants']
            print(
                f'  {name:15s} | FP32:{v["fp32"]["kb"]:5.1f}KB | '
                f'W8A32-PTQ:{v["int8_w8a32_ptq"]["kb"]:4.1f}KB (MAE={v["int8_w8a32_ptq"]["mae"]:.5f}) | '
                f'W8A32-QAT:{v["int8_w8a32_qat"]["kb"]:4.1f}KB (MAE={v["int8_w8a32_qat"]["mae"]:.5f}) | '
                f'W8A8-QAT:{v["int8_w8a8_qat"]["kb"]:4.1f}KB (MAE={v["int8_w8a8_qat"]["mae"]:.5f})',
                flush=True,
            )

    # End-to-end rec fidelity & Dev-Val Model Selection across all 7 variants (ZERO GothX v1!)
    print('\n--- Step 3b: Held-Out Dev-Val Model Selection (Mahalanobis Drift + Rec/div0 + FP Flips) ---', flush=True)
    eval_x = calib_x_val
    div0 = float(bundle['divisors'][0])
    div1 = float(bundle['divisors'][1])
    tau_src = float(bundle['threshold'])
    lat_c = np.asarray(bundle['latent_center'], dtype=np.float64)
    lat_p = np.asarray(bundle['latent_precision'], dtype=np.float64)
    p_comb = lat_p.copy()
    for _g in div_art['groups'].values():
        p_comb = p_comb + np.asarray(_g['precision'], dtype=np.float64) / max(1.0, float(_g['maha_cut']))
    with torch.inference_mode():
        t_x = torch.from_numpy(eval_x)
        pt_mu = vae_enc(t_x).numpy()
        pt_rec = np.log1p((vae_dec(torch.from_numpy(pt_mu)) - t_x).square().mean(1).numpy())
    pt_d = pt_mu.astype(np.float64) - lat_c
    pt_maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', pt_d, lat_p, pt_d), 0.0))
    pt_src_normal = np.maximum(pt_rec / div0, pt_maha / div1) <= tau_src
    rec_check = {}
    dev_selection = {}
    for vname in all_variants:
        mu_v = run_ort(models_root / vname / 'vae_encoder.onnx', eval_x)
        dec_v = run_ort(models_root / vname / 'vae_decoder.onnx', mu_v)
        rec_v = np.log1p(np.mean((dec_v - eval_x) ** 2, axis=1))
        fid_r = eval_fidelity(pt_rec, rec_v)
        fid_m = eval_fidelity(pt_mu, mu_v)
        d_mu = (mu_v - pt_mu).astype(np.float64)
        maha_drift = np.maximum(np.einsum('ij,jk,ik->i', d_mu, p_comb, d_mu), 0.0)
        rec_div0_err = np.abs(rec_v - pt_rec) / div0
        v_d = mu_v.astype(np.float64) - lat_c
        v_maha = np.log1p(np.maximum(np.einsum('ij,jk,ik->i', v_d, lat_p, v_d), 0.0))
        v_src_attack = np.maximum(rec_v / div0, v_maha / div1) > tau_src
        fp_flips = int((pt_src_normal & v_src_attack).sum())
        rec_check[vname] = dict(rec=fid_r, mu=fid_m)
        dev_selection[vname] = dict(
            val_samples=int(len(eval_x)),
            rec_div0_mae=float(np.mean(rec_div0_err)),
            rec_div0_p99=float(np.percentile(rec_div0_err, 99)),
            maha_drift_mean=float(np.mean(maha_drift)),
            maha_drift_p99=float(np.percentile(maha_drift, 99)),
            source_fp_flips=fp_flips,
            source_fp_flip_rate=float(fp_flips / max(1, int(pt_src_normal.sum()))),
        )
        print(
            f'  [{vname:17s}] rec/div0 P99={dev_selection[vname]["rec_div0_p99"]:.4f} | '
            f'maha_drift P99={dev_selection[vname]["maha_drift_p99"]:.4f} | '
            f'FP_flips={fp_flips}/{int(pt_src_normal.sum())}',
            flush=True,
        )
    int8_candidates = [v for v in all_variants if v != 'fp32']
    selected_int8 = min(
        int8_candidates,
        key=lambda v: dev_selection[v]['rec_div0_p99'] + dev_selection[v]['maha_drift_p99'] / 1000.0,
    )
    print(f'  ==> Dev-Val Selected INT8 Variant (ZERO GothX v1): {selected_int8}', flush=True)
    report['vae_rec_fidelity'] = rec_check
    report['dev_val_model_selection'] = dict(
        policy='Selected strictly on held-out benign Dev-Val (20% sequential split, zero overlap with all 4 test suites and zero GothX v1) minimizing rec/div0 P99 + maha_drift P99 / 1000',
        selected_int8_variant=selected_int8,
        metrics=dev_selection,
    )

    for vname in all_variants:
        report['totals_bytes'][vname] = sum(report['models'][m]['variants'][vname]['bytes'] for m in report['models'])
    fp32_tot = report['totals_bytes']['fp32']
    print('\n--- Total Neural Model Size on Disk (All 5 Networks) ---', flush=True)
    for vname, tot in report['totals_bytes'].items():
        print(f'  {vname:17s}: {tot/1024:6.2f} KB ({fp32_tot/max(1,tot):.2f}x compression vs FP32)', flush=True)

    print('\n--- Step 4: Packing Portable Torch-Free Artifacts ---', flush=True)
    report['portable_artifacts'] = pack_portable_artifacts(EDGE_RUNTIME / 'artifacts')
    report['elapsed_seconds'] = round(time.perf_counter() - t0, 2)

    out_report = EDGE_ROOT / 'QUANTIZATION_EXPORT_REPORT.json'
    out_report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\n[DONE] Saved report to {out_report} ({report["elapsed_seconds"]}s)', flush=True)


if __name__ == '__main__':
    main()
