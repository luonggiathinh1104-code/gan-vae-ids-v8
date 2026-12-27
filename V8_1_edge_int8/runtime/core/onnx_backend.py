"""Torch-free ONNX Runtime inference backend for V8.1 GAN-VAE + EEFP (FP32 / INT8).

Designed for low-RAM deployment on Raspberry Pi 4 (4GB, ARM64 Cortex-A72) and
reproducible benchmarking on x86_64. Preserves the exact decoder telemetry
contract (`measured_forward_rows` & `register_forward_pre_hook`) and supports
joblib checkpoint/resume via picklable session metadata.
"""
from runtime.config_loader import get_config
from runtime.paths import RUNTIME_DIR
import os
from pathlib import Path
import numpy as np
import onnxruntime as ort


RUNTIME_DIR = RUNTIME_DIR
DEFAULT_PRECISION = str(get_config()['runtime'].get('precision', 'int8_ptq_mixed'))
VALID_PRECISIONS = (
    'fp32',
    'int8_dynamic',
    'int8_static',
    'int8_static_mixed',
    'int8_w8a32_ptq',
    'int8_ptq_mixed',
    'int8_w8a32_qat',
    'int8_w8a8_qat',
)


def get_precision() -> str:
    default_prec = str(get_config()['runtime'].get('precision', DEFAULT_PRECISION))
    prec = os.environ.get('V8_PRECISION', default_prec).strip().lower()
    if prec not in VALID_PRECISIONS:
        raise ValueError(f'Unknown V8_PRECISION={prec!r}; expected one of {VALID_PRECISIONS}')
    return prec


def get_ort_threads() -> int:
    default_threads = str(get_config()['runtime'].get('ort_threads', 1))
    try:
        return max(1, int(os.environ.get('V8_ORT_THREADS', default_threads)))
    except ValueError:
        return 1


def model_path_for(name: str, precision: str = None, base_dir: Path = None) -> Path:
    prec = get_precision() if precision is None else precision
    root = (RUNTIME_DIR if base_dir is None else Path(base_dir)) / 'models' / prec
    path = root / f'{name}.onnx'
    if not path.is_file():
        raise FileNotFoundError(f'Missing ONNX model: {path}')
    return path


def _create_session(onnx_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )


class OnnxRunner:
    """Picklable ONNX Runtime callable supporting forward pre-hooks & row telemetry."""

    def __init__(self, model_name: str, precision: str = None, threads: int = None, base_dir: Path = None):
        self.model_name = str(model_name)
        self.precision = get_precision() if precision is None else str(precision)
        self.threads = get_ort_threads() if threads is None else int(threads)
        self._base_dir = RUNTIME_DIR if base_dir is None else Path(base_dir)
        self.measured_forward_rows = 0
        self._pre_hooks = []
        self._init_session()

    def _init_session(self):
        self.onnx_path = model_path_for(self.model_name, self.precision, self._base_dir)
        self._sess = _create_session(self.onnx_path, self.threads)
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name
        out_shape = self._sess.get_outputs()[0].shape
        self._out_dim = int(out_shape[-1]) if len(out_shape) > 1 and isinstance(out_shape[-1], int) else None

    def register_forward_pre_hook(self, fn):
        self._pre_hooks.append(fn)
        return fn

    def __call__(self, x: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        for hook in self._pre_hooks:
            hook(self, (arr,))
        if arr.shape[0] == 0:
            if self._out_dim is not None:
                return np.empty((0, self._out_dim), dtype=np.float32)
            return np.empty((0,), dtype=np.float32)
        out = self._sess.run([self._out_name], {self._in_name: arr})[0]
        return np.asarray(out, dtype=np.float32)

    def __getstate__(self):
        base_rel = None
        try:
            if self._base_dir.resolve() != RUNTIME_DIR.resolve():
                try:
                    base_rel = self._base_dir.resolve().relative_to(RUNTIME_DIR.resolve()).as_posix()
                except ValueError:
                    base_rel = str(self._base_dir.resolve())
        except Exception:
            base_rel = None
        return {
            'model_name': self.model_name,
            'precision': self.precision,
            'threads': self.threads,
            'base_dir_rel': base_rel,
            'measured_forward_rows': self.measured_forward_rows,
            '_pre_hooks': self._pre_hooks,
        }

    def __setstate__(self, state):
        self.model_name = state['model_name']
        self.precision = state['precision']
        self.threads = state['threads']
        base_rel = state.get('base_dir_rel')
        if not base_rel:
            self._base_dir = RUNTIME_DIR
        else:
            p = Path(base_rel)
            self._base_dir = p if p.is_absolute() else (RUNTIME_DIR / p)
        self.measured_forward_rows = state.get('measured_forward_rows', 0)
        self._pre_hooks = state.get('_pre_hooks', [])
        self._init_session()


class OnnxVAE:
    """Drop-in Torch-free replacement for V8.1 VAE (encoder+mu fused, decoder separate)."""

    def __init__(self, precision: str = None, threads: int = None, base_dir: Path = None):
        self.precision = get_precision() if precision is None else str(precision)
        self.threads = get_ort_threads() if threads is None else int(threads)
        self.encoder_mu = OnnxRunner('vae_encoder', self.precision, self.threads, base_dir)
        self.decoder = OnnxRunner('vae_decoder', self.precision, self.threads, base_dir)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self.encoder_mu(x)

    def decode(self, mu: np.ndarray) -> np.ndarray:
        return self.decoder(mu)
