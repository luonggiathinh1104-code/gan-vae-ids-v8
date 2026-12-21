"""Centralized YAML configuration loader with deep-merged deterministic defaults."""
import copy
import os
from pathlib import Path

from runtime.paths import EDGE_ROOT

try:
    import yaml
except ImportError:
    yaml = None

DEFAULT_CONFIG = {
    'seed': 20261102,
    'runtime': {
        'precision': 'int8_ptq_mixed',
        'ort_threads': 1,
        'policy': 'bounded_routed',
        'session_mode': 'guard',
        'max_packets': 1000,
        'max_buffer_seconds': 30.0,
        'adaptive_flush_seconds': None,
        'realtime_profile': {
            'max_packets': 256,
            'max_buffer_seconds': 5.0,
            'adaptive_flush_seconds': 2.0,
        },
    },
    'early_exit': {
        'reserved_packets_per_window': 128,
        'audit_sample_packets': 25,
        'freeze_windows_on_disagreement': 3,
        'online_ref_score_threshold': 0.95,
        'eefp': {
            'tau_normal': None,
            'tau_attack': None,
            'tau_normal_2': None,
            'tau_attack_2': None,
        },
    },
    'drift_adaptation': {
        'target_reference': {
            'blocks': 6,
            'rows_per_block': 128,
            'per_session': 8,
            'per_actor': 32,
            'min_fit': 64,
            'min_cal': 64,
            'min_validation': 32,
            'min_sessions': 8,
            'min_actors': 3,
            'max_actor_share': 0.4,
            'source_alarm_mass': 0.5,
            'max_messages_per_second': 20.0,
            'quantile': 1.0 - 0.01 / 3.0,
            'validation_tail': 0.10,
            'refresh_windows': 32,
            'max_expansion': 1.25,
            'min_contraction': 0.98,
            'anchor_floor': 0.95,
        },
        'media_target': {
            'min_actors': 1,
            'min_sessions': 1,
            'max_actor_share': 1.0,
        },
    },
}

_ACTIVE_CONFIG = None
_ACTIVE_CONFIG_PATH = None


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def resolve_config_path(path=None) -> Path:
    if path is not None:
        return Path(path).resolve()
    env_p = os.environ.get('V8_CONFIG', '').strip()
    if env_p:
        return Path(env_p).resolve()
    return (EDGE_ROOT / 'config.yaml').resolve()


def load_config(path=None) -> dict:
    """Load config.yaml (or V8_CONFIG) merged onto DEFAULT_CONFIG and cache it."""
    global _ACTIVE_CONFIG, _ACTIVE_CONFIG_PATH
    cfg_path = resolve_config_path(path)
    loaded = {}
    if cfg_path.is_file() and yaml is not None:
        raw = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}
        if not isinstance(raw, dict):
            raise ValueError(f'Config file must define a YAML mapping: {cfg_path}')
        loaded = raw
    _ACTIVE_CONFIG = _deep_merge(DEFAULT_CONFIG, loaded)
    _ACTIVE_CONFIG_PATH = cfg_path
    return copy.deepcopy(_ACTIVE_CONFIG)


def get_config() -> dict:
    """Return active config, lazily loading from config.yaml on first access."""
    if _ACTIVE_CONFIG is None:
        return load_config()
    return copy.deepcopy(_ACTIVE_CONFIG)


def get_config_path() -> Path:
    if _ACTIVE_CONFIG_PATH is None:
        load_config()
    return _ACTIVE_CONFIG_PATH
