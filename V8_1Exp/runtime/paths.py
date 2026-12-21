"""Single source of truth for all runtime filesystem paths."""
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent
EDGE_ROOT = RUNTIME_DIR.parent
PROJECT_ROOT = EDGE_ROOT.parent
ARTIFACTS_DIR = RUNTIME_DIR / 'artifacts'
MODELS_DIR = RUNTIME_DIR / 'models'
VENDOR_DIR = RUNTIME_DIR / 'vendor'


def profile_path(filename: str) -> Path:
    return RUNTIME_DIR / filename


def artifact_path(filename: str) -> Path:
    return ARTIFACTS_DIR / filename

