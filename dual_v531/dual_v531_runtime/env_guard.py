# -*- coding: utf-8 -*-
"""Single-thread BLAS/OMP environment guard and runtime verification via threadpoolctl."""
import os
from typing import List, Tuple

THREAD_ENV_VARS = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_CBWR": "COMPATIBLE",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def enforce_single_thread_env() -> None:
    for k, v in THREAD_ENV_VARS.items():
        os.environ[k] = v


def get_threadpool_report() -> List[dict]:
    import threadpoolctl  # type: ignore
    return list(threadpoolctl.threadpool_info())


def verify_single_thread_blas(strict: bool = True) -> Tuple[bool, List[dict]]:
    info = get_threadpool_report()
    bad = [p for p in info if int(p.get("num_threads", 0)) != 1]
    ok = (len(info) > 0) and (len(bad) == 0)
    if strict and not ok:
        raise RuntimeError(
            "Single-thread BLAS verification FAILED! Set single-thread BLAS env vars BEFORE Python startup. "
            f"Observed pools: {info}"
        )
    return ok, info
