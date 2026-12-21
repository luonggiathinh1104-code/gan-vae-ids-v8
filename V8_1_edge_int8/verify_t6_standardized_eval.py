# -*- coding: utf-8 -*-
"""Deterministic verification contract for T6 standardized evaluation."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EDGE_ROOT = Path(__file__).resolve().parent


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='t6_verify_') as tmp:
        out_dir = Path(tmp) / 't6_out'
        subprocess.check_call([
            sys.executable, str(EDGE_ROOT / 't6_standardized_eval.py'),
            '--datasets', 'gothx_v1',
            '--limit-per-file', '1200',
            '--repeats', '2',
            '--skip-warmup',
            '--skip-t4-blind',
            '--out', str(out_dir),
        ])
        doc = json.loads((out_dir / 'T6_STANDARDIZED_EVAL.json').read_text(encoding='utf-8'))
        rec = doc['datasets']['gothx_v1']
        p = rec['packet_level']
        assert p['total'] == p['tp'] + p['fp'] + p['tn'] + p['fn'] + p['unknown']
        assert p['pr_auc'] is not None and 0.0 <= p['pr_auc'] <= 1.0
        assert p['roc_auc'] is not None and 0.0 <= p['roc_auc'] <= 1.0
        assert rec['exact_repeat_parity'] is True
        assert rec['flow_level']['total_sessions'] > 0
        for rule in ('any_alert_rule', 'majority_vote_rule'):
            fm = rec['flow_level'][rule]
            assert fm['total'] == fm['tp'] + fm['fp'] + fm['tn'] + fm['fn'] == rec['flow_level']['total_sessions']
        assert (out_dir / 'T6_STANDARDIZED_EVAL.md').is_file()
        print('[VERIFY T6 ALL PASS]', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
