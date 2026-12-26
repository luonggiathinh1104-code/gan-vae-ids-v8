# -*- coding: utf-8 -*-
"""Canonical Exit-1/2/3 scorer bucketing shared by PC and Raspberry Pi 4 evaluators.

Matches `runtime/early_exit/early_diverse.py` (L329-460):
  - Exit 1 (bucket 0): `eefp_exit1*` and `mqtt_quality_predecoder`
  - Exit 2 (bucket 1): `eefp_exit2*` and `diversity_*`
      (`diversity_early_normal`, `diversity_full_normal`, `diversity_mqtt_recheck`)
  - Exit 3 (bucket 2): everything else (full GAN-VAE + AT / protocol session fallback)
"""

EXIT_BUCKET_SCHEMA = 'canonical_v1'


def canonical_exit_bucket(scorer: str) -> int:
    s = scorer or ''
    if s.startswith('eefp_exit1') or s == 'mqtt_quality_predecoder':
        return 0
    if s.startswith('eefp_exit2') or s.startswith('diversity_'):
        return 1
    return 2
