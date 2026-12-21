"""Factory for constructing IDS engine variants."""
from runtime.drift.engine import FinalIDS as Conditional, FinalIDSR5 as Original
from runtime.drift.routed import RoutedIDS


class ObserverIDS(Original):
    def predict(self, raw, ids, core_allowed=None):
        r = super().predict(raw, ids)
        r['session_core_excluded'] = 0
        return r


def build_engine(policy='coverage_routed', adaptation=True, session_mode='guard',
                 reference_lifecycle=False, robust_reference=False, selective_union=False, seed=20261102):
    if policy == 'bounded_routed' and session_mode == 'guard' and not (reference_lifecycle or robust_reference or selective_union):
        from runtime.early_exit.early_diverse import EarlyDiverseIDS
        return EarlyDiverseIDS(adaptation=adaptation, seed=seed)
    if sum([reference_lifecycle, robust_reference, selective_union]) > 1:
        raise ValueError('Choose one reference experiment')
    if selective_union:
        raise ValueError('Legacy selective_union module was separated into legacy_unused/ during T1 cleanup')
    if robust_reference:
        raise ValueError('Legacy robust_reference module was separated into legacy_unused/ during T1 cleanup')
    if reference_lifecycle:
        if policy != 'bounded_routed' or session_mode != 'guard':
            raise ValueError('Lifecycle requires bounded_routed and guard')
        return RoutedIDS(seed=seed, adaptation=adaptation, cohort_bootstrap=True, coverage_check=True, governor='lifecycle')
    if session_mode == 'observe' or policy == 'baseline':
        return ObserverIDS(seed=seed, adaptation=adaptation)
    if policy in ['bounded_routed', 'causal_routed', 'past_routed', 'historical_routed']:
        gov_map = {'bounded_routed': 'bounded', 'causal_routed': 'causal', 'past_routed': 'past', 'historical_routed': 'historical'}
        return RoutedIDS(seed=seed, adaptation=adaptation, cohort_bootstrap=True, coverage_check=True, governor=gov_map[policy])
    if policy in ['routed', 'cohort_routed', 'coverage_routed']:
        return RoutedIDS(seed=seed, adaptation=adaptation, cohort_bootstrap=policy != 'routed', coverage_check=policy == 'coverage_routed')
    if policy in ['temporal', 'temporal_balanced']:
        raise ValueError('Legacy temporal module was separated into legacy_unused/ during T1 cleanup')
    return Conditional(seed=seed, adaptation=adaptation, policy=policy)
