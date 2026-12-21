"""Factory for constructing IDS engine variants."""
from runtime.drift.engine import FinalIDS as Conditional, FinalIDSR5 as Original
from runtime.drift.routed import RoutedIDS


class ObserverIDS(Original):
    def predict(self, raw, ids, core_allowed=None):
        r = super().predict(raw, ids)
        r['session_core_excluded'] = 0
        return r


def build_engine(policy='coverage_routed', adaptation=True, session_mode='guard',
                 reference_lifecycle=False, robust_reference=False, selective_union=False):
    if policy == 'bounded_routed' and session_mode == 'guard' and not (reference_lifecycle or robust_reference or selective_union):
        from runtime.early_exit.early_diverse import EarlyDiverseIDS
        return EarlyDiverseIDS(adaptation=adaptation)
    if sum([reference_lifecycle, robust_reference, selective_union]) > 1:
        raise ValueError('Choose one reference experiment')
    if selective_union:
        if policy != 'bounded_routed' or session_mode != 'guard':
            raise ValueError('Selective union requires bounded_routed and guard')
        from runtime.drift.selective_union import SelectiveUnionIDS
        return SelectiveUnionIDS(adaptation=adaptation)
    if robust_reference:
        if policy != 'bounded_routed' or session_mode != 'guard':
            raise ValueError('Robust reference requires bounded_routed and guard')
        return RoutedIDS(adaptation=adaptation, cohort_bootstrap=True, coverage_check=True, governor='robust')
    if reference_lifecycle:
        if policy != 'bounded_routed' or session_mode != 'guard':
            raise ValueError('Lifecycle requires bounded_routed and guard')
        return RoutedIDS(adaptation=adaptation, cohort_bootstrap=True, coverage_check=True, governor='lifecycle')
    if session_mode == 'observe' or policy == 'baseline':
        return ObserverIDS(adaptation=adaptation)
    if policy in ['bounded_routed', 'causal_routed', 'past_routed', 'historical_routed']:
        gov_map = {'bounded_routed': 'bounded', 'causal_routed': 'causal', 'past_routed': 'past', 'historical_routed': 'historical'}
        return RoutedIDS(adaptation=adaptation, cohort_bootstrap=True, coverage_check=True, governor=gov_map[policy])
    if policy in ['routed', 'cohort_routed', 'coverage_routed']:
        return RoutedIDS(adaptation=adaptation, cohort_bootstrap=policy != 'routed', coverage_check=policy == 'coverage_routed')
    if policy in ['temporal', 'temporal_balanced']:
        from runtime.drift.temporal import TemporalIDS
        return TemporalIDS(adaptation=adaptation, balanced=policy == 'temporal_balanced')
    return Conditional(adaptation=adaptation, policy=policy)
