"""V8 EarlyDiverseIDS: 3-Exit GAN-VAE + EEFP Meta-Predictor (Kubaty et al., ICML 2026).

Exit 1 (Encoder-only, 0 Decoder calls):
  - Pre-decoder QualityExit + Encoder-only signals + EEFP Meta-Classifier (EEFlattenMLP).
  - Predicts p(otimes_1 = 1 | x): exits early on confident Normal AND confident Attack /
    futile samples where Exit 2 & Exit 3 would not improve the decision.
  - Always reserves 128 random packets/window (or finite-population Serfling-Hoeffding 157/137/108 under --conformal-eefp) for unbiased Adaptive Threshold (AT) updates.
Exit 2 (Decoder + Diversity Reference):
  - Runs VAE.decoder on unresolved packets; non-MQTT accepted normal exits here.
Exit 3 (Full R743 MidstreamIDS + AT + MQTT Late Recheck):
  - Runs full adaptive reference/threshold & session-aware scoring on remaining packets.
"""
from runtime.paths import RUNTIME_DIR
from collections import Counter, deque
from pathlib import Path
import numpy as np
from runtime.drift.midstream_router import MidstreamIDS
from runtime.early_exit.diversity import DiversityExit
from runtime.drift.stream_observer import PopulationObserver
from runtime.core.signatures import keys as sig_keys
from runtime.early_exit.eefp_predictor import EEFPPredictor, extract_exit1_signals, extract_exit2_signals

STRICT_PURE_AI_CONFORMAL_ARTIFACT = RUNTIME_DIR / 'artifacts' / 'eefp_strict_pure_ai' / 'eefp_conformal_strict_pure_ai.pkl'


class EarlyDiverseIDS:
    governor = 'bounded'

    def __init__(self, adaptation=True, seed=None, eefp_enabled=True, eefp_model_path=None,
                 eefp_tau_normal=None, eefp_tau_attack=None,
                 conformal_eefp=False, conformal_alpha=None, conformal_epsilon=None,
                 conformal_delta=None, conformal_eta=0.10,
                 pure_ai=True, strict_pure_ai=True):
        from runtime.config_loader import get_config
        cfg = get_config()
        ee_cfg = cfg['early_exit']
        eefp_cfg = ee_cfg.get('eefp', {})
        if seed is None:
            seed = int(cfg.get('seed', 20261102))
        self.reserved_packets = int(ee_cfg.get('reserved_packets_per_window', 128))
        self.conformal_eefp = bool(conformal_eefp)
        self.conformal_alpha = conformal_alpha
        self.conformal_epsilon = conformal_epsilon
        self.conformal_delta = 0.05 if conformal_delta is None else float(conformal_delta)
        self.conformal_eta = float(conformal_eta)
        self.audit_sample_packets = int(ee_cfg.get('audit_sample_packets', 25))
        self.freeze_windows = int(ee_cfg.get('freeze_windows_on_disagreement', 3))

        self.fallback = MidstreamIDS(adaptation=adaptation, seed=seed)
        self.source = self.fallback.source
        self.base = self.fallback.base
        self.guard = self.fallback.guard
        self.diversity = DiversityExit(self.source)
        self.early_exit = True
        self.seed = seed
        self.window = 0
        self.generation = 0
        self.buffer = deque(maxlen=1000)
        self.context = {}
        self.physical = None
        self.diversity_allowed = None
        self.observer = PopulationObserver(seed)
        self.exit_frozen_until = 0

        # V8/V8.1 EEFP state
        self.eefp_enabled = bool(eefp_enabled)
        self.eefp_exit2_enabled = True
        self.eefp_tau_normal = eefp_cfg.get('tau_normal') if eefp_tau_normal is None else eefp_tau_normal
        self.eefp_tau_attack = eefp_cfg.get('tau_attack') if eefp_tau_attack is None else eefp_tau_attack
        self.eefp_tau_normal_2 = eefp_cfg.get('tau_normal_2')
        self.eefp_tau_attack_2 = eefp_cfg.get('tau_attack_2')
        self.eefp_guards = (None, None, None)
        self.online_refs = None
        self.eefp = None
        self.strict_pure_ai = bool(strict_pure_ai) and bool(pure_ai)
        self.pure_ai = bool(pure_ai) or self.strict_pure_ai
        self.collect_eefp_records = False
        self.collected_windows = []

        if self.eefp_enabled:
            if self.conformal_eefp:
                from runtime.early_exit.conformal_eefp import ConformalEEFPPredictor
                if eefp_model_path is not None:
                    conf_path = Path(eefp_model_path)
                elif self.strict_pure_ai:
                    if not STRICT_PURE_AI_CONFORMAL_ARTIFACT.is_file():
                        raise FileNotFoundError(
                            f'Missing required Strict Pure-AI Conformal EEFP artifact (no silent fallback): {STRICT_PURE_AI_CONFORMAL_ARTIFACT}'
                        )
                    conf_path = STRICT_PURE_AI_CONFORMAL_ARTIFACT
                else:
                    conf_path = RUNTIME_DIR / 'artifacts' / 'eefp_conformal.pkl'
                if conf_path.is_file():
                    self.eefp = ConformalEEFPPredictor(conf_path, alpha=self.conformal_alpha, epsilon=self.conformal_epsilon)
                else:
                    self.eefp_enabled = False
            else:
                model_path = Path(eefp_model_path) if eefp_model_path else (RUNTIME_DIR / 'artifacts' / 'eefp_model.pkl')
                if model_path.is_file():
                    self.eefp = EEFPPredictor(model_path)
                else:
                    self.eefp_enabled = False

    @property
    def preserve_unverified_source_alerts(self):
        return self.fallback.preserve_unverified_source_alerts

    @preserve_unverified_source_alerts.setter
    def preserve_unverified_source_alerts(self, v):
        self.fallback.preserve_unverified_source_alerts = v

    def set_feature_views(self, x):
        self.physical = np.asarray(x)

    def set_admission_context(self, *args):
        self.context['admission'] = args

    def set_session_evidence(self, *args):
        self.context['evidence'] = args

    def set_window_context(self, sids, ages, clock, own, cohort, groups=None):
        self.context['window'] = (sids, ages, clock, own, cohort, groups)

    def set_control_publishers(self, *args):
        self.context['publishers'] = args

    def set_protocol_context(self, *args):
        self.context['protocol'] = args

    def set_diversity_context(self, allowed, subtypes=None):
        self.diversity_allowed = np.asarray(allowed, bool)
        self.diversity_types = subtypes

    def set_eefp_guards(self, behavior_bad, protocol_error, media_eligible=None):
        self.eefp_guards = (
            np.asarray(behavior_bad, bool),
            np.asarray(protocol_error, bool),
            None if media_eligible is None else np.asarray(media_eligible, bool),
        )

    def set_online_refs(self, refs):
        self.online_refs = refs

    def predict(self, raw, ids, core_allowed=None):
        self.window += 1
        n = len(raw)
        tau = float(self.source.bundle['threshold'])
        physical = raw if self.physical is None else self.physical
        self.physical = None
        self.source.begin_window()

        pre_mask, pre_score = getattr(self, 'predecoder_quality', (np.zeros(n, bool), np.full(n, np.inf)))
        self.predecoder_quality = (np.zeros(n, bool), np.full(n, np.inf))
        beh_bad, proto_err, media_elig = self.eefp_guards
        self.eefp_guards = (None, None, None)
        online_refs = self.online_refs
        self.online_refs = None

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.window, 20261111]))
        if getattr(self, 'conformal_eefp', False):
            from runtime.early_exit.conformal_eefp import statistical_reserved_count
            reserved_n = statistical_reserved_count(n, getattr(self, 'conformal_eta', 0.10), getattr(self, 'conformal_delta', 0.05))
        else:
            reserved_n = self.reserved_packets
        reserved = rng.choice(n, min(n, reserved_n), False)
        reserved_mask = np.zeros(n, bool)
        reserved_mask[reserved] = True

        pre_mask = np.asarray(pre_mask, bool).copy() & bool(self.early_exit)
        pre_candidates = int(pre_mask.sum())
        pre_mask[reserved] = False

        permit = np.zeros(n, bool) if self.diversity_allowed is None else self.diversity_allowed.copy()
        self.diversity_allowed = None
        types = getattr(self, 'diversity_types', None)
        synack = np.zeros(n, bool) if types is None else (np.asarray(types) == 98) & (raw[:, 18] > 0) & (raw[:, 12] == 0)
        arp = np.zeros(n, bool) if types is None else (np.asarray(types) == 104) & (raw[:, 5] > 0)
        permit &= ((raw[:, 6] > 0) | (raw[:, 7] > 0) | arp) & ((raw[:, 15] == 0) | synack) & (raw[:, 16] == 0)

        gate_view = np.asarray(physical).copy()
        mqtt = raw[:, 26] > 0
        gate_view[mqtt] = raw[mqtt]

        # Population observer ALWAYS sees complete physical window (unbiased drift monitoring)
        population = self.observer.observe(self.source, physical)
        for route in (self.fallback.original, self.fallback.extended):
            for reference in (route.base, route.guard):
                reference.population_ready = self.observer.alert_run >= 2

        # ---------------- EXIT 1: Encoder-only EEFP Meta-Predictor ----------------
        eefp_exit1_mask = np.zeros(n, bool)
        eefp_exit1_normal = np.zeros(n, bool)
        eefp_exit1_attack = np.zeros(n, bool)
        eefp_probs = np.full(n, np.nan, dtype=np.float64)
        exit1_signals = None

        use_eefp = bool(self.early_exit and self.eefp_enabled and self.eefp is not None and not self.collect_eefp_records)
        if use_eefp or self.collect_eefp_records:
            exit1_signals = extract_exit1_signals(
                source=self.source,
                diversity=self.diversity,
                raw=raw,
                physical=physical,
                pre_mask=pre_mask,
                pre_score=pre_score,
                permit=permit,
                core_allowed=core_allowed,
                behavior_bad=beh_bad,
                protocol_error=proto_err,
                media_eligible=media_elig,
                online_refs=online_refs,
                adaptive_behavior=bool(getattr(self, 'adaptive_behavior', False)),
                pure_ai=bool(getattr(self, 'pure_ai', True)),
            )

        if use_eefp:
            if getattr(self, 'conformal_eefp', False):
                eefp_out = self.eefp.decide_exit1(
                    exit1_signals,
                    alpha=getattr(self, 'conformal_alpha', None),
                    epsilon=getattr(self, 'conformal_epsilon', None),
                )
            else:
                eefp_out = self.eefp.decide_exit1(
                    exit1_signals,
                    tau_normal=self.eefp_tau_normal,
                    tau_attack=self.eefp_tau_attack,
                )
            eefp_probs = eefp_out['p_exit']
            # Never bypass reserved=128 random packets so AT reference updates stay unbiased
            eefp_exit1_normal = eefp_out['exit1_normal'] & (~reserved_mask)
            eefp_exit1_attack = eefp_out['exit1_attack'] & (~reserved_mask)
            eefp_exit1_mask = eefp_exit1_normal | eefp_exit1_attack

        # Combined Exit 1 mask (EEFP Exit 1 + existing predecoder quality exit)
        exit1_total_mask = pre_mask | eefp_exit1_mask

        # ---------------- EXIT 2: DiversityExit (Decoder on unresolved permitted rows) ----------------
        gate = self.diversity.predict(
            gate_view,
            permit & (~exit1_total_mask),
            early=(self.early_exit and self.window > self.exit_frozen_until and not self.collect_eefp_records),
            subtypes=types,
        )
        self.diversity_types = None

        audit_rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.window]))
        audit_ids = audit_rng.choice(n, min(n, self.audit_sample_packets), False)
        ai = audit_ids[gate['early'][audit_ids] & (~mqtt[audit_ids] | gate['quality_early_mask'][audit_ids])]
        disagreements = 0
        if len(ai):
            at = None if types is None else np.asarray(types)[ai]
            teacher = self.diversity.predict(gate_view[ai], permit[ai], early=False, subtypes=at)
            reject = ai[~teacher['accepted']]
            disagreements = len(reject)
            gate['accepted'][reject] = False
            gate['early'][reject] = False
            gate['quality_early_mask'][reject] = False
            gate['decoder_rows'] += teacher['decoder_rows']
            if disagreements:
                self.exit_frozen_until = self.window + self.freeze_windows

        # Clear MQTT rows NOT exited by EEFP still go through R743 for reference updates
        if getattr(self, 'pure_ai', True):
            late = np.zeros(n, bool)
        else:
            late = gate['accepted'] & mqtt & (np.asarray(types) != 98 if types is not None else True) & (~exit1_total_mask)
        gate['accepted'][pre_mask] = True
        gate['early'][pre_mask] = True
        gate['score'][pre_mask] = pre_score[pre_mask]

        # Packets resolved after Exit 1 + DiversityExit
        accept_normal = (gate['accepted'] & (~late) & (~eefp_exit1_attack)) | pre_mask | eefp_exit1_normal
        resolved_after_div = accept_normal | eefp_exit1_attack

        # Exit-3 rescuability & session risk guards
        sess_ev = np.asarray(self.context['evidence'][0], bool) if 'evidence' in self.context else np.zeros(n, bool)
        proto_cand = np.asarray(self.context['protocol'][0], bool) if 'protocol' in self.context else np.zeros(n, bool)
        own_risk_arr = np.asarray(self.context['window'][3], bool) if ('window' in self.context and self.context['window'][3] is not None) else np.zeros(n, bool)
        core_ok_arr = exit1_signals['core_allowed'] if exit1_signals is not None else (np.ones(n, bool) if core_allowed is None else np.asarray(core_allowed, bool))
        media_elig_arr = exit1_signals['media_eligible'] if exit1_signals is not None else (np.zeros(n, bool) if media_elig is None else np.asarray(media_elig, bool))
        def_atk_arr = exit1_signals['definite_attack'] if exit1_signals is not None else np.zeros(n, bool)
        exit3_rescuable = (sess_ev | proto_cand | media_elig_arr | (mqtt & core_ok_arr)) & (~def_atk_arr)

        # ---------------- EXIT 2 (V8.1): EEFP With History (g2^h) ----------------
        eefp_exit2_normal = np.zeros(n, bool)
        eefp_exit2_attack = np.zeros(n, bool)
        eefp_exit2_mask = np.zeros(n, bool)
        ex2_sig = None
        cand2 = np.empty(0, dtype=int)
        if use_eefp and self.eefp_exit2_enabled and self.eefp.has_exit2:
            cand2 = np.flatnonzero((~resolved_after_div) & (~reserved_mask) & (~late))
            if len(cand2):
                raw_f32 = np.asarray(raw, dtype=np.float32)
                ch2 = self.source.channels(raw_f32[cand2])
                ex2_sig = extract_exit2_signals(
                    exit1_signals, ch2, self.source,
                    gate['accepted'][cand2], gate['score'][cand2], idx=cand2,
                )
                if getattr(self, 'conformal_eefp', False):
                    ex2_out = self.eefp.decide_exit2(
                        ex2_sig, def_atk_arr[cand2], exit3_rescuable[cand2], own_risk_arr[cand2],
                        alpha=getattr(self, 'conformal_alpha', None),
                        epsilon=getattr(self, 'conformal_epsilon', None),
                    )
                else:
                    ex2_out = self.eefp.decide_exit2(
                        ex2_sig, def_atk_arr[cand2], exit3_rescuable[cand2], own_risk_arr[cand2],
                        tau_normal_2=self.eefp_tau_normal_2, tau_attack_2=self.eefp_tau_attack_2,
                    )
                adapted_active = any(
                    ref.active is not None
                    for ref in (
                        self.fallback.original.base,
                        self.fallback.original.guard,
                        self.fallback.extended.base,
                        self.fallback.extended.guard,
                    )
                )
                ex2_norm_loc = ex2_out['exit2_normal']
                if adapted_active:
                    if getattr(self, 'conformal_eefp', False):
                        tl2 = float(ex2_out.get('tau_low_2', -1.0))
                        tn2_eff = (1.0 - 2.0 * tl2) if tl2 >= 0.0 else 2.0
                    else:
                        tn2_eff = self.eefp.tau_normal_2 if self.eefp_tau_normal_2 is None else float(self.eefp_tau_normal_2)
                    ex2_norm_loc = ex2_norm_loc & (
                        gate['accepted'][cand2]
                        | (ex2_sig['online_ref_ok'] & (~own_risk_arr[cand2]) & (ex2_out['p_exit2'] >= tn2_eff))
                        | ((ex2_sig['score_2'] <= 0.70 * tau) & (ex2_out['p_exit2'] >= max(tn2_eff, 0.95)))
                    )
                if getattr(self, 'adaptive_behavior', False):
                    ex2_norm_loc = ex2_norm_loc & ((~mqtt[cand2]) | sess_ev[cand2])
                if ex2_norm_loc.any():
                    eefp_exit2_normal[cand2[ex2_norm_loc]] = True
                if ex2_out['exit2_attack'].any():
                    eefp_exit2_attack[cand2[ex2_out['exit2_attack']]] = True
                eefp_exit2_mask = eefp_exit2_normal | eefp_exit2_attack

        accept_normal = accept_normal | eefp_exit2_normal
        resolved_before_exit3 = accept_normal | eefp_exit1_attack | eefp_exit2_attack
        ix = np.flatnonzero(~resolved_before_exit3)

        score = gate['score'] * tau
        pred = np.zeros(n, bool)
        source = np.full(n, -1, np.int8)
        kinds = np.full(n, 'diversity_full_normal', dtype='<U32')
        kinds[gate['early']] = 'diversity_early_normal'
        kinds[pre_mask] = 'mqtt_quality_predecoder'
        if eefp_exit1_normal.any():
            score[eefp_exit1_normal] = np.minimum(exit1_signals['score_1'][eefp_exit1_normal], tau * 0.999)
            pred[eefp_exit1_normal] = False
            kinds[eefp_exit1_normal] = 'eefp_exit1_normal'
        if eefp_exit1_attack.any():
            score[eefp_exit1_attack] = np.maximum(exit1_signals['score_1'][eefp_exit1_attack], tau + 1e-4)
            pred[eefp_exit1_attack] = True
            kinds[eefp_exit1_attack] = 'eefp_exit1_attack'
        if eefp_exit2_mask.any() and ex2_sig is not None:
            loc_mask = (eefp_exit2_mask)[cand2]
            ex2_pts = cand2[loc_mask]
            source[ex2_pts] = ex2_sig['src_attack'][loc_mask].astype(np.int8)
            if eefp_exit2_normal.any():
                loc_n = eefp_exit2_normal[cand2]
                score[eefp_exit2_normal] = np.minimum(ex2_sig['score_2'][loc_n], tau * 0.999)
                pred[eefp_exit2_normal] = False
                kinds[eefp_exit2_normal] = 'eefp_exit2_normal'
            if eefp_exit2_attack.any():
                loc_a = eefp_exit2_attack[cand2]
                score[eefp_exit2_attack] = np.maximum(ex2_sig['score_2'][loc_a], tau + 1e-4)
                pred[eefp_exit2_attack] = True
                kinds[eefp_exit2_attack] = 'eefp_exit2_attack'

        generation = np.ones(n, int)
        routed = resolved_before_exit3.copy()

        # ---------------- EXIT 3: Full R743 MidstreamIDS + AT ----------------
        r = dict(
            scalar_threshold=tau, reference_generation=self.generation, reference_refreshed=False,
            effective_thresholds_changed=False, rollback=False, control_calibrated_packets=0,
            control_new_alerts=0, drift_score=None, drift_alert=False,
            reference_timing='static_benign_diversity_reference', network_weights_frozen=True,
            labels_or_reviewer_used=False,
        )
        if len(ix):
            f = self.fallback
            f.set_feature_views(physical[ix])
            for key, method in [('admission', 'set_admission_context'), ('evidence', 'set_session_evidence'),
                                ('publishers', 'set_control_publishers'), ('protocol', 'set_protocol_context')]:
                if key in self.context:
                    getattr(f, method)(*[np.asarray(a)[ix] for a in self.context[key]])
            sid, age, clock, own, cohort, groups = self.context['window']
            take = lambda a: None if a is None else np.asarray(a)[ix]
            f.set_window_context(take(sid), take(age), clock, take(own), take(cohort), take(groups))
            umask_ix = reserved_mask[ix]
            core_ok_full = np.ones(n, bool) if core_allowed is None else np.asarray(core_allowed, bool)
            keys_phys = sig_keys(np.asarray(physical, np.float32)[:, :56])
            keys_raw = sig_keys(np.asarray(raw, np.float32)[:, :56])
            base_density = (Counter(k for k, ok in zip(keys_phys, core_ok_full) if ok), n)
            legacy_c = np.asarray(self.context['admission'][0], bool) if 'admission' in self.context else np.ones(n, bool)
            ext_c = np.ones(n, bool) if cohort is None else np.asarray(cohort, bool)
            guard_orig_density = (Counter(k for k, ok in zip(keys_raw, core_ok_full & legacy_c) if ok), n)
            guard_ext_density = (Counter(k for k, ok in zip(keys_raw, core_ok_full & ext_c) if ok), n)
            f.original.base.full_window_density = base_density
            f.extended.base.full_window_density = base_density
            f.original.guard.full_window_density = guard_orig_density
            f.extended.guard.full_window_density = guard_ext_density
            for route in (f.original, f.extended):
                route.base.unbiased_mask = umask_ix
                route.guard.unbiased_mask = umask_ix
            r = f.predict(np.asarray(raw)[ix], [ids[j] for j in ix],
                          None if core_allowed is None else np.asarray(core_allowed)[ix])
            score[ix] = r['score']
            pred[ix] = r['attack']
            source[ix] = r['source_attack']
            kinds[ix] = f.last_scorer_kind
            generation[ix] = f.last_scorer_generation
            routed[ix] = f.last_routed_mask
            self.generation = f.generation

        if getattr(self, 'pure_ai', True):
            suppressed = np.zeros(n, bool)
        else:
            suppressed = late & pred
            score[late] = gate['score'][late] * tau
            pred[late] = False
            kinds[late] = 'diversity_mqtt_recheck'
            generation[late] = 1
            routed[late] = True

        # Optional data collection for supervised EEFP training (records exact Exit 1, Exit 2, Exit 3 decisions)
        if self.collect_eefp_records and exit1_signals is not None:
            ch_all = self.source.channels(np.asarray(raw, np.float32))
            ex2_all = extract_exit2_signals(
                exit1_signals, ch_all, self.source,
                gate['accepted'], gate['score'], idx=None,
            )
            y2_hat = ex2_all['y2_hat']
            # Exit 3 prediction: full pipeline decision (plus guard flags applied in session_stream)
            y3_hat = pred.copy()
            y3_hat[exit1_signals['definite_attack']] = True
            self.collected_windows.append(dict(
                packet_ids=np.asarray(ids, dtype=np.int64),
                features=exit1_signals['features'],
                features2=ex2_all['features_local'],
                y1=exit1_signals['y1_hat'].astype(np.uint8),
                y2=y2_hat.astype(np.uint8),
                y3=y3_hat.astype(np.uint8),
                score1=exit1_signals['score_1'].astype(np.float32),
                score2=ex2_all['score_2'].astype(np.float32),
                exit3_rescuable=exit3_rescuable.astype(np.uint8),
                own_risk=own_risk_arr.astype(np.uint8),
                definite_attack=exit1_signals['definite_attack'].astype(np.uint8),
                definite_normal=exit1_signals['definite_normal'].astype(np.uint8),
                core_allowed=exit1_signals['core_allowed'].astype(np.uint8),
                media_eligible=exit1_signals['media_eligible'].astype(np.uint8),
                normal_ok=ex2_all['normal_ok'].astype(np.uint8),
            ))

        self.context = {}
        self.last_scorer_kind = kinds
        self.last_scorer_generation = generation
        self.last_routed_mask = routed

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.window]))
        audit = rng.choice(n, min(n, self.audit_sample_packets), False)
        rest = np.setdiff1d(np.arange(n), audit)
        chosen = np.r_[audit, rest[np.argsort(np.abs(score[rest] - tau))[:self.audit_sample_packets]]]
        for j in chosen:
            self.buffer.append(dict(
                packet_index=int(ids[j]), window=self.window,
                role='audit' if j in audit else 'uncertainty',
                model_attack=bool(pred[j]),
                source_attack=None if source[j] < 0 else bool(source[j]),
                score=float(score[j]), scalar_threshold=tau,
                scorer=str(kinds[j]), reference_generation=int(generation[j]),
                verdict='model_only_not_confirmed',
            ))

        exit1_count = int((pre_mask | eefp_exit1_mask).sum())
        exit2_count = int((resolved_before_exit3 & (~(pre_mask | eefp_exit1_mask))).sum())
        exit3_count = int(len(ix))

        r.update(
            window=self.window, attack=pred, source_attack=source, score=score,
            selected=len(chosen), buffer_occupancy=len(self.buffer),
            session_core_excluded=int((~np.asarray(core_allowed, bool)).sum()) if core_allowed is not None else 0,
            diversity_attempted=gate['attempted'],
            diversity_accepted=int(accept_normal.sum()),
            early_exit_packets=int(((gate['early'] & accept_normal) | eefp_exit1_mask | eefp_exit2_mask).sum()),
            diversity_decoder_rows=gate['decoder_rows'],
            r743_fallback_packets=exit3_count,
            source_decisions_skipped=int(resolved_before_exit3.sum()),
            diversity_mqtt_rechecked=int(late.sum()),
            diversity_mqtt_suppressed=int(suppressed.sum()),
            source_attack_unknown_value=-1,
            one_frozen_ganvae_plus_trained_exit_head=True,
            mqtt_recheck_is_early_exit=False,
            fallback_reference_scope='Reserved 128 random rows plus packets not exited by EEFP Exit 1 / Diversity + EEFP Exit 2',
        )
        r.update(population)
        r.update(early_audited=len(ai), early_disagreements=disagreements, early_exit_frozen_until=self.exit_frozen_until)
        r.update(embedding_cache_hits=self.source.embedding_hits, embedding_cache_misses=self.source.embedding_misses)
        r.update(
            diversity_template_hits=gate.get('template_hits', 0),
            quality_early_candidates=gate['quality_early_candidates'],
            quality_early_packets=int((gate['quality_early_mask'] & accept_normal).sum()),
            quality_mqtt_early_packets=int((gate['quality_early_mask'] & accept_normal & mqtt).sum()),
            quality_mqtt_rechecked=int((gate['quality_early_mask'] & late).sum()),
        )
        r.update(
            predecoder_candidates=pre_candidates,
            predecoder_exits=int(pre_mask.sum()),
            predecoder_audit_reserved=len(reserved),
            predecoder_sample_size=int(reserved_n),
            conformal_eefp=bool(getattr(self, 'conformal_eefp', False)),
            eefp_enabled=use_eefp,
            eefp_exit1_total=int(eefp_exit1_mask.sum()),
            eefp_exit1_normal=int(eefp_exit1_normal.sum()),
            eefp_exit1_attack=int(eefp_exit1_attack.sum()),
            eefp_exit2_total=int(eefp_exit2_mask.sum()),
            eefp_exit2_normal=int(eefp_exit2_normal.sum()),
            eefp_exit2_attack=int(eefp_exit2_attack.sum()),
            online_ref_exit1_normal=int((eefp_exit1_normal & exit1_signals['online_ref_normal']).sum()) if exit1_signals is not None else 0,
            eefp_exit1_normal_mask=eefp_exit1_normal,
            v8_exit1_packets=exit1_count,
            v8_exit2_packets=exit2_count,
            v8_exit3_packets=exit3_count,
            eefp_mean_prob=float(np.nanmean(eefp_probs)) if use_eefp and np.isfinite(eefp_probs).any() else None,
        )
        return r
