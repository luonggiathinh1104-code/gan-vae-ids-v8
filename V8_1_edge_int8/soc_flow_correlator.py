# -*- coding: utf-8 -*-
"""Strictly Causal, Protocol- and Burst-Rate-Aware SOC Flow Alert Correlator (Torch-free).

Operates strictly OUTSIDE `runtime/` (zero changes to packet-level ONNX predictions or
SHA-256 parity). Uses ZERO hardcoded IP addresses, ZERO hardcoded port numbers, and ZERO
ground-truth labels.

Design (physical protocol & burst-rate principles):
  1. `suppress_w1_w5`: suppresses neural warm-up noise during cold-start windows 1..5.
  2. TCP flows:
     - Hard protocol/behavior violation (`mqtt_behavior_context`, `mqtt_error`, `protocol_error`,
       or `error/malformed/invalid` in `protocol_status`): escalate with `>= 2` post-warmup hard
       alerts and `>= 50%` alert ratio (catches short 2-packet SYN floods while ignoring isolated
       hiccups on long clean flows).
     - Neural-only anomaly (no hard protocol violation): require `>= 5` post-warmup alerts and
       `>= 50%` alert ratio.
  3. Non-TCP flows (UDP/ICMP/OTHER):
     - Require `>= 10` post-warmup alerts, a 10-second burst peak of `>= 10` alerts, AND
       `>= 50%` alert ratio (rejects 1-2 packet broadcasts and low-rate steady beacons while
       catching volumetric floods and scans).

Evaluates BOTH:
  - `causal_proto_rate_soc_v2`: completed-flow decision from the causal counters (directly
    comparable to `any_alert_raw`, `majority_vote_raw`, and `sustained_5pkt_50pct`).
  - `causal_proto_rate_soc_v2_online`: strictly causal irreversible online latch firing in
    real time (requires `tot == pwu_tot` or `pwu_tot >= 10` on TCP to avoid premature latching
    on pre-existing warm-up flows), recording exact detection latency.
"""
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional

import numpy as np


HARD_SCORERS = frozenset({'mqtt_behavior_context', 'mqtt_error', 'protocol_error'})
HARD_STATUS_TOKENS = ('error', 'malformed', 'invalid')


def is_hard_protocol_alert(scorer: str, protocol_status: str) -> bool:
    """Return True iff the packet alert reflects a deterministic protocol/behavior violation."""
    sc = (scorer or '').strip().lower()
    if sc in HARD_SCORERS:
        return True
    ps = (protocol_status or '').strip().lower()
    return any(tok in ps for tok in HARD_STATUS_TOKENS)


@dataclass
class FlowState:
    flow_key: str
    proto: str
    first_ts: float
    last_ts: float
    tot: int = 0
    pwu_tot: int = 0
    al_raw: int = 0
    pwu_al: int = 0
    pwu_hard: int = 0
    recent_al_ts: deque = field(default_factory=deque)
    peak_burst_alerts: int = 0
    online_alerted: bool = False
    online_first_alert_ts: Optional[float] = None
    online_trigger_rule: Optional[str] = None
    # Optional metadata filled during offline scoring
    y_true: int = 0
    attack_type: str = 'benign'
    benign_phase_only: bool = False
    attack_mix_only: bool = False


class CausalSocFlowCorrelator:
    """Online, zero-IP, zero-port-hardcoded SOC flow correlator."""

    def __init__(
        self,
        warmup_windows: int = 5,
        tcp_hard_min_alerts: int = 2,
        tcp_neural_min_alerts: int = 5,
        tcp_existing_flow_min_eval: int = 10,
        non_tcp_min_alerts: int = 10,
        non_tcp_burst_window_s: float = 10.0,
        non_tcp_min_burst_alerts: int = 10,
        min_alert_ratio: float = 0.50,
    ):
        self.warmup_windows = int(warmup_windows)
        self.tcp_hard_min_alerts = int(tcp_hard_min_alerts)
        self.tcp_neural_min_alerts = int(tcp_neural_min_alerts)
        self.tcp_existing_flow_min_eval = int(tcp_existing_flow_min_eval)
        self.non_tcp_min_alerts = int(non_tcp_min_alerts)
        self.non_tcp_burst_window_s = float(non_tcp_burst_window_s)
        self.non_tcp_min_burst_alerts = int(non_tcp_min_burst_alerts)
        self.min_alert_ratio = float(min_alert_ratio)
        self.flows: Dict[str, FlowState] = {}

    def observe(
        self,
        flow_key: str,
        proto: str,
        ts: float,
        window: int,
        op_attack: int,
        scorer: str = '',
        protocol_status: str = '',
    ) -> bool:
        """Process one packet strictly causally and return the online latched alert state."""
        ts_f = float(ts)
        st = self.flows.get(flow_key)
        if st is None:
            st = FlowState(
                flow_key=flow_key,
                proto=(proto or 'OTHER').upper(),
                first_ts=ts_f,
                last_ts=ts_f,
            )
            self.flows[flow_key] = st
        elif ts_f > st.last_ts:
            st.last_ts = ts_f

        st.tot += 1
        is_al = int(op_attack) == 1
        if is_al:
            st.al_raw += 1

        if int(window) > self.warmup_windows:
            st.pwu_tot += 1
            if is_al:
                st.pwu_al += 1
                if is_hard_protocol_alert(scorer, protocol_status):
                    st.pwu_hard += 1
                st.recent_al_ts.append(ts_f)
                cutoff = ts_f - self.non_tcp_burst_window_s
                while st.recent_al_ts and st.recent_al_ts[0] < cutoff:
                    st.recent_al_ts.popleft()
                cur_burst = len(st.recent_al_ts)
                if cur_burst > st.peak_burst_alerts:
                    st.peak_burst_alerts = cur_burst
            else:
                cutoff = ts_f - self.non_tcp_burst_window_s
                while st.recent_al_ts and st.recent_al_ts[0] < cutoff:
                    st.recent_al_ts.popleft()

            if not st.online_alerted and st.pwu_tot > 0:
                ratio = st.pwu_al / float(st.pwu_tot)
                cur_burst = len(st.recent_al_ts)
                rule = None
                if st.proto == 'TCP':
                    eval_ready = (st.tot == st.pwu_tot) or (st.pwu_tot >= self.tcp_existing_flow_min_eval)
                    if eval_ready and ratio >= self.min_alert_ratio:
                        if st.pwu_hard >= self.tcp_hard_min_alerts:
                            rule = 'tcp_hard_protocol_violation'
                        elif st.pwu_al >= self.tcp_neural_min_alerts:
                            rule = 'tcp_sustained_neural'
                else:
                    if (
                        st.pwu_al >= self.non_tcp_min_alerts
                        and cur_burst >= self.non_tcp_min_burst_alerts
                        and ratio >= self.min_alert_ratio
                    ):
                        rule = 'non_tcp_burst_rate'
                if rule is not None:
                    st.online_alerted = True
                    st.online_first_alert_ts = ts_f
                    st.online_trigger_rule = rule

        return st.online_alerted

    def decide_completed_flow(self, st: FlowState) -> bool:
        """Evaluate completed-flow decision from the causal counters (v2)."""
        if st.pwu_tot <= 0:
            return False
        ratio = st.pwu_al / float(st.pwu_tot)
        if ratio < self.min_alert_ratio:
            return False
        if st.proto == 'TCP':
            if st.pwu_hard >= self.tcp_hard_min_alerts:
                return True
            return st.pwu_al >= self.tcp_neural_min_alerts
        return (
            st.pwu_al >= self.non_tcp_min_alerts
            and st.peak_burst_alerts >= self.non_tcp_min_burst_alerts
        )


def _cm_dict(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    tnr = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    bal = 0.5 * (rec + tnr)
    denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((float(tp) * float(tn) - float(fp) * float(fn)) / denom) if denom > 0 else 0.0
    return {
        'total': int(n),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'fpr': float(fpr),
        'balanced_accuracy': float(bal),
        'mcc': float(mcc),
    }


def evaluate_all_soc_rules(
    correlator: CausalSocFlowCorrelator,
    flow_list: Iterable[FlowState],
    benign_hours: Optional[float] = None,
) -> dict:
    """Compute exact integer CM metrics across 7 SOC flow rules (baseline + v2)."""
    flows = list(flow_list)
    n_ben = sum(1 for s in flows if s.y_true == 0)
    n_atk = sum(1 for s in flows if s.y_true == 1)
    n_ben_phase = sum(1 for s in flows if s.y_true == 0 and s.benign_phase_only)
    n_atk_mix_ben = sum(1 for s in flows if s.y_true == 0 and not s.benign_phase_only)

    rule_preds: Dict[str, List[bool]] = {
        'any_alert_raw': [],
        'majority_vote_raw': [],
        'suppress_w1_w5_majority': [],
        'suppress_w1_w5_sustained_5pkt_50pct': [],
        'suppress_w1_w5_sustained_10pkt_50pct': [],
        'causal_proto_rate_soc_v2': [],
        'causal_proto_rate_soc_v2_online': [],
    }
    for s in flows:
        rule_preds['any_alert_raw'].append(s.al_raw >= 1)
        rule_preds['majority_vote_raw'].append(s.al_raw > (s.tot / 2.0))
        rule_preds['suppress_w1_w5_majority'].append(s.pwu_tot > 0 and s.pwu_al > (s.pwu_tot / 2.0))
        rule_preds['suppress_w1_w5_sustained_5pkt_50pct'].append(
            s.pwu_tot > 0 and s.pwu_al >= 5 and s.pwu_al >= 0.5 * s.pwu_tot
        )
        rule_preds['suppress_w1_w5_sustained_10pkt_50pct'].append(
            s.pwu_tot > 0 and s.pwu_al >= 10 and s.pwu_al >= 0.5 * s.pwu_tot
        )
        rule_preds['causal_proto_rate_soc_v2'].append(correlator.decide_completed_flow(s))
        rule_preds['causal_proto_rate_soc_v2_online'].append(bool(s.online_alerted))

    rules_out = {}
    for rname, preds in rule_preds.items():
        tp = fp = tn = fn = 0
        ben_phase_fp = 0
        atk_mix_fp = 0
        atk_totals: Dict[str, int] = {}
        atk_tp: Dict[str, int] = {}
        latencies: List[float] = []

        for s, pred in zip(flows, preds):
            if s.y_true == 1:
                at = s.attack_type or 'attack'
                atk_totals[at] = atk_totals.get(at, 0) + 1
                if pred:
                    tp += 1
                    atk_tp[at] = atk_tp.get(at, 0) + 1
                    if rname == 'causal_proto_rate_soc_v2_online' and s.online_first_alert_ts is not None:
                        latencies.append(max(0.0, s.online_first_alert_ts - s.first_ts))
                else:
                    fn += 1
            else:
                if pred:
                    fp += 1
                    if s.benign_phase_only:
                        ben_phase_fp += 1
                    else:
                        atk_mix_fp += 1
                else:
                    tn += 1

        m = _cm_dict(tp, fp, tn, fn)
        m['benign_phase_fp_groups'] = int(ben_phase_fp)
        m['attack_mix_fp_groups'] = int(atk_mix_fp)
        if benign_hours is not None and benign_hours > 0 and n_ben_phase > 0:
            m['false_alerts_per_hour_benign_phase'] = round(ben_phase_fp / float(benign_hours), 2)
        if atk_totals:
            per_atk = {}
            for at in sorted(atk_totals):
                t_a = atk_totals[at]
                p_a = atk_tp.get(at, 0)
                per_atk[at] = {'tp': p_a, 'fn': t_a - p_a, 'total': t_a, 'recall': p_a / float(t_a)}
            m['per_attack_flow_recall'] = per_atk
            m['macro_flow_recall'] = float(sum(v['recall'] for v in per_atk.values()) / len(per_atk))
        if rname == 'causal_proto_rate_soc_v2_online' and latencies:
            arr = np.asarray(latencies, dtype=np.float64)
            m['online_detection_latency_s'] = {
                'count': int(len(arr)),
                'p50': round(float(np.percentile(arr, 50)), 4),
                'p95': round(float(np.percentile(arr, 95)), 4),
                'max': round(float(np.max(arr)), 4),
            }
        rules_out[rname] = m

    return {
        'total_groups': len(flows),
        'benign_groups': int(n_ben),
        'attack_groups': int(n_atk),
        'benign_phase_only_groups': int(n_ben_phase),
        'attack_mix_benign_groups': int(n_atk_mix_ben),
        'rules': rules_out,
    }
