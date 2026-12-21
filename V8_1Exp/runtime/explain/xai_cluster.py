"""Zero-cost per-feature XAI attribution and online open-set latent clustering.

Pure NumPy + Python stdlib (Torch-free, Pandas-free, fully picklable for checkpoint/resume).
Runs exclusively on flagged attack packets, reusing cached normalized features,
latent embeddings (mu), and per-feature squared reconstruction errors from BenignIDS.
"""
import numpy as np
from runtime.core.features import FEATURES


def _feature_bucket(feat_name, scorer, score, behavior_bad=False):
    f = str(feat_name or '').lower()
    if any(k in f for k in ('protocol.udp', 'protocol.icmp', 'udp.payload_len', 'udp.len', 'icmp.type', 'icmp.code')):
        return 'UDP / ICMP Flood Anomaly'
    if 'service.http' in f:
        return 'HTTP / Application Flood Anomaly'
    if 'service.ssh' in f:
        return 'SSH / TCP Brute-Force & Scan Anomaly'
    if any(k in f for k in ('invalid_header', 'trailing_fragment', 'invalid_count')):
        return 'MQTT Malformed / Protocol Anomaly'
    if any(k in f for k in ('connack_error', 'clientid_length', 'connect_flags', 'username_length', 'password_length', 'mqtt_connect_count', 'mqtt.connect')):
        return 'MQTT Auth / Brute-Force Anomaly'
    if any(k in f for k in ('tcp.syn', 'syn_fraction', 'finrst_fraction', 'tcp.fin', 'tcp.rst', 'tcp.ack')):
        return 'TCP Scan / Connection Reset Anomaly'
    if any(k in f for k in ('topic_length', 'mqtt_publish_count', 'mqtt_message_count', 'mqtt.publish', 'mqtt.subscribe', 'mqtt.remaining_length')):
        if behavior_bad or scorer == 'mqtt_behavior_context':
            return 'MQTT Session / Behavior Flood'
        return 'MQTT Flood / Oversized Payload'
    if any(k in f for k in ('payload_std', 'unique_windows', 'payload_mean', 'payload_max', 'payload_sum', 'packet_count', 'direction_balance', 'empty_fraction')):
        if behavior_bad or scorer == 'mqtt_behavior_context':
            return 'MQTT Session / Behavior Flood'
        return 'Flow Burst / Timing Anomaly'
    if 'ip.len' in f or 'frame.len' in f:
        if scorer == 'physical_reference' and float(score) < 100.0:
            return 'Packet-Size / Domain-Shift Anomaly'
        if behavior_bad or scorer == 'mqtt_behavior_context':
            return 'MQTT Session / Behavior Flood'
        return 'Packet-Size / Payload Anomaly'
    return 'Unclassified Anomaly Pattern'


def _raw_val(raw_row, idx_map, name):
    idx = idx_map.get(name)
    if idx is None or idx >= len(raw_row):
        return 0.0
    try:
        return float(raw_row[idx])
    except (TypeError, ValueError):
        return 0.0


def infer_attack_family(
    top_features,
    dominant_scorer,
    score=0.0,
    protocol_error=False,
    behavior_bad=False,
    scalar_threshold=1.0517,
    raw_row=None,
    feature_names=None,
):
    """Weighted-majority + protocol-header heuristic family label (ZERO attack labels used)."""
    scorer = str(dominant_scorer or '').lower()

    # Check Suspected FP / Low-Margin Drift first only after we check concrete non-MQTT headers below
    if raw_row is not None:
        fnames = FEATURES if feature_names is None else feature_names
        idx_map = {str(n).lower(): i for i, n in enumerate(fnames)}
        p_icmp = _raw_val(raw_row, idx_map, 'protocol.icmp')
        p_udp = _raw_val(raw_row, idx_map, 'protocol.udp')
        p_tcp = _raw_val(raw_row, idx_map, 'protocol.tcp')
        s_ssh = _raw_val(raw_row, idx_map, 'service.ssh')
        s_http = _raw_val(raw_row, idx_map, 'service.http')
        s_mqtt = _raw_val(raw_row, idx_map, 'service.mqtt')
        m_pres = _raw_val(raw_row, idx_map, 'mqtt.present')
        m_conn = _raw_val(raw_row, idx_map, 'mqtt.connect')
        m_cerr = _raw_val(raw_row, idx_map, 'mqtt.connack_error')
        m_user = _raw_val(raw_row, idx_map, 'mqtt.username_length')
        m_pass = _raw_val(raw_row, idx_map, 'mqtt.password_length')
        m_inv = _raw_val(raw_row, idx_map, 'mqtt.invalid_header')
        m_trf = _raw_val(raw_row, idx_map, 'mqtt.trailing_fragment')
        f_cerr = _raw_val(raw_row, idx_map, 'flow.connack_error_count')
        f_inv = _raw_val(raw_row, idx_map, 'flow.invalid_count')
        f_syn = _raw_val(raw_row, idx_map, 'flow.syn_fraction')
        f_finrst = _raw_val(raw_row, idx_map, 'flow.finrst_fraction')
        t_syn = _raw_val(raw_row, idx_map, 'tcp.syn')
        t_ack = _raw_val(raw_row, idx_map, 'tcp.ack')
        t_rst = _raw_val(raw_row, idx_map, 'tcp.rst')
        t_plen = _raw_val(raw_row, idx_map, 'canonical.tcp.payload_len')

        # 1. Pure L3/L4 ICMP or UDP anomaly (never mislabeled as MQTT Flood)
        if p_icmp > 0.0 or p_udp > 0.0:
            return 'UDP / ICMP Flood Anomaly'

        # 2. SSH brute-force / scan
        if s_ssh > 0.0:
            return 'SSH / TCP Brute-Force & Scan Anomaly'

        # 3. Non-MQTT TCP traffic (HTTP Flood vs TCP SYN / Scan / Reset)
        if p_tcp > 0.0 and s_mqtt <= 0.0 and m_pres <= 0.0:
            if (t_syn > 0.0 and t_ack <= 0.0) or t_rst > 0.0:
                return 'TCP Scan / Connection Reset Anomaly'
            if s_http > 0.0:
                # Edge TCP SYN flood uses HTTP port 80 with SYN+payload/RST bursts; distinguish via SYN+RST ratio
                if (t_syn > 0.0 and t_plen > 0.0) or f_finrst >= 0.25:
                    return 'TCP Scan / Connection Reset Anomaly'
                return 'HTTP / Application Flood Anomaly'
            if t_plen <= 0.0 or f_syn >= 0.30 or f_finrst >= 0.30:
                return 'TCP Scan / Connection Reset Anomaly'

        f_pub = _raw_val(raw_row, idx_map, 'flow.mqtt_publish_count')

        # 4. MQTT Auth / Brute-force: strictly per-packet failed CONNACK on low-publish flows
        #    (on high-rate MQTT publish/Malaria DoS floods, CONNACK refusals are broker overload side effects)
        if (s_mqtt > 0.0 or m_pres > 0.0) and m_cerr > 0.0 and not behavior_bad and f_pub < 10.0:
            return 'MQTT Auth / Brute-Force Anomaly'

        # 5. MQTT Malformed: untruncated per-packet invalid MQTT header on non-flood flows
        if (s_mqtt > 0.0 or m_pres > 0.0) and m_inv > 0.0 and m_trf <= 0.0 and not behavior_bad and f_pub < 10.0:
            return 'MQTT Malformed / Protocol Anomaly'

    votes = {}
    for item in (top_features or ()):
        fname = item.get('feature', '')
        weight = float(item.get('count', item.get('pct', 1.0)))
        if weight <= 0.0:
            continue
        bucket = _feature_bucket(fname, scorer, score, behavior_bad=behavior_bad)
        votes[bucket] = votes.get(bucket, 0.0) + weight

    auth_or_ssh_weight = (
        votes.get('MQTT Auth / Brute-Force Anomaly', 0.0)
        + votes.get('SSH / TCP Brute-Force & Scan Anomaly', 0.0)
    )
    dominant_non_unclassified = max(
        ((k, v) for k, v in votes.items() if k != 'Unclassified Anomaly Pattern'),
        key=lambda kv: (kv[1], kv[0]),
        default=None,
    )

    if protocol_error and (
        dominant_non_unclassified is None
        or auth_or_ssh_weight < dominant_non_unclassified[1]
    ):
        # Add protocol violation evidence without unconditionally overriding dominant auth/SSH signals.
        if dominant_non_unclassified is None or dominant_non_unclassified[0] not in (
            'MQTT Auth / Brute-Force Anomaly',
            'SSH / TCP Brute-Force & Scan Anomaly',
        ):
            votes['MQTT Malformed / Protocol Anomaly'] = (
                votes.get('MQTT Malformed / Protocol Anomaly', 0.0) + 60.0
            )

    if votes:
        chosen = max(
            votes.items(),
            key=lambda kv: (kv[0] != 'Unclassified Anomaly Pattern', kv[1], kv[0]),
        )[0]
    elif behavior_bad or scorer == 'mqtt_behavior_context':
        chosen = 'MQTT Session / Behavior Flood'
    elif protocol_error:
        chosen = 'MQTT Malformed / Protocol Anomaly'
    else:
        chosen = 'Unclassified Anomaly Pattern'

    if (
        not protocol_error
        and not behavior_bad
        and scorer in (
            'physical_reference',
            'r5_reference',
            'target_reference',
            'media_target',
            'eefp_exit1_attack',
            'eefp_exit2_attack',
        )
        and 0.0 < float(score) < 1.35 * float(scalar_threshold)
        and chosen in (
            'Packet-Size / Domain-Shift Anomaly',
            'Packet-Size / Payload Anomaly',
            'Flow Burst / Timing Anomaly',
            'Unclassified Anomaly Pattern',
        )
    ):
        return 'Suspected False Positive / Low-Margin Drift'
    return chosen


class FeatureExplainer:
    """Zero-cost per-feature anomaly attribution using cached reconstruction MSE or Exit-1 input z-scores."""

    def __init__(self, feature_names=None, top_k=3):
        self.feature_names = list(FEATURES if feature_names is None else feature_names)
        self.top_k = max(1, int(top_k))

    def explain_packet(
        self,
        raw_row,
        x_norm_row,
        sq_err_row,
        scorer,
        protocol_error=False,
        behavior_bad=False,
        top_k=None,
        score=0.0,
        scalar_threshold=1.0517,
    ):
        k = self.top_k if top_k is None else max(1, int(top_k))
        if sq_err_row is not None:
            mode = 'reconstruction_mse'
            contrib = np.maximum(np.asarray(sq_err_row, dtype=np.float64), 0.0)
        else:
            mode = 'exit1_input_zscore'
            x_arr = np.asarray(x_norm_row, dtype=np.float64)
            contrib = np.maximum(x_arr * x_arr, 0.0)

        contrib = np.nan_to_num(contrib, nan=0.0, posinf=0.0, neginf=0.0)
        total = float(contrib.sum())
        order = np.argsort(contrib, kind='stable')[::-1][:k]

        top_features = []
        for idx in order:
            idx_i = int(idx)
            val_c = float(contrib[idx_i])
            pct = (100.0 * val_c / total) if total > 1e-12 else 0.0
            top_features.append({
                'feature': self.feature_names[idx_i],
                'pct': round(pct, 2),
                'raw_value': round(float(raw_row[idx_i]), 4),
                'contribution': round(val_c, 4),
            })

        alert_tags = []
        if protocol_error:
            alert_tags.append('protocol_error')
        if behavior_bad:
            alert_tags.append('mqtt_behavior')
        if scorer:
            alert_tags.append(str(scorer))

        parts = [f"{item['feature']} ({item['pct']:.1f}%)" for item in top_features]
        summary = f"[{mode}] " + ", ".join(parts)
        suggested_family = infer_attack_family(
            top_features,
            scorer,
            score=score,
            protocol_error=protocol_error,
            behavior_bad=behavior_bad,
            scalar_threshold=scalar_threshold,
            raw_row=raw_row,
            feature_names=self.feature_names,
        )
        return {
            'attribution_mode': mode,
            'suggested_family': suggested_family,
            'alert_tags': alert_tags,
            'top_features': top_features,
            'summary': summary,
        }


class OnlineLatentClusterer:
    """Streaming cosine-similarity clusterer on centered VAE latent vectors (mu - latent_center)."""

    def __init__(self, latent_center, sim_threshold=0.78, max_clusters=32, merge_threshold=None, merge_interval=2000):
        self.latent_center = np.asarray(latent_center, dtype=np.float64).copy()
        self.sim_threshold = float(sim_threshold)
        self.max_clusters = max(1, int(max_clusters))
        self.merge_threshold = (
            max(0.86, min(0.95, self.sim_threshold + 0.06))
            if merge_threshold is None
            else float(merge_threshold)
        )
        self.merge_interval = int(merge_interval)
        self.clusters = []
        self.total_clustered = 0
        self.next_cluster_num = 1
        self.merged_pairs_count = 0
        self.overflow = self._new_overflow()

    @staticmethod
    def _new_overflow():
        return {
            'count': 0,
            'first_packet': None,
            'last_packet': None,
            'first_window': None,
            'last_window': None,
            'score_sum': 0.0,
            'scorer_counts': {},
            'feature_counts': {},
        }

    def _merge_two(self, idx_keep, idx_drop):
        ci = self.clusters[idx_keep]
        cj = self.clusters[idx_drop]
        ci['sum_vec'] += cj['sum_vec']
        c_norm = float(np.linalg.norm(ci['sum_vec']))
        ci['centroid'] = ci['sum_vec'] / (c_norm + 1e-12)
        ci['count'] += cj['count']
        ci['first_packet'] = min(ci['first_packet'], cj['first_packet'])
        ci['last_packet'] = max(ci['last_packet'], cj['last_packet'])
        ci['first_window'] = min(ci['first_window'], cj['first_window'])
        ci['last_window'] = max(ci['last_window'], cj['last_window'])
        ci['score_sum'] += cj['score_sum']
        for k, v in cj['scorer_counts'].items():
            ci['scorer_counts'][k] = ci['scorer_counts'].get(k, 0) + v
        for k, v in cj['feature_counts'].items():
            ci['feature_counts'][k] = ci['feature_counts'].get(k, 0) + v
        del self.clusters[idx_drop]
        self.merged_pairs_count += 1

    def consolidate(self, max_merges=None):
        """Deterministically merge redundant clusters whose centroid cosine similarity >= merge_threshold."""
        merges = 0
        while len(self.clusters) >= 2:
            if max_merges is not None and merges >= max_merges:
                break
            centroids = np.stack([c['centroid'] for c in self.clusters], axis=0)
            sim_mat = centroids @ centroids.T
            np.fill_diagonal(sim_mat, -2.0)
            flat_idx = int(np.argmax(sim_mat))
            bi, bj = divmod(flat_idx, len(self.clusters))
            if float(sim_mat[bi, bj]) < self.merge_threshold:
                break
            if bi > bj:
                bi, bj = bj, bi
            self._merge_two(bi, bj)
            merges += 1
        return merges

    def _create_cluster(self, u, pkt_i, win_i, scr_f, scorer_s, feat_s):
        cid = f"ANC_{self.next_cluster_num:03d}"
        self.next_cluster_num += 1
        c = {
            'cluster_id': cid,
            'sum_vec': u.copy(),
            'centroid': u.copy(),
            'count': 1,
            'first_packet': pkt_i,
            'last_packet': pkt_i,
            'first_window': win_i,
            'last_window': win_i,
            'score_sum': scr_f,
            'scorer_counts': {scorer_s: 1},
            'feature_counts': {feat_s: 1},
        }
        self.clusters.append(c)
        return c

    def _record_overflow(self, pkt_i, win_i, scr_f, scorer_s, feat_s):
        ov = self.overflow
        ov['count'] += 1
        ov['first_packet'] = pkt_i if ov['first_packet'] is None else min(ov['first_packet'], pkt_i)
        ov['last_packet'] = pkt_i if ov['last_packet'] is None else max(ov['last_packet'], pkt_i)
        ov['first_window'] = win_i if ov['first_window'] is None else min(ov['first_window'], win_i)
        ov['last_window'] = win_i if ov['last_window'] is None else max(ov['last_window'], win_i)
        ov['score_sum'] += scr_f
        ov['scorer_counts'][scorer_s] = ov['scorer_counts'].get(scorer_s, 0) + 1
        ov['feature_counts'][feat_s] = ov['feature_counts'].get(feat_s, 0) + 1

    def assign(self, mu_vec, packet_id, window, score, scorer, top_feature_name):
        centered = np.asarray(mu_vec, dtype=np.float64) - self.latent_center
        norm = float(np.linalg.norm(centered))
        u = centered / (norm + 1e-12)

        best_idx = -1
        best_sim = -1.0
        if self.clusters:
            sims = [float(np.dot(c['centroid'], u)) for c in self.clusters]
            best_idx = int(np.argmax(sims))
            best_sim = sims[best_idx]

        pkt_i = int(packet_id)
        win_i = int(window)
        scr_f = float(score)
        scorer_s = str(scorer or 'unknown')
        feat_s = str(top_feature_name or 'unknown')

        is_overflow = False
        if self.clusters and best_sim >= self.sim_threshold:
            c = self.clusters[best_idx]
            c['sum_vec'] += u
            c_norm = float(np.linalg.norm(c['sum_vec']))
            c['centroid'] = c['sum_vec'] / (c_norm + 1e-12)
            c['count'] += 1
            c['last_packet'] = pkt_i
            c['last_window'] = win_i
            c['score_sum'] += scr_f
            c['scorer_counts'][scorer_s] = c['scorer_counts'].get(scorer_s, 0) + 1
            c['feature_counts'][feat_s] = c['feature_counts'].get(feat_s, 0) + 1
            out_cid = c['cluster_id']
            is_new = False
            sim_out = best_sim
        elif len(self.clusters) < self.max_clusters:
            c = self._create_cluster(u, pkt_i, win_i, scr_f, scorer_s, feat_s)
            out_cid = c['cluster_id']
            is_new = True
            sim_out = 1.0
        else:
            # Try freeing one slot by merging redundant high-similarity clusters first.
            self.consolidate(max_merges=1)
            if len(self.clusters) < self.max_clusters:
                c = self._create_cluster(u, pkt_i, win_i, scr_f, scorer_s, feat_s)
                out_cid = c['cluster_id']
                is_new = True
                sim_out = 1.0
            else:
                # Never force-assign dissimilar packets into an unrelated cluster.
                self._record_overflow(pkt_i, win_i, scr_f, scorer_s, feat_s)
                out_cid = 'ANC_OVERFLOW'
                is_new = False
                is_overflow = True
                sim_out = best_sim

        self.total_clustered += 1
        if self.merge_interval > 0 and self.total_clustered % self.merge_interval == 0:
            self.consolidate()

        return {
            'cluster_id': out_cid,
            'cluster_similarity': round(float(sim_out), 4),
            'is_new_cluster': is_new,
            'is_overflow': is_overflow,
        }

    @staticmethod
    def _summarize_bucket(cid, bucket):
        cnt = max(1, int(bucket['count']))
        dom_scorer = max(bucket['scorer_counts'].items(), key=lambda kv: (kv[1], kv[0]))[0]
        sorted_feats = sorted(bucket['feature_counts'].items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        top_feats = [{'feature': k, 'count': int(v)} for k, v in sorted_feats]
        sig = " + ".join(k for k, _ in sorted_feats[:2])
        mean_scr = round(float(bucket['score_sum']) / cnt, 4)
        return {
            'cluster_id': cid,
            'count': int(bucket['count']),
            'first_packet': int(bucket['first_packet']),
            'last_packet': int(bucket['last_packet']),
            'first_window': int(bucket['first_window']),
            'last_window': int(bucket['last_window']),
            'mean_score': mean_scr,
            'dominant_scorer': dom_scorer,
            'suggested_family': infer_attack_family(top_feats, dom_scorer, score=mean_scr),
            'top_features': top_feats,
            'signature': sig,
        }

    def summary(self):
        out_clusters = [self._summarize_bucket(c['cluster_id'], c) for c in self.clusters]
        ov_count = int(self.overflow['count'])
        ov_sum = self._summarize_bucket('ANC_OVERFLOW', self.overflow) if ov_count > 0 else None
        return {
            'enabled': True,
            'sim_threshold': self.sim_threshold,
            'merge_threshold': self.merge_threshold,
            'max_clusters': self.max_clusters,
            'total_attack_packets_clustered': int(self.total_clustered),
            'num_clusters': len(out_clusters),
            'merged_pairs_count': int(self.merged_pairs_count),
            'overflow_packets': ov_count,
            'overflow_summary': ov_sum,
            'clusters': out_clusters,
        }
