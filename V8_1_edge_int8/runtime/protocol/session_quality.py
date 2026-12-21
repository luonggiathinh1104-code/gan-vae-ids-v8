"""Causal early-session and cross-connection benign companion heads."""
from collections import OrderedDict, deque
import numpy as np
from runtime.paths import RUNTIME_DIR
from runtime.core.fast_packet import parse_packet_fast

OWN = [0, 1, 12, 13, 20, 21, 36, 37, 47, 48, 49, 50, 51, 52, 53, 54]
_OWN_TUPLE = (0, 1, 12, 13, 20, 21, 36, 37, 47, 48, 49, 50, 51, 52, 53, 54)
EARLY = [
    'prior_packets', 'age', 'gap', 'syn_seen', 'synack_seen', 'handshake_ack_seen',
    'connect_seen', 'connack_seen', 'prior_publish', 'prior_reverse_packets',
    'prior_payload_bytes', 'prior_max_payload', 'prior_invalid', 'prior_closed',
]
CHAIN = [
    'prior_starts_5s', 'prior_starts_30s', 'prior_success_30s', 'prior_closed_30s',
    'prior_failed_30s', 'mean_observed_duration', 'since_previous_start',
    'prior_active_30s', 'distinct_destinations_30s', 'distinct_service_ports_30s',
]
HISTORY = EARLY + CHAIN + ['prior_packets_1s_for_gate']


class History:
    def __init__(self):
        self.flows = OrderedDict()
        self.clients = OrderedDict()
        self.records = OrderedDict()

    def observe(self, packet, link, pid, now):
        p = parse_packet_fast(packet if type(packet) is bytes else bytes(packet), int(link))
        raw = p.raw
        if not raw[6] or not raw[26]:
            return
        key = p.flow
        direction = p.direction
        if p.dport in (1883, 8883):
            client, server, port = p.src_ip, p.dst_ip, p.dport
        else:
            client, server, port = p.dst_ip, p.src_ip, p.sport

        row = self.flows.pop(key, None)
        fresh = row is None or now - row['last'] > 30 or (raw[15] and not raw[18] and row['closed'])
        if fresh:
            row = dict(
                first=now, last=now, n=0, syn=False, synack=False, ack=False,
                connect=False, connack=False, publish=0, dirs=[0, 0], payload=0.,
                maximum=0., invalid=False, closed=False, reset=False,
                times=deque(maxlen=128), server=server, port=int(port),
            )
        client_rows = self.clients.pop(client, None)
        if client_rows is None:
            client_rows = deque(maxlen=512)
        else:
            while client_rows and now - client_rows[0]['first'] > 30:
                client_rows.popleft()

        times = row['times']
        while times and now - times[0] > 1:
            times.popleft()

        # Single-pass scan over previous client sessions
        completed_exchange = False
        failed_cnt = 0
        prev_cnt = 0
        last_prev_first = None
        for r in client_rows:
            if r is row:
                continue
            prev_cnt += 1
            last_prev_first = r['first']
            if (r['reset'] and not r['connack']) or (now - r['last'] > 10 and not r['closed'] and not r['connack']):
                failed_cnt += 1
            if not completed_exchange and r['connect'] and r['connack'] and r['publish'] > 0 and r['closed'] and not r['invalid']:
                completed_exchange = True

        eligible = (
            completed_exchange
            and not row['invalid']
            and not row['closed']
            and failed_cnt == 0
            and (row['ack'] or row['connack'])
        )

        if eligible:
            starts_5s = 0
            connack_cnt = 0
            closed_cnt = 0
            dur_sum = 0.0
            active_cnt = 0
            servers = set()
            ports = set()
            for r in client_rows:
                if r is row:
                    continue
                if now - r['first'] <= 5:
                    starts_5s += 1
                if r['connack']:
                    connack_cnt += 1
                if r['closed']:
                    closed_cnt += 1
                dur_sum += r['last'] - r['first']
                if not r['closed'] and now - r['last'] <= 10:
                    active_cnt += 1
                servers.add(r['server'])
                ports.add(r['port'])

            vec = np.empty(41, dtype=np.float32)
            # Scalar canonicalize on OWN columns (cols 0,1,12,36,51)
            can_sub = float(raw[51]) if (raw[40] == 1 and raw[37] == 1 and raw[35] == 0 and raw[55] == 0) else 0.0
            for idx, col in enumerate(_OWN_TUPLE):
                v = float(raw[col])
                if can_sub and col in (0, 1, 12, 36):
                    v = max(v - can_sub, 0.0)
                elif can_sub and col == 51:
                    v = 0.0
                vec[idx] = v

            # EARLY (14)
            vec[16] = row['n']
            vec[17] = min(30, max(0, now - row['first']))
            vec[18] = max(0, now - row['last']) if row['n'] else 0
            vec[19] = row['syn']
            vec[20] = row['synack']
            vec[21] = row['ack']
            vec[22] = row['connect']
            vec[23] = row['connack']
            vec[24] = row['publish']
            vec[25] = row['dirs'][1 - direction]
            vec[26] = row['payload']
            vec[27] = row['maximum']
            vec[28] = row['invalid']
            vec[29] = row['closed']

            # CHAIN (10)
            vec[30] = starts_5s
            vec[31] = prev_cnt
            vec[32] = connack_cnt
            vec[33] = closed_cnt
            vec[34] = failed_cnt
            vec[35] = dur_sum / prev_cnt if prev_cnt else 0.0
            vec[36] = min(30, now - last_prev_first) if prev_cnt else 30
            vec[37] = active_cnt
            vec[38] = len(servers)
            vec[39] = len(ports)
            vec[40] = len(times)

            flags = (
                (1 if raw[14] > 0 else 0)
                | (2 if raw[15] > 0 else 0)
                | (4 if raw[16] > 0 else 0)
                | (8 if raw[17] > 0 else 0)
                | (16 if raw[18] > 0 else 0)
                | (32 if raw[19] > 0 else 0)
            )
            group = flags * 2 + int(raw[12] > 0)
            self.records[pid] = (vec, group, True)
            while len(self.records) > 4000:
                self.records.popitem(last=False)

        if fresh:
            client_rows.append(row)
        row['n'] += 1
        row['last'] = now
        row['dirs'][direction] += 1
        row['payload'] += float(raw[12])
        if float(raw[12]) > row['maximum']:
            row['maximum'] = float(raw[12])
        times.append(now)
        row['syn'] |= bool(raw[15] and not raw[18])
        row['synack'] |= bool(raw[15] and raw[18])
        row['ack'] |= bool(row['synack'] and raw[18] and not raw[15])
        row['connect'] |= bool(raw[38])
        row['connack'] |= bool(raw[39] and not raw[50])
        row['publish'] += int(raw[40])
        row['invalid'] |= bool(raw[35])
        row['closed'] |= bool(raw[14] or raw[16])
        row['reset'] |= bool(raw[16])
        self.flows[key] = row
        self.clients[client] = client_rows
        while len(self.flows) > 4096:
            self.flows.popitem(last=False)
        while len(self.clients) > 2048:
            self.clients.popitem(last=False)


class SessionQuality:
    def __init__(self):
        from runtime.io.portable_io import load_portable
        self.artifact = load_portable(RUNTIME_DIR / 'artifacts' / 'session_quality.pkl')
        self.history = History()

    def observe(self, *args):
        self.history.observe(*args)

    def predict(self, ids):
        n = len(ids)
        accepted = np.zeros(n, bool)
        scores = np.full(n, np.inf)
        recs = self.history.records
        caps = self.artifact['caps']
        cap1 = caps['packet1s']
        cap5 = caps['starts5s']
        groups_art = self.artifact['groups']
        cols = self.artifact['columns']
        grouped = {}
        for j, pid in enumerate(ids):
            item = recs.get(pid)
            if item is None or not item[2]:
                continue
            vector, key, _ = item
            if vector[40] > cap1 or vector[30] > cap5:
                continue
            if key in groups_art:
                grouped.setdefault(key, ([], []))[0].append(j)
                grouped[key][1].append(vector)
        for key, (j_list, vec_list) in grouped.items():
            s = groups_art[key]
            mat = np.log1p(np.asarray(vec_list, dtype=np.float32)[:, cols])
            z = (mat - s['center']) / s['scale']
            dists = s['tree'].query(z, k=s['k'])[0]
            if dists.ndim == 2:
                sc = dists.max(axis=1) / s['cut']
            else:
                sc = dists / s['cut']
            idx = np.asarray(j_list)
            scores[idx] = sc
            accepted[idx] = sc <= 1.0
        return accepted, scores

    def finish_input(self):
        self.history = History()
