# -*- coding: utf-8 -*-
"""Deterministic unit & parity verification for T7 protocol/I/O optimizations."""
import struct
import sys
import tempfile
from pathlib import Path

import dpkt
import numpy as np

EDGE_ROOT = Path(__file__).resolve().parent
if str(EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(EDGE_ROOT))

from runtime.core.features import AGG, APP, BASIC, canonicalize, window_features
from runtime.io.packet_io import open_capture
from runtime.protocol.mqtt_behavior import BehaviorScorer, _LOG1P_LUT, _log1p_f32


def check_log1p_lut():
    ref = np.log1p(np.arange(len(_LOG1P_LUT), dtype=np.int64)).astype(np.float32)
    assert np.array_equal(_LOG1P_LUT, ref), 'LOG1P_LUT is not bit-exact with np.log1p(int64).astype(float32)'
    for x in (0, 1, 2, 100, 65535, 70000, False, True):
        got = np.float32(_log1p_f32(x))
        exp = np.log1p([int(x)]).astype(np.float32)[0]
        assert got.tobytes() == exp.tobytes(), f'Mismatch for {x}: {got} vs {exp}'
    print('[PASS] _LOG1P_LUT bit-exact parity')


def _ref_window_features(raw, flow, direction):
    raw = canonicalize(raw)
    out = np.zeros((len(raw), len(BASIC) + len(APP) + len(AGG)), np.float32)
    out[:, :len(BASIC) + len(APP)] = raw
    groups = {}
    for i, k in enumerate(flow):
        groups.setdefault(bytes(k), []).append(i)
    for ids in groups.values():
        ids = np.asarray(ids)
        r = raw[ids]
        n = len(r)
        payload = r[:, 12] + r[:, 20]
        app = r[:, len(BASIC):]
        d = np.asarray(direction)[ids]
        p = float(d.mean())
        a = [
            n, payload.sum(), payload.mean(), payload.max(), payload.std(), r[:, 15].mean(),
            np.maximum(r[:, 14], r[:, 16]).mean(), (payload == 0).mean(), app[:, 4].sum(),
            app[:, 16].sum(), app[:, 1].sum(), app[:, 6].sum(), min(p, 1 - p) * 2,
            len(np.unique(r[:, 13])), app[:, 3].sum(),
        ]
        out[ids, -len(AGG):] = a
    return out


def check_window_features_parity():
    rng = np.random.default_rng(20261221)
    raw = np.abs(rng.normal(10.0, 20.0, size=(120, len(BASIC) + len(APP)))).astype(np.float32)
    raw[::5, 12] = 0.0
    raw[::5, 20] = 0.0
    # Mix singleton flows (unique keys) and multi-packet flows
    flows = [struct.pack('!I', i if i < 60 else (60 + i % 10)) for i in range(120)]
    dirs = [int(i % 2) for i in range(120)]
    got = window_features(raw, flows, dirs)
    exp = _ref_window_features(raw, flows, dirs)
    assert np.array_equal(got, exp), f'max diff={np.max(np.abs(got - exp))}'
    print('[PASS] window_features singleton fast-path bit-exact parity')


def _ref_classic_pcap(path: Path):
    with path.open('rb') as src:
        magic = src.read(4)
        src.seek(0)
        endian, divisor = {
            b'\xd4\xc3\xb2\xa1': ('<', 1e6),
            b'\xa1\xb2\xc3\xd4': ('>', 1e6),
        }[magic]
        header = src.read(24)
        link = struct.unpack_from(endian + 'I', header, 20)[0]
        size = src.seek(0, 2)
        src.seek(24)
        rows = []
        while src.tell() < size:
            h = src.read(16)
            sec, frac, cap, wire = struct.unpack(endian + 'IIII', h)
            data = src.read(cap)
            if link == 276 and len(data) >= 20:
                data = b'\x00' * 12 + data[0:2] + data[20:]
            rows.append((sec + frac / divisor, data))
        return (1 if link == 276 else link), rows


def check_bulk_pcap_reader():
    with tempfile.TemporaryDirectory(prefix='t7_pcap_') as tmp:
        td = Path(tmp)
        # 1. Classic Ethernet PCAP with varied packet lengths across buffer boundaries
        p_eth = td / 'eth.pcap'
        with p_eth.open('wb') as f:
            w = dpkt.pcap.Writer(f)
            for i in range(1500):
                payload = bytes([i & 0xFF]) * (60 + (i % 1400))
                w.writepkt(payload, ts=1700000000.0 + i * 0.001234)
            w.close()
        exp_link, exp_rows = _ref_classic_pcap(p_eth)
        with p_eth.open('rb') as f:
            got_link, it, fmt = open_capture(f)
            got_rows = list(it)
        assert fmt == 'pcap' and got_link == exp_link and len(got_rows) == len(exp_rows)
        for idx, ((t1, d1), (t2, d2)) in enumerate(zip(exp_rows, got_rows)):
            assert d1 == d2 and abs(t1 - t2) < 1e-9, f'eth mismatch at {idx}'

        # 2. Classic SLL2 (linktype=276) PCAP conversion parity
        p_sll2 = td / 'sll2.pcap'
        with p_sll2.open('wb') as f:
            f.write(struct.pack('<IHHiIII', 0xA1B2C3D4, 2, 4, 0, 0, 65535, 276))
            for i in range(250):
                sll2_hdr = b'\x08\x00' + (b'\x00' * 18)
                pkt = sll2_hdr + (b'A' * (40 + (i % 200)))
                f.write(struct.pack('<IIII', 1700000000 + i, i * 1000, len(pkt), len(pkt)))
                f.write(pkt)
        exp_l2, exp_r2 = _ref_classic_pcap(p_sll2)
        with p_sll2.open('rb') as f:
            got_l2, it2, _ = open_capture(f)
            got_r2 = list(it2)
        assert got_l2 == 1 and exp_l2 == 1 and got_r2 == exp_r2

        # 3. Exact mid-file pause/resume via tell()/seek()
        split_at = 777
        part1 = []
        with p_eth.open('rb') as f:
            _, itr, _ = open_capture(f)
            for idx, item in enumerate(itr):
                part1.append(item)
                if idx + 1 == split_at:
                    pause_off = itr.tell()
                    break
        with p_eth.open('rb') as f:
            _, itr2, _ = open_capture(f)
            itr2.seek(pause_off)
            part2 = list(itr2)
        assert len(part1) + len(part2) == len(exp_rows), 'Resume length mismatch'
        for idx, ((t1, d1), (t2, d2)) in enumerate(zip(exp_rows, part1 + part2)):
            assert d1 == d2 and abs(t1 - t2) < 1e-9, f'Resume mismatch at {idx}'

        # 4. Truncated record must raise ValueError
        p_bad = td / 'bad.pcap'
        raw_ok = p_eth.read_bytes()
        p_bad.write_bytes(raw_ok[:-10])
        raised = False
        try:
            with p_bad.open('rb') as f:
                _, itb, _ = open_capture(f)
                list(itb)
        except ValueError:
            raised = True
        assert raised, 'Truncated PCAP did not raise ValueError'
    print('[PASS] packet_io bulk buffered reader exact parity & truncation guard')


def check_behavior_scorer_cache():
    scorer = BehaviorScorer()

    class _DummyInsp:
        def __init__(self, rows):
            self.context_rows = rows

    cats = list(scorer.artifact['groups'].keys())
    rng = np.random.default_rng(7)
    rows = {}
    ids = []
    for i in range(80):
        sid = f's{i % 6}'
        cat = cats[i % len(cats)]
        vec = np.log1p(rng.integers(0, 10, size=13)).astype(np.float32)
        rows[i] = (sid, cat, vec)
        ids.append(i)
    insp = _DummyInsp(rows)

    # First pass (misses -> populates cache)
    s_fast1 = scorer.score_pending(insp, ids)
    # Second pass (100% cache hits)
    s_fast2 = scorer.score_pending(insp, ids)

    # Uncached reference
    last = {rows[pid][0]: rows[pid][2] for pid in ids}
    s_ref = np.zeros(len(ids))
    groups = {}
    for j, pid in enumerate(ids):
        r = rows[pid]
        groups.setdefault(r[1], []).append((j, last[r[0]]))
    for cat, items in groups.items():
        st = scorer.artifact['groups'][cat]
        x = np.asarray([v for _, v in items])
        z = (x - st['center']) / st['scale']
        s_ref[[j for j, _ in items]] = st['knn'].query(z, k=1, workers=1)[0] / st['cut']

    assert np.array_equal(s_fast1, s_ref), f'Cache miss mismatch: max={np.max(np.abs(s_fast1 - s_ref))}'
    assert np.array_equal(s_fast2, s_ref), f'Cache hit mismatch: max={np.max(np.abs(s_fast2 - s_ref))}'
    print('[PASS] BehaviorScorer memo cache bit-exact parity')


def main():
    check_log1p_lut()
    check_window_features_parity()
    check_bulk_pcap_reader()
    check_behavior_scorer_cache()
    print('[VERIFY T7 ALL PASS]')


if __name__ == '__main__':
    main()
