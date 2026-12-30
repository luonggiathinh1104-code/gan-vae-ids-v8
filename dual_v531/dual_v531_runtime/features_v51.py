# -*- coding: utf-8 -*-
"""Dual V5.0 Pure Neutral Feature Extractor & Pure Neural Stage-1 Flow Similarity Graph:
  1. Flow-Isolated Local View (48D L2-L4 neutral features, bit-exact V4.3..V4.9 spec, 0.0 cross-flow leakage).
  2. ZERO handcrafted context statistics (NO ctx15 / ctx16 features!).
  3. ZERO MQTT parser, ZERO service port lists, ZERO protocol/attack rules!
  4. Pure Neural Stage-1 Flow Similarity Graph (compute_pure_neural_flow_graph):
     Builds similarity kernel A_gh, normalized cohort weights P_gh, and exact Kish Effective Flow Count
     F_eff(g) = 1 / sum_h P_gh^2 strictly from the frozen GAN-VAE Stage-1 16D embedding z1!
"""
import hashlib
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import dpkt
import numpy as np

RAW_L2_L4_26: List[str] = [
    "frame.len", "ip.len", "ip.header_len", "ip.fragmented",
    "protocol.ipv4", "protocol.ipv6", "protocol.arp", "protocol.tcp",
    "protocol.udp", "protocol.icmp", "protocol.other",
    "arp.opcode", "arp.hw_size", "l4.header_len", "tcp.payload_len", "udp.payload_len",
    "l4.payload_ratio", "tcp.window",
    "tcp.fin", "tcp.syn", "tcp.rst", "tcp.psh", "tcp.ack", "tcp.urg",
    "icmp.type", "icmp.code",
]

PKT_REL_5: List[str] = [
    "pkt.flow_iat_ms", "pkt.dir_is_first", "pkt.same_dir_prev_flow",
    "pkt.payload_diff_prev_flow", "pkt.is_empty_payload",
]

FLOW_STATS_17: List[str] = [
    "flow.packet_count", "flow.frame_mean", "flow.frame_std",
    "flow.payload_sum", "flow.payload_mean", "flow.payload_max", "flow.payload_std",
    "flow.syn_fraction", "flow.finrst_fraction", "flow.psh_fraction", "flow.ack_fraction",
    "flow.empty_fraction", "flow.direction_balance", "flow.dir_switch_rate",
    "flow.unique_tcp_windows", "flow.iat_mean_ms", "flow.iat_std_ms",
]

FEATURES_LOCAL_V45: List[str] = list(RAW_L2_L4_26) + list(PKT_REL_5) + list(FLOW_STATS_17)

N_RAW_V45: int = len(RAW_L2_L4_26)
N_LOCAL_FEATURES_V45: int = len(FEATURES_LOCAL_V45)
LATENT_DIM_V45: int = 48
EE1_DIM_V45: int = 16
H1_LOCAL_DIM_V45: int = 128

assert N_RAW_V45 == 26
assert N_LOCAL_FEATURES_V45 == 48

_TCP_HDR_STRUCT = struct.Struct("!HHIIHH")
_UDP_HDR_STRUCT = struct.Struct("!HHH")
_PACK_H = struct.Struct("!H").pack
_ZERO_SENDER_16 = b"\x00" * 16

_EP_CACHE: Dict[tuple, bytes] = {}
_FLOW_CACHE: Dict[tuple, bytes] = {}
_CACHE_CAP = 32768


def _anon_endpoint_digest(kind: bytes, addr: bytes, port: int = -1) -> bytes:
    ck = (kind, addr, port)
    hit = _EP_CACHE.get(ck)
    if hit is not None:
        return hit
    h = hashlib.blake2b(digest_size=16)
    h.update(kind); h.update(addr)
    if port >= 0:
        h.update(_PACK_H(port))
    d = h.digest()
    if len(_EP_CACHE) >= _CACHE_CAP:
        _EP_CACHE.clear()
    _EP_CACHE[ck] = d
    return d


def _anon_unordered_flow_key(proto_tag: bytes, src_tok: bytes, dst_tok: bytes) -> bytes:
    lo, hi = (src_tok, dst_tok) if src_tok <= dst_tok else (dst_tok, src_tok)
    ck = (proto_tag, lo, hi)
    hit = _FLOW_CACHE.get(ck)
    if hit is not None:
        return hit
    h = hashlib.blake2b(digest_size=16)
    h.update(proto_tag); h.update(lo); h.update(hi)
    d = h.digest()
    if len(_FLOW_CACHE) >= _CACHE_CAP:
        _FLOW_CACHE.clear()
    _FLOW_CACHE[ck] = d
    return d


def _fallback_dpkt_v45(buf: bytes, link: int) -> Tuple[np.ndarray, bytes, bytes]:
    if link == 113:
        cooked = dpkt.sll.SLL(buf)
        ethernet = b"\x00" * 12 + _PACK_H(cooked.ethtype) + buf[16:]
    elif link == 1:
        ethernet = buf
    else:
        raise ValueError(f"Unsupported datalink {link}")

    eth = dpkt.ethernet.Ethernet(ethernet)
    raw = np.zeros(N_RAW_V45, dtype=np.float32)
    frame_len = float(len(ethernet))
    raw[0] = frame_len
    ip = eth.data

    if isinstance(ip, dpkt.arp.ARP):
        raw[6] = 1.0; raw[11] = float(ip.op); raw[12] = float(ip.hln)
        flow_key = hashlib.blake2b(b"L2:ARP", digest_size=16).digest()
        sender_key = _ZERO_SENDER_16
    elif isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
        is_v4 = isinstance(ip, dpkt.ip.IP)
        raw[4 if is_v4 else 5] = 1.0
        if is_v4:
            ip_len = float(ip.len); ip_hlen = float(ip.hl * 4)
            raw[1] = ip_len; raw[2] = ip_hlen; raw[3] = float(bool(ip.offset or ip.mf))
            proto = int(ip.p)
        else:
            ip_len = float(ip.plen + 40); raw[1] = ip_len; raw[2] = 40.0; raw[3] = 0.0
            proto = int(getattr(ip, "p", ip.nxt))

        src_ip = bytes(ip.src); dst_ip = bytes(ip.dst); t = ip.data
        if isinstance(t, dpkt.tcp.TCP):
            raw[7] = 1.0; tcp_hlen = float(max(20, int(t.off) * 4)); plen = float(len(t.data))
            raw[13] = tcp_hlen; raw[14] = plen; raw[16] = plen / max(frame_len, 1.0); raw[17] = float(t.win)
            flags = int(t.flags)
            if flags & dpkt.tcp.TH_FIN: raw[18] = 1.0
            if flags & dpkt.tcp.TH_SYN: raw[19] = 1.0
            if flags & dpkt.tcp.TH_RST: raw[20] = 1.0
            if flags & dpkt.tcp.TH_PUSH: raw[21] = 1.0
            if flags & dpkt.tcp.TH_ACK: raw[22] = 1.0
            if flags & dpkt.tcp.TH_URG: raw[23] = 1.0
            s_tok = _anon_endpoint_digest(b"T", src_ip, int(t.sport))
            d_tok = _anon_endpoint_digest(b"T", dst_ip, int(t.dport))
            flow_key = _anon_unordered_flow_key(b"TCP", s_tok, d_tok); sender_key = s_tok
        elif isinstance(t, dpkt.udp.UDP):
            raw[8] = 1.0; plen = float(len(t.data))
            raw[13] = 8.0; raw[15] = plen; raw[16] = plen / max(frame_len, 1.0)
            s_tok = _anon_endpoint_digest(b"U", src_ip, int(t.sport))
            d_tok = _anon_endpoint_digest(b"U", dst_ip, int(t.dport))
            flow_key = _anon_unordered_flow_key(b"UDP", s_tok, d_tok); sender_key = s_tok
        elif isinstance(t, (dpkt.icmp.ICMP, dpkt.icmp6.ICMP6)):
            raw[9] = 1.0; raw[13] = 8.0; raw[24] = float(t.type); raw[25] = float(t.code)
            s_tok = _anon_endpoint_digest(b"I", src_ip, -1); d_tok = _anon_endpoint_digest(b"I", dst_ip, -1)
            flow_key = _anon_unordered_flow_key(b"ICMP", s_tok, d_tok); sender_key = s_tok
        else:
            if proto == 6: raw[7] = 1.0
            elif proto == 17: raw[8] = 1.0
            elif proto in (1, 58): raw[9] = 1.0
            else: raw[10] = 1.0
            s_tok = _anon_endpoint_digest(b"O", src_ip, -1); d_tok = _anon_endpoint_digest(b"O", dst_ip, -1)
            flow_key = _anon_unordered_flow_key(struct.pack("!B", proto & 0xFF), s_tok, d_tok); sender_key = s_tok
    else:
        raw[10] = 1.0
        flow_key = hashlib.blake2b(b"L2:" + _PACK_H(int(eth.type) & 0xFFFF), digest_size=16).digest()
        sender_key = _ZERO_SENDER_16

    if not np.isfinite(raw).all() or (raw < 0.0).any():
        raise ValueError("Invalid L2-L4 neutral features in fallback parser")
    return raw, flow_key, sender_key


def parse_packet_v45(buf: bytes, link: int) -> Tuple[np.ndarray, bytes, bytes]:
    if type(buf) is not bytes:
        buf = bytes(buf)
    n = len(buf)
    if link == 1:
        if n < 34: return _fallback_dpkt_v45(buf, link)
        ethertype = (buf[12] << 8) | buf[13]; l3 = 14; frame_len = n
    elif link == 113:
        if n < 36: return _fallback_dpkt_v45(buf, link)
        ethertype = (buf[14] << 8) | buf[15]; l3 = 16; frame_len = n - 2
    else:
        raise ValueError(f"Unsupported datalink {link}")

    if ethertype != 0x0800: return _fallback_dpkt_v45(buf, link)
    v_ihl = buf[l3]
    if (v_ihl >> 4) != 4: return _fallback_dpkt_v45(buf, link)
    ihl = (v_ihl & 0x0F) * 4
    if ihl < 20 or l3 + ihl > n: return _fallback_dpkt_v45(buf, link)
    ip_len = (buf[l3 + 2] << 8) | buf[l3 + 3]
    if ip_len < ihl or l3 + ip_len > n: return _fallback_dpkt_v45(buf, link)
    if ((buf[l3 + 6] << 8) | buf[l3 + 7]) & 0x3FFF: return _fallback_dpkt_v45(buf, link)
    proto = buf[l3 + 9]
    if proto != 6 and proto != 17: return _fallback_dpkt_v45(buf, link)

    ip_end = l3 + ip_len; l4 = l3 + ihl
    src_ip = buf[l3 + 12 : l3 + 16]; dst_ip = buf[l3 + 16 : l3 + 20]
    raw = np.zeros(N_RAW_V45, dtype=np.float32)
    fl_f = float(frame_len)
    raw[0] = fl_f; raw[1] = float(ip_len); raw[2] = float(ihl); raw[4] = 1.0

    if proto == 6:
        if l4 + 20 > ip_end: return _fallback_dpkt_v45(buf, link)
        sport, dport, _, _, off_flags, win = _TCP_HDR_STRUCT.unpack_from(buf, l4)
        tcp_hlen = (off_flags >> 12) * 4
        if tcp_hlen < 20 or l4 + tcp_hlen > ip_end: return _fallback_dpkt_v45(buf, link)
        flags = off_flags & 0xFF; plen = float(ip_end - (l4 + tcp_hlen))
        raw[7] = 1.0; raw[13] = float(tcp_hlen); raw[14] = plen
        raw[16] = plen / fl_f if fl_f > 0.0 else 0.0; raw[17] = float(win)
        if flags & 0x01: raw[18] = 1.0
        if flags & 0x02: raw[19] = 1.0
        if flags & 0x04: raw[20] = 1.0
        if flags & 0x08: raw[21] = 1.0
        if flags & 0x10: raw[22] = 1.0
        if flags & 0x20: raw[23] = 1.0
        s_tok = _anon_endpoint_digest(b"T", src_ip, sport); d_tok = _anon_endpoint_digest(b"T", dst_ip, dport)
        return raw, _anon_unordered_flow_key(b"TCP", s_tok, d_tok), s_tok

    if l4 + 8 > ip_end: return _fallback_dpkt_v45(buf, link)
    sport, dport, ulen = _UDP_HDR_STRUCT.unpack_from(buf, l4)
    if ulen < 8 or l4 + ulen > ip_end: return _fallback_dpkt_v45(buf, link)
    plen = float(ulen - 8)
    raw[8] = 1.0; raw[13] = 8.0; raw[15] = plen; raw[16] = plen / fl_f if fl_f > 0.0 else 0.0
    s_tok = _anon_endpoint_digest(b"U", src_ip, sport); d_tok = _anon_endpoint_digest(b"U", dst_ip, dport)
    return raw, _anon_unordered_flow_key(b"UDP", s_tok, d_tok), s_tok


def window_features_v45_local(
    raw_list: Sequence[np.ndarray],
    flow_list: Sequence[bytes],
    sender_list: Sequence[bytes],
    ts_list: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(raw_list, dtype=np.float32)
    n_tot = int(raw.shape[0])
    if n_tot == 0:
        return (
            np.empty((0, N_LOCAL_FEATURES_V45), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    if raw.ndim != 2 or raw.shape[1] != N_RAW_V45:
        raise ValueError(f"Expected raw shape (N, {N_RAW_V45}), got {raw.shape}")
    ts_arr = np.asarray(ts_list, dtype=np.float64)
    if ts_arr.shape != (n_tot,) or not np.isfinite(ts_arr).all():
        raise ValueError("Invalid raw packet timestamp array in window_features_v45_local")

    out_loc = np.zeros((n_tot, N_LOCAL_FEATURES_V45), dtype=np.float32)
    out_loc[:, :N_RAW_V45] = raw
    payload = (raw[:, 14] + raw[:, 15]).astype(np.float64)
    frames = raw[:, 0].astype(np.float64)
    out_loc[:, 30] = (payload == 0.0).astype(np.float32)

    groups: Dict[bytes, List[int]] = {}
    for i, k in enumerate(flow_list):
        kb = k if type(k) is bytes else bytes(k)
        g = groups.get(kb)
        if g is None: groups[kb] = [i]
        else: g.append(i)

    win_flow_id = np.empty(n_tot, dtype=np.int32)
    t_ref = float(np.min(ts_arr))
    flow_mono_ts = np.zeros(n_tot, dtype=np.float64)

    for gid, ids in enumerate(groups.values()):
        k_cnt = len(ids)
        if k_cnt == 1:
            i0 = ids[0]; win_flow_id[i0] = gid; flow_mono_ts[i0] = float(ts_arr[i0]) - t_ref
            r0 = raw[i0]; pl0 = float(payload[i0]); fr0 = float(frames[i0])
            fin0 = float(r0[18]); rst0 = float(r0[20])
            out_loc[i0, 26] = 0.0; out_loc[i0, 27] = 1.0; out_loc[i0, 28] = 0.0; out_loc[i0, 29] = 0.0
            out_loc[i0, 31:48] = (
                1.0, fr0, 0.0, pl0, pl0, pl0, 0.0,
                float(r0[19]), fin0 if fin0 >= rst0 else rst0,
                float(r0[21]), float(r0[22]), 1.0 if pl0 == 0.0 else 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            )
            continue

        idx = np.asarray(ids, dtype=np.int64); win_flow_id[idx] = gid
        r = raw[idx]; pl = payload[idx]; fr = frames[idx]; t_fl = ts_arr[idx]
        first_sender = sender_list[ids[0]]
        dirs = np.empty(k_cnt, dtype=np.float64); same_prev = np.zeros(k_cnt, dtype=np.float64)
        prev_s = first_sender; switches = 0
        for pos_i, pkt_i in enumerate(ids):
            cur_s = sender_list[pkt_i]
            dirs[pos_i] = 1.0 if cur_s == first_sender else 0.0
            if pos_i > 0:
                if cur_s == prev_s: same_prev[pos_i] = 1.0
                else: switches += 1
            prev_s = cur_s

        fl_iats = np.zeros(k_cnt, dtype=np.float64); flow_wm = float(t_fl[0])
        flow_mono_ts[ids[0]] = flow_wm - t_ref
        for pos_i in range(1, k_cnt):
            t_cur = float(t_fl[pos_i])
            if t_cur >= flow_wm:
                fl_iats[pos_i] = (t_cur - flow_wm) * 1000.0; flow_wm = t_cur
            else:
                fl_iats[pos_i] = 0.0
            flow_mono_ts[ids[pos_i]] = flow_wm - t_ref

        pl_diff = np.zeros(k_cnt, dtype=np.float64); pl_diff[1:] = np.abs(pl[1:] - pl[:-1])
        out_loc[idx, 26] = fl_iats.astype(np.float32); out_loc[idx, 27] = dirs.astype(np.float32)
        out_loc[idx, 28] = same_prev.astype(np.float32); out_loc[idx, 29] = pl_diff.astype(np.float32)

        p_first = float(dirs.mean()); dir_bal = min(p_first, 1.0 - p_first) * 2.0
        switch_rate = float(switches) / float(k_cnt - 1)
        iat_sub = fl_iats[1:]; iat_mean = float(iat_sub.mean())
        iat_std = float(iat_sub.std()) if iat_sub.size > 1 else 0.0

        out_loc[idx, 31:48] = (
            float(k_cnt), float(fr.mean()), float(fr.std()),
            float(pl.sum()), float(pl.mean()), float(pl.max()), float(pl.std()),
            float(r[:, 19].mean()), float(np.maximum(r[:, 18], r[:, 20]).mean()),
            float(r[:, 21].mean()), float(r[:, 22].mean()),
            float((pl == 0.0).mean()), dir_bal, switch_rate,
            float(len(np.unique(r[:, 17]))), iat_mean, iat_std,
        )

    if not np.isfinite(out_loc).all() or (out_loc < 0.0).any():
        raise ValueError("Invalid local window features (non-finite or negative)")
    if not np.isfinite(flow_mono_ts).all():
        raise ValueError("Invalid per-flow monotonic timestamps")
    return out_loc, win_flow_id, flow_mono_ts


class SimilarityMetricV50:
    """Edge-learned flow-level similarity metric over frozen GAN-VAE Stage-1 embedding z1 (16D)."""

    def __init__(self, m_emb: np.ndarray, W_emb: np.ndarray, sigma_flow: float, lambda_disp: float = 0.0, alpha_emb: float = 0.10) -> None:
        self.m_emb = np.ascontiguousarray(m_emb, dtype=np.float64).reshape(-1).copy()
        self.W_emb = np.ascontiguousarray(W_emb, dtype=np.float64).copy()
        self.d = int(self.m_emb.shape[0])
        self.sigma_flow = max(float(sigma_flow), 1e-4)
        self.lambda_disp = max(float(lambda_disp), 0.0)
        self.alpha_emb = float(alpha_emb)
        self.inv_2_sig2 = 1.0 / (2.0 * self.sigma_flow * self.sigma_flow)
        if self.W_emb.shape != (self.d, self.d):
            raise ValueError(f"W_emb shape mismatch: {self.W_emb.shape} vs ({self.d}, {self.d})")
        if not (np.isfinite(self.m_emb).all() and np.isfinite(self.W_emb).all() and math.isfinite(self.sigma_flow)):
            raise ValueError("Non-finite parameters in SimilarityMetricV50")

    def transform(self, z1_loc: np.ndarray) -> np.ndarray:
        arr = np.asarray(z1_loc, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d:
            raise ValueError(f"Expected z1_loc shape (N, {self.d}), got {arr.shape}")
        e = (arr - self.m_emb[None, :]) @ self.W_emb.T
        if not np.isfinite(e).all():
            raise ValueError("Non-finite transformed embedding in SimilarityMetricV50")
        return e

    def flow_kernel_matrix(self, flow_means: np.ndarray, flow_disp_sqrt: np.ndarray) -> np.ndarray:
        sq = np.sum(flow_means * flow_means, axis=1)
        dist2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (flow_means @ flow_means.T))
        if self.lambda_disp > 0.0:
            dd = flow_disp_sqrt[:, None] - flow_disp_sqrt[None, :]
            dist2 = dist2 + self.lambda_disp * (dd * dd)
        A = np.exp(-dist2 * self.inv_2_sig2)
        np.fill_diagonal(A, 1.0)
        return A

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            Path(path),
            schema=np.asarray(["sim_metric_v50"]),
            m_emb=self.m_emb, W_emb=self.W_emb,
            sigma_flow=np.asarray([self.sigma_flow], dtype=np.float64),
            lambda_disp=np.asarray([self.lambda_disp], dtype=np.float64),
            alpha_emb=np.asarray([self.alpha_emb], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "SimilarityMetricV50":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                m_emb=z["m_emb"], W_emb=z["W_emb"],
                sigma_flow=float(z["sigma_flow"].reshape(-1)[0]),
                lambda_disp=float(z["lambda_disp"].reshape(-1)[0]),
                alpha_emb=float(z["alpha_emb"].reshape(-1)[0]) if "alpha_emb" in z.files else 0.10,
            )

    def to_dict(self) -> dict:
        return {
            "schema": "sim_metric_v50", "d": self.d,
            "sigma_flow": self.sigma_flow, "lambda_disp": self.lambda_disp, "alpha_emb": self.alpha_emb,
        }


def compute_pure_neural_flow_graph(
    z1_loc: np.ndarray,
    win_flow_id: np.ndarray,
    sim_metric: SimilarityMetricV50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% Pure Neural flow-similarity graph built strictly from Stage-1 GAN-VAE embedding z1 (16D).
    Returns:
      inv_g : (N,) int64 flow index in [0..G-1] for each packet
      n_g   : (G,) float64 packet count per unique flow
      P_gh  : (G, G) float64 row-normalized flow-similarity weights
      fe_g  : (G,) float64 exact Kish Effective Flow Count 1 / sum_h P_gh^2 (>= 1.0)
    """
    n_tot = int(z1_loc.shape[0])
    if n_tot == 0:
        return (
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float64), np.empty(0, dtype=np.float64),
        )
    if n_tot == 1:
        return (
            np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float64),
            np.ones((1, 1), dtype=np.float64), np.ones(1, dtype=np.float64),
        )

    fid = np.asarray(win_flow_id, dtype=np.int32).reshape(n_tot)
    e = sim_metric.transform(z1_loc)
    d_e = e.shape[1]

    _, inv_g, counts_g = np.unique(fid, return_inverse=True, return_counts=True)
    G = int(counts_g.shape[0])
    n_g = counts_g.astype(np.float64)
    inv_ng = 1.0 / n_g

    flow_e_sum = np.zeros((G, d_e), dtype=np.float64)
    np.add.at(flow_e_sum, inv_g, e)
    flow_e_mean = flow_e_sum * inv_ng[:, None]

    diff_e = e - flow_e_mean[inv_g]
    pkt_e_sq = np.sum(diff_e * diff_e, axis=1)
    flow_e_disp = np.bincount(inv_g, weights=pkt_e_sq, minlength=G) * inv_ng
    flow_disp_sqrt = np.sqrt(np.maximum(flow_e_disp, 0.0) + 1e-8)

    A = sim_metric.flow_kernel_matrix(flow_e_mean, flow_disp_sqrt)
    W_gh = A * n_g[None, :]
    M_g = np.maximum(np.sum(W_gh, axis=1), 1.0)
    P_gh = W_gh / M_g[:, None]
    fe_g = np.maximum(1.0, 1.0 / np.maximum(np.sum(P_gh * P_gh, axis=1), 1e-12))
    return inv_g.astype(np.int64), n_g, P_gh, fe_g
