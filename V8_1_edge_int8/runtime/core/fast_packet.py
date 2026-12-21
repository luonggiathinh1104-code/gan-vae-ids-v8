"""Single-pass struct-based packet parser with 100% dpkt-equivalent semantics.

Replaces 7 redundant dpkt.ethernet.Ethernet() unpacks per packet with one cached
struct.unpack_from pass for standard IPv4 TCP/UDP frames, falling back to dpkt
for ARP, ICMP, IPv6, VLAN, fragmented, or malformed packets.
"""
from functools import lru_cache
import hashlib
import struct
import dpkt
import numpy as np

from runtime.core.features import APP, BASIC, mqtt_structure
from runtime.vendor.edge_clean_pcap_data import packet_features

_ZERO_APP = np.zeros(len(APP), dtype=np.float32)
_ZERO_APP.setflags(write=False)

_PORT_TO_COL = {
    80: 24, 8000: 24, 8080: 24,
    443: 25,
    1883: 26, 8883: 26,
    502: 27,
    22: 28,
    23: 29,
    53: 30,
    5353: 31,
    1900: 32,
    123: 33,
}

_FLOW_KEY_CACHE = {}
_GROUP_KEY_CACHE = {}
_KEY_CACHE_CAP = 16384
_TCP_HDR_STRUCT = struct.Struct('!HHIIHH')
_UDP_HDR_STRUCT = struct.Struct('!HHH')

_LAST_BUF_OBJ = None
_LAST_LINK = -1
_LAST_PARSED = None


def _get_flow_key(proto_name: str, ep0, ep1):
    ck = (proto_name, ep0, ep1)
    hit = _FLOW_KEY_CACHE.get(ck)
    if hit is not None:
        return hit
    key_b = hashlib.blake2b(repr((proto_name, [ep0, ep1])).encode(), digest_size=16).digest()
    val = (key_b, key_b.hex())
    if len(_FLOW_KEY_CACHE) >= _KEY_CACHE_CAP:
        _FLOW_KEY_CACHE.clear()
    _FLOW_KEY_CACHE[ck] = val
    return val


def _get_group_key(client_ip: bytes, server_ip: bytes, server_port: int) -> str:
    ck = (client_ip, server_ip, server_port)
    hit = _GROUP_KEY_CACHE.get(ck)
    if hit is not None:
        return hit
    val = hashlib.blake2b(repr((client_ip, server_ip, server_port)).encode(), digest_size=16).digest().hex()
    if len(_GROUP_KEY_CACHE) >= _KEY_CACHE_CAP:
        _GROUP_KEY_CACHE.clear()
    _GROUP_KEY_CACHE[ck] = val
    return val


class ParsedPacket:
    __slots__ = (
        'raw', 'flow', 'direction', 'ethertype', 'proto', 'fragmented',
        'src_ip', 'dst_ip', 'sport', 'dport', 'tcp_info', 'udp_payload',
    )

    def __init__(self, raw, flow, direction, ethertype=0, proto=0, fragmented=False,
                 src_ip=None, dst_ip=None, sport=0, dport=0, tcp_info=None, udp_payload=None):
        self.raw = raw
        self.flow = flow
        self.direction = direction
        self.ethertype = ethertype
        self.proto = proto
        self.fragmented = fragmented
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.sport = sport
        self.dport = dport
        self.tcp_info = tcp_info
        self.udp_payload = udp_payload


def _fallback_dpkt(buf: bytes, link: int) -> ParsedPacket:
    if link == 113:
        cooked = dpkt.sll.SLL(buf)
        ethernet = b'\x00' * 12 + struct.pack('!H', cooked.ethtype) + buf[16:]
        ethertype = int(cooked.ethtype)
    elif link == 1:
        ethernet = buf
        ethertype = struct.unpack_from('!H', buf, 12)[0] if len(buf) >= 14 else 0
    else:
        raise ValueError('Unsupported datalink')
    basic = packet_features(ethernet)
    eth = dpkt.ethernet.Ethernet(ethernet)
    ip = eth.data
    t = getattr(ip, 'data', None)
    proto = 0
    fragmented = False
    src_ip = dst_ip = None
    sport = dport = 0
    tcp_info = None
    udp_payload = None
    if isinstance(ip, dpkt.ip.IP):
        proto = int(ip.p)
        fragmented = bool(ip.mf or ip.offset)
        src_ip = bytes(ip.src)
        dst_ip = bytes(ip.dst)
    elif isinstance(ip, dpkt.ip6.IP6):
        proto = int(getattr(ip, 'p', ip.nxt))
        src_ip = bytes(ip.src)
        dst_ip = bytes(ip.dst)
    if isinstance(t, (dpkt.tcp.TCP, dpkt.udp.UDP)):
        sport = int(t.sport)
        dport = int(t.dport)
        a = (src_ip, sport)
        b = (dst_ip, dport)
        endpoints = sorted([a, b])
        direction = int(a == endpoints[0])
        key = hashlib.blake2b(repr((type(t).__name__, endpoints)).encode(), digest_size=16).digest()
        payload = bytes(t.data)
        if isinstance(t, dpkt.tcp.TCP):
            app = mqtt_structure(payload) if (sport in (1883, 8883) or dport in (1883, 8883)) else _ZERO_APP
            if not (isinstance(ip, dpkt.ip.IP) and fragmented):
                client = a if dport == 1883 else b
                server = b if dport == 1883 else a
                group = hashlib.blake2b(repr((client[0], server[0], server[1])).encode(), digest_size=16).digest()
                tcp_info = dict(
                    key=key.hex(), client_group=group.hex(), direction=direction,
                    seq=int(t.seq), flags=int(t.flags), payload=payload, sport=sport, dport=dport,
                )
        else:
            app = _ZERO_APP
            if isinstance(ip, dpkt.ip.IP) and not fragmented:
                udp_payload = payload
    else:
        key = hashlib.blake2b(ethernet[:32], digest_size=16).digest()
        direction = 0
        app = _ZERO_APP
    raw = np.empty(len(BASIC) + len(APP), dtype=np.float32)
    raw[:len(BASIC)] = basic
    raw[len(BASIC):] = app
    return ParsedPacket(
        raw=raw, flow=key, direction=direction, ethertype=ethertype, proto=proto,
        fragmented=fragmented, src_ip=src_ip, dst_ip=dst_ip, sport=sport, dport=dport,
        tcp_info=tcp_info, udp_payload=udp_payload,
    )


def parse_packet_fast(buf: bytes, link: int) -> ParsedPacket:
    global _LAST_BUF_OBJ, _LAST_LINK, _LAST_PARSED
    if type(buf) is not bytes:
        buf = bytes(buf)
    if link == _LAST_LINK and (_LAST_BUF_OBJ is buf or _LAST_BUF_OBJ == buf):
        return _LAST_PARSED
    res = _parse_packet_fast_uncached(buf, link)
    _LAST_BUF_OBJ = buf
    _LAST_LINK = link
    _LAST_PARSED = res
    return res


def _parse_packet_fast_uncached(buf: bytes, link: int) -> ParsedPacket:
    n = len(buf)
    if link == 1:
        if n < 34:
            return _fallback_dpkt(buf, link)
        ethertype = (buf[12] << 8) | buf[13]
        l3 = 14
        frame_len = n
    elif link == 113:
        if n < 36:
            return _fallback_dpkt(buf, link)
        ethertype = (buf[14] << 8) | buf[15]
        l3 = 16
        frame_len = n - 2
    else:
        raise ValueError('Unsupported datalink')

    if ethertype != 0x0800:
        return _fallback_dpkt(buf, link)
    v_ihl = buf[l3]
    if (v_ihl >> 4) != 4:
        return _fallback_dpkt(buf, link)
    ihl = (v_ihl & 0x0F) * 4
    if ihl < 20 or l3 + ihl > n:
        return _fallback_dpkt(buf, link)
    ip_len = (buf[l3 + 2] << 8) | buf[l3 + 3]
    if ip_len < ihl or l3 + ip_len > n:
        return _fallback_dpkt(buf, link)
    frag_field = (buf[l3 + 6] << 8) | buf[l3 + 7]
    if frag_field & 0x3FFF:
        return _fallback_dpkt(buf, link)
    proto = buf[l3 + 9]
    if proto != 6 and proto != 17:
        return _fallback_dpkt(buf, link)

    ip_end = l3 + ip_len
    l4 = l3 + ihl
    src_ip = buf[l3 + 12 : l3 + 16]
    dst_ip = buf[l3 + 16 : l3 + 20]

    raw = np.zeros(56, dtype=np.float32)
    raw[0] = frame_len
    raw[1] = ip_len
    raw[3] = 1.0

    if proto == 6:
        if l4 + 20 > ip_end:
            return _fallback_dpkt(buf, link)
        sport, dport, seq, _, off_flags, win = _TCP_HDR_STRUCT.unpack_from(buf, l4)
        tcp_hlen = (off_flags >> 12) * 4
        if tcp_hlen < 20 or l4 + tcp_hlen > ip_end:
            return _fallback_dpkt(buf, link)
        flags = off_flags & 0xFF
        payload = buf[l4 + tcp_hlen : ip_end]
        raw[6] = 1.0
        raw[12] = len(payload)
        raw[13] = win
        if flags & 0x01: raw[14] = 1.0
        if flags & 0x02: raw[15] = 1.0
        if flags & 0x04: raw[16] = 1.0
        if flags & 0x08: raw[17] = 1.0
        if flags & 0x10: raw[18] = 1.0
        if flags & 0x20: raw[19] = 1.0
        c1 = _PORT_TO_COL.get(sport)
        if c1 is not None: raw[c1] = 1.0
        c2 = _PORT_TO_COL.get(dport)
        if c2 is not None: raw[c2] = 1.0

        a = (src_ip, sport)
        b = (dst_ip, dport)
        if a <= b:
            ep0, ep1 = a, b
            direction = 1
        else:
            ep0, ep1 = b, a
            direction = 0
        key_b, key_hex = _get_flow_key('TCP', ep0, ep1)
        if sport in (1883, 8883) or dport in (1883, 8883):
            if payload:
                raw[34:] = mqtt_structure(payload)
        client = a if dport == 1883 else b
        server = b if dport == 1883 else a
        group_hex = _get_group_key(client[0], server[0], server[1])
        tcp_info = dict(
            key=key_hex, client_group=group_hex, direction=direction,
            seq=seq, flags=flags, payload=payload, sport=sport, dport=dport,
        )
        return ParsedPacket(
            raw=raw, flow=key_b, direction=direction, ethertype=0x0800, proto=6,
            fragmented=False, src_ip=src_ip, dst_ip=dst_ip, sport=sport, dport=dport,
            tcp_info=tcp_info, udp_payload=None,
        )

    if l4 + 8 > ip_end:
        return _fallback_dpkt(buf, link)
    sport, dport, ulen = _UDP_HDR_STRUCT.unpack_from(buf, l4)
    if ulen < 8 or l4 + ulen > ip_end:
        return _fallback_dpkt(buf, link)
    payload = buf[l4 + 8 : l4 + ulen]
    raw[7] = 1.0
    raw[20] = len(payload)
    if sport == 0 or dport == 0:
        raw[21] = 1.0
    c1 = _PORT_TO_COL.get(sport)
    if c1 is not None: raw[c1] = 1.0
    c2 = _PORT_TO_COL.get(dport)
    if c2 is not None: raw[c2] = 1.0

    a = (src_ip, sport)
    b = (dst_ip, dport)
    if a <= b:
        ep0, ep1 = a, b
        direction = 1
    else:
        ep0, ep1 = b, a
        direction = 0
    key_b, _ = _get_flow_key('UDP', ep0, ep1)
    return ParsedPacket(
        raw=raw, flow=key_b, direction=direction, ethertype=0x0800, proto=17,
        fragmented=False, src_ip=src_ip, dst_ip=dst_ip, sport=sport, dport=dport,
        tcp_info=None, udp_payload=payload,
    )
