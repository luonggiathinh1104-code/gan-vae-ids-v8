"""Build a deterministic, schema-checked packet benchmark from original PCAPs.

Labels inherit capture-level dataset labels; background packets inside attack
captures are not individually verified malicious. No addresses, checksums,
absolute timestamps, stream/packet identifiers or ephemeral port numbers enter X.
"""
import concurrent.futures
import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import dpkt
import numpy as np

ROOT = Path('v5_clean_verified')
LOCAL_FILES = {}
SERVICE_PORTS = {'http': {80, 8000, 8080}, 'tls': {443}, 'mqtt': {1883, 8883},
                 'modbus': {502}, 'ssh': {22}, 'telnet': {23}, 'dns': {53},
                 'mdns': {5353}, 'ssdp': {1900}, 'ntp': {123}}
FEATURES = ['frame.len', 'ip.len', 'ip.fragmented', 'protocol.ipv4', 'protocol.ipv6',
            'protocol.arp', 'protocol.tcp', 'protocol.udp', 'protocol.icmp', 'protocol.other',
            'arp.opcode', 'arp.hw_size', 'tcp.payload_len', 'tcp.window',
            'tcp.fin', 'tcp.syn', 'tcp.rst', 'tcp.psh', 'tcp.ack', 'tcp.urg',
            'udp.payload_len', 'udp.zero_port', 'icmp.type', 'icmp.code'] + [
                'service.' + name for name in SERVICE_PORTS]
BASE = 'https://www.kaggle.com/api/v1/datasets/download/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot/'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def packet_features(buf):
    x = np.zeros(len(FEATURES), dtype=np.float32)
    eth = dpkt.ethernet.Ethernet(buf)
    x[0] = len(buf)
    transport = None
    ports = set()
    if isinstance(eth.data, dpkt.arp.ARP):
        x[5], x[10], x[11] = 1, eth.data.op, eth.data.hln
    elif isinstance(eth.data, (dpkt.ip.IP, dpkt.ip6.IP6)):
        ip = eth.data
        is_v4 = isinstance(ip, dpkt.ip.IP)
        x[3 if is_v4 else 4] = 1
        x[1] = ip.len if is_v4 else ip.plen + 40
        x[2] = bool(ip.offset or ip.mf) if is_v4 else 0
        transport = ip.data
        proto = ip.p if is_v4 else getattr(ip, 'p', ip.nxt)
        if isinstance(transport, dpkt.tcp.TCP):
            x[6] = 1
            x[12], x[13] = len(transport.data), transport.win
            for i, bit in enumerate([dpkt.tcp.TH_FIN, dpkt.tcp.TH_SYN, dpkt.tcp.TH_RST,
                                      dpkt.tcp.TH_PUSH, dpkt.tcp.TH_ACK, dpkt.tcp.TH_URG]):
                x[14 + i] = bool(transport.flags & bit)
            ports = {transport.sport, transport.dport}
        elif isinstance(transport, dpkt.udp.UDP):
            x[7] = 1
            x[20] = len(transport.data)
            x[21] = transport.sport == 0 or transport.dport == 0
            ports = {transport.sport, transport.dport}
        elif isinstance(transport, (dpkt.icmp.ICMP, dpkt.icmp6.ICMP6)):
            x[8], x[22], x[23] = 1, transport.type, transport.code
        elif proto in [6, 17, 1, 58]:
            # Fragment/nondecoded transport: protocol is still known; do not
            # fabricate transport fields or interpret bytes as another protocol.
            x[6 if proto == 6 else 7 if proto == 17 else 8] = 1
        else:
            x[9] = 1
    else:
        x[9] = 1
    for i, values in enumerate(SERVICE_PORTS.values()):
        x[24 + i] = bool(ports & values)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Invalid features')
    return x


def fetch(item):
    capture_id, source, size, label, family = item
    known = {'MITM (ARP spoofing + DNS) Attack': 'MITM', 'DDoS UDP Flood Attacks': 'DDoS_UDP',
             'DDoS ICMP Flood Attacks': 'DDoS_ICMP', 'Heart_Rate': 'Heart_Rate'}
    previous = Path('v4_repair/source_audit') / (known.get(Path(source).stem, '__none__') + '.pcap')
    local = LOCAL_FILES.get(Path(source).name.lower(), [])
    if local:
        matching = [p for p in local if p.stat().st_size == size]
        if len(matching) != 1:
            raise ValueError(f'Ambiguous or size-mismatched local source: {source}')
        return (*item, str(matching[0]))
    cached = Path('v5_clean_data/pcaps') / f'{capture_id:02d}.pcap'
    if cached.exists() and cached.stat().st_size == size:
        return (*item, str(cached))
    target = previous if previous.exists() else ROOT / 'pcaps' / f'{capture_id:02d}.pcap'
    if target.exists() and target.stat().st_size == size:
        return (*item, str(target))
    print('Downloading capture', capture_id, family, flush=True)
    temp = ROOT / 'pcaps' / f'{capture_id:02d}.download'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(source, safe=''), timeout=60) as r, temp.open('wb') as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            break
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            print('Retrying source', capture_id, 'attempt', attempt + 2, flush=True)
    if zipfile.is_zipfile(temp):
        with zipfile.ZipFile(temp) as z:
            entries = [i for i in z.infolist() if i.filename.lower().endswith('.pcap')]
            if len(entries) != 1:
                raise ValueError('Ambiguous PCAP archive')
            with z.open(entries[0]) as src, target.open('wb') as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
        temp.unlink()
    else:
        temp.replace(target)
    if target.stat().st_size != size:
        raise ValueError('PCAP byte size mismatch')
    return (*item, str(target))


def extract(item):
    capture_id, source, size, label, family, path = item
    out = ROOT / 'captures' / f'{capture_id:02d}.npz'
    meta_path = out.with_suffix('.json')
    if out.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding='utf-8'))
    count, first, last = 0, float('inf'), float('-inf')
    with open(path, 'rb') as f:
        reader = dpkt.pcap.Reader(f)
        if reader.datalink() != dpkt.pcap.DLT_EN10MB:
            raise ValueError('Unsupported datalink')
        for t, buf in reader:
            count += 1
            first, last = min(first, float(t)), max(last, float(t))
    # Uniform sampling within each capture. Sampling cap and seed are fixed
    # before fitting/scoring; retain chronological order of selected packets.
    rng = np.random.default_rng(20261027 + capture_id)
    selected = np.sort(rng.choice(count, min(50000, count), replace=False))
    x, kept, timestamps, errors = [], [], [], 0
    j = 0
    with open(path, 'rb') as f:
        for index, (t, buf) in enumerate(dpkt.pcap.Reader(f)):
            if j == len(selected):
                break
            if index != selected[j]:
                continue
            j += 1
            try:
                values = packet_features(buf)
            except (dpkt.dpkt.UnpackError, ValueError, OSError):
                errors += 1
                continue
            x.append(values)
            kept.append(index)
            timestamps.append(float(t))
    x = np.asarray(x, dtype=np.float32)
    np.savez_compressed(out, X=x, packet_index=np.asarray(kept), epoch_time=np.asarray(timestamps))
    meta = {'capture_id': capture_id, 'source': source, 'path': path, 'family': family, 'label': label,
            'source_bytes': size, 'pcap_sha256': sha(Path(path)), 'total_packets': count,
            'sampled_packets': len(selected), 'retained_packets': len(x), 'parse_errors': errors,
            'first_epoch_time': first, 'last_epoch_time': last,
            'schema': 'pcap-basic-v1', 'features': FEATURES}
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('EXTRACTED', capture_id, family, len(x), '/', count, 'errors', errors, flush=True)
    return meta


def main():
    global ROOT, LOCAL_FILES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pcap-root', type=Path)
    p.add_argument('--out', type=Path, default=ROOT)
    args = p.parse_args()
    ROOT = args.out
    if args.pcap_root:
        if not args.pcap_root.is_dir():
            raise ValueError('PCAP root is not a directory')
        for path in args.pcap_root.rglob('*.pcap'):
            LOCAL_FILES.setdefault(path.name.lower(), []).append(path)
    for directory in [ROOT, ROOT / 'pcaps', ROOT / 'captures']:
        directory.mkdir(exist_ok=True)
    files = json.loads(Path('v4_verification/source_audit/kaggle_files.json').read_text(encoding='utf-8'))
    files = sorted([f for f in files if f['name'].lower().endswith('.pcap')], key=lambda f: f['name'])
    items = []
    for i, f in enumerate(files):
        attack = '/Attack traffic/' in f['name']
        family = Path(f['name']).stem if attack else Path(f['name']).parent.name
        items.append((i, f['name'], f['bytes'], int(attack), family))
    protocol = {'schema': 'pcap-basic-v1', 'features': FEATURES, 'sample_cap_per_capture': 50000,
                'sampling_seed': 20261027, 'extractor_sha256': sha(Path(__file__)),
                'label_policy': 'Capture-level inherited labels; not packet-level adjudication',
                'excluded': ['addresses', 'absolute time', 'checksums', 'packet/stream IDs', 'ephemeral port numbers'],
                'capture_count': len(items)}
    p = ROOT / 'locked_schema.json'
    if p.exists() and json.loads(p.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Extractor/schema changed after locking')
    p.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        downloads = list(executor.map(fetch, items))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        reports = list(executor.map(extract, downloads))
    (ROOT / 'manifest.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    print('COMPLETE:', len(reports), 'captures;', sum(r['retained_packets'] for r in reports), 'sampled packets', flush=True)


if __name__ == '__main__':
    main()
