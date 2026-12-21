"""Strict PCAP reader; known single-interface PCAPNG via dpkt."""
import struct
import dpkt

def open_capture(src):
    magic=src.read(4);src.seek(0)
    if magic==b'\x0a\x0d\x0d\x0a':
        reader=dpkt.pcapng.Reader(src)
        return reader.datalink(),iter(reader),'pcapng'
    mapping={b'\xd4\xc3\xb2\xa1':('<',1e6),b'\xa1\xb2\xc3\xd4':('>',1e6),
        b'\x4d\x3c\xb2\xa1':('<',1e9),b'\xa1\xb2\x3c\x4d':('>',1e9)}
    if magic not in mapping:raise ValueError('PCAP/PCAPNG required; raw CSV cannot be used as model input')
    endian,divisor=mapping[magic];header=src.read(24)
    if len(header)!=24:raise ValueError('Short PCAP header')
    link=struct.unpack_from(endian+'I',header,20)[0];size=src.seek(0,2);src.seek(24)
    def packets():
        index=0
        while src.tell()<size:
            h=src.read(16)
            if len(h)!=16:raise ValueError(f'Truncated packet header at index{index}')
            sec,frac,cap,wire=struct.unpack(endian+'IIII',h)
            if cap>wire or cap>size-src.tell():raise ValueError(f'Invalid/truncated packet record at index{index}; source left unchanged')
            data=src.read(cap);yield sec+frac/divisor,data;index+=1
    return link,packets(),'pcap'

