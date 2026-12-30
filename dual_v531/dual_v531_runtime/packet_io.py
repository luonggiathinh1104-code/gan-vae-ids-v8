# -*- coding: utf-8 -*-
"""Strict PCAP / PCAPNG reader with exact byte-level tell()/seek() for checkpoint/resume parity."""
import struct
import dpkt

_SLL2_LINKTYPE = 276


def _sll2_to_eth_iter(it):
    for ts, data in it:
        if len(data) >= 20:
            yield ts, b"\x00" * 12 + data[0:2] + data[20:]
        else:
            yield ts, data


class _BulkPcapReader:
    def __init__(self, src, size: int, endian: str, inv_div: float, sll2: bool, buf_size: int = 4 * 1024 * 1024):
        self._src = src
        self._size = size
        self._hdr_unpack = struct.Struct(endian + "IIII").unpack_from
        self._inv_div = inv_div
        self._sll2 = sll2
        self._buf_size = buf_size
        self._index = 0
        self._file_pos = 24
        self._chunk = b""
        self._pos = 0
        self._clen = 0

    def tell(self) -> int:
        return self._file_pos - (self._clen - self._pos)

    def seek(self, offset: int) -> None:
        self._src.seek(offset)
        self._file_pos = int(offset)
        self._chunk = b""
        self._pos = 0
        self._clen = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._file_pos >= self._size and self._pos >= self._clen:
            raise StopIteration
        avail = self._clen - self._pos
        if avail < 16:
            if self._size - self._file_pos == 0:
                raise ValueError(f"Truncated packet header at index {self._index}")
            more = self._src.read(self._buf_size)
            if not more:
                raise ValueError(f"Truncated packet header at index {self._index}")
            self._file_pos += len(more)
            self._chunk = self._chunk[self._pos:] + more if avail else more
            self._pos = 0
            self._clen = len(self._chunk)
            avail = self._clen
            if avail < 16:
                raise ValueError(f"Truncated packet header at index {self._index}")
        sec, frac, cap, wire = self._hdr_unpack(self._chunk, self._pos)
        self._pos += 16
        avail -= 16
        total_remaining = (self._clen - self._pos) + (self._size - self._file_pos)
        if cap > wire or cap > total_remaining:
            raise ValueError(f"Invalid/truncated packet record at index {self._index}; source left unchanged")
        if avail < cap:
            head = self._chunk[self._pos:] if avail else b""
            need = cap - avail
            read_len = self._buf_size if self._buf_size > need else need
            more = self._src.read(read_len)
            if len(more) < need:
                raise ValueError(f"Invalid/truncated packet record at index {self._index}; source left unchanged")
            self._file_pos += len(more)
            data = head + more[:need] if avail else more[:need]
            self._chunk = more
            self._pos = need
            self._clen = len(more)
        else:
            end_p = self._pos + cap
            data = self._chunk[self._pos:end_p]
            self._pos = end_p
        if self._sll2 and len(data) >= 20:
            data = b"\x00" * 12 + data[0:2] + data[20:]
        self._index += 1
        return sec + frac * self._inv_div, data


def open_capture(src):
    magic = src.read(4)
    src.seek(0)
    if magic == b"\x0a\x0d\x0d\x0a":
        reader = dpkt.pcapng.Reader(src)
        link = reader.datalink()
        if link == _SLL2_LINKTYPE:
            return 1, _sll2_to_eth_iter(iter(reader)), "pcapng"
        return link, iter(reader), "pcapng"
    mapping = {
        b"\xd4\xc3\xb2\xa1": ("<", 1e6),
        b"\xa1\xb2\xc3\xd4": (">", 1e6),
        b"\x4d\x3c\xb2\xa1": ("<", 1e9),
        b"\xa1\xb2\x3c\x4d": (">", 1e9),
    }
    if magic not in mapping:
        raise ValueError("PCAP/PCAPNG required; raw CSV cannot be used as model input")
    endian, divisor = mapping[magic]
    header = src.read(24)
    if len(header) != 24:
        raise ValueError("Short PCAP header")
    link = struct.unpack_from(endian + "I", header, 20)[0]
    size = src.seek(0, 2)
    src.seek(24)
    sll2 = link == _SLL2_LINKTYPE
    reader = _BulkPcapReader(src, size, endian, 1.0 / divisor, sll2)
    return (1 if sll2 else link), reader, "pcap"
