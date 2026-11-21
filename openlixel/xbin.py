"""Clean-room reader for the XGRIDS Lixel ".xbin" scan container (XBAG format).

Layout (reverse engineered from scan files only, no vendor code):
    file header: 4092 bytes + u32 CRC32
        [0:4]   b"XBAG"
        [8:16]  u64 start time (us)
        [32:36] u32 length of a protobuf DeviceInfo message starting at byte 36
    then a sequence of chunks:
        u32 size, u16 type, u16 header_size, u64 ts_us, <header_size-8 bytes>,
        u32 payload_size, payload, u32 CRC32(payload)
      data chunks (header_size >= 36) carry in their header:
        u32 uncompressed_size, u32 msg_count, u64 first_ts, u64 last_ts, u32 topic_id
      payload = LZ4 block (when uncompressed_size != payload_size) holding a stream of
      length-delimited protobuf messages (field 1, wire type 2).
    chunk 0 holds the topic table (64-byte records: u32 id + name), type 255 the index.

Timestamps inside messages are in units of 0.5 us. IMU values are sint32 (zig-zag) in
units of 1e-4 (rad/s, m/s^2). Lidar points are sint32 millimetres (zig-zag).
"""
import os
import struct
import zlib

import lz4.block
import numpy as np
from numba import njit

HDR_SIZE = 4092
MAGIC = b"XBAG"


# ----------------------------------------------------------- protobuf (python) ----
def _pyvarint(b, i):
    v = 0
    s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return v, i


def pb_fields(b):
    """Generic protobuf decode -> list of (field, wire_type, value)."""
    out = []
    i = 0
    n = len(b)
    while i < n:
        try:
            tag, i = _pyvarint(b, i)
        except IndexError:
            break
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _pyvarint(b, i)
        elif wt == 1:
            v = bytes(b[i:i + 8]); i += 8
        elif wt == 2:
            ln, i = _pyvarint(b, i)
            v = bytes(b[i:i + ln]); i += ln
        elif wt == 5:
            v = bytes(b[i:i + 4]); i += 4
        else:
            break
        out.append((fn, wt, v))
    return out


def pb_dict(b):
    d = {}
    for fn, _, v in pb_fields(b):
        d.setdefault(fn, []).append(v)
    return d


def zigzag(v):
    return (v >> 1) ^ -(v & 1)


# -------------------------------------------------------------- numba kernels ----
@njit(cache=True)
def _varint(b, i):
    v = 0
    s = 0
    while True:
        c = np.int64(b[i])
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, i


@njit(cache=True)
def _split(b):
    """payload -> (start, length) of each top-level field-1 message."""
    n = len(b)
    cnt = 0
    i = 0
    while i < n:
        tag, j = _varint(b, i)
        if (tag >> 3) != 1 or (tag & 7) != 2:
            break
        ln, j = _varint(b, j)
        cnt += 1
        i = j + ln
    out = np.empty((cnt, 2), np.int64)
    i = 0
    for k in range(cnt):
        tag, j = _varint(b, i)
        ln, j = _varint(b, j)
        out[k, 0] = j
        out[k, 1] = ln
        i = j + ln
    return out


@njit(cache=True)
def _is_header(b, j, e):
    # Frame header {1: seq, 2: timestamp (>= 6 byte varint), 3: flags}. A point also
    # starts with field 1, but its field-2 (y, mm) varint is at most 3-4 bytes.
    if j >= e or b[j] != 0x08:
        return False
    _, k = _varint(b, j + 1)
    if k >= e or b[k] != 0x10:
        return False
    st = k + 1
    _, k = _varint(b, st)
    return (k - st) >= 6


@njit(cache=True)
def _parse_lidar_chunk(b, msgs, X, Y, Z, INT, LINE, TOFF, frame_ts2, frame_start):
    """Decode all /lidar messages of one chunk payload into preallocated arrays.
    Returns number of points written. frame_ts2/frame_start filled per message."""
    k = 0
    for m in range(msgs.shape[0]):
        s = msgs[m, 0]
        e = s + msgs[m, 1]
        frame_start[m] = k
        frame_ts2[m] = -1
        i = s
        while i < e:
            tag, j = _varint(b, i)
            fn = tag >> 3
            if (tag & 7) != 2 or (fn != 1 and fn != 2):
                break
            ln, j = _varint(b, j)
            pe = j + ln
            if fn == 1 and _is_header(b, j, pe):
                p = j
                while p < pe:
                    t2, p = _varint(b, p)
                    w2 = t2 & 7
                    if w2 == 0:
                        v, p = _varint(b, p)
                        if (t2 >> 3) == 2:
                            frame_ts2[m] = v
                    elif w2 == 2:
                        l2, p = _varint(b, p)
                        p += l2
                    elif w2 == 1:
                        p += 8
                    elif w2 == 5:
                        p += 4
                    else:
                        break
            else:
                x = 0; y = 0; z = 0; it = 0; ln_ = 0; t = 0
                p = j
                while p < pe:
                    t2, p = _varint(b, p)
                    if (t2 & 7) != 0:
                        break
                    v, p = _varint(b, p)
                    f2 = t2 >> 3
                    if f2 == 1:
                        x = (v >> 1) ^ -(v & 1)
                    elif f2 == 2:
                        y = (v >> 1) ^ -(v & 1)
                    elif f2 == 3:
                        z = (v >> 1) ^ -(v & 1)
                    elif f2 == 4:
                        it = v
                    elif f2 == 5:
                        ln_ = v
                    elif f2 == 6:
                        t = v
                X[k] = x; Y[k] = y; Z[k] = z
                INT[k] = it; LINE[k] = ln_; TOFF[k] = t
                k += 1
            i = pe
    return k


# ------------------------------------------------------------------ reader ----
class Chunk:
    __slots__ = ("pos", "size", "type", "hs", "ts_us", "hdr", "psize", "poff",
                 "unc_size", "msg_count", "topic_id")


class XBin:
    def __init__(self, path, verify_crc=False):
        self.path = path
        self.filesize = os.path.getsize(path)
        self.f = open(path, "rb")
        self._read_header()
        self._walk(verify_crc)
        self._read_topics()

    # ---- container
    def _read_header(self):
        f = self.f
        hdr = f.read(HDR_SIZE)
        if hdr[:4] != MAGIC:
            raise ValueError(f"{self.path}: not an XBAG/.xbin file (magic {hdr[:4]!r})")
        crc = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<I", hdr[32:36])[0]
        self.header = {
            "start_time_us": struct.unpack("<Q", hdr[8:16])[0],
            "header_crc_ok": zlib.crc32(hdr) == crc,
        }
        names = {1: "device_sn", 2: "system_version", 3: "software_version",
                 4: "mcu_version", 5: "algorithm_version", 6: "device_model",
                 7: "device_type", 8: "lidar_type", 9: "project_id", 10: "satellite_system"}
        info = {}
        for fn, vals in pb_dict(hdr[36:36 + n]).items():
            vals = [v.decode("utf-8", "replace") if isinstance(v, bytes) else v for v in vals]
            info[names.get(fn, f"field{fn}")] = vals[0] if len(vals) == 1 else vals
        self.device = info

    def _walk(self, verify_crc):
        f = self.f
        pos = HDR_SIZE + 4
        self.chunks = []
        self.crc_errors = 0
        while pos < self.filesize - 28:
            f.seek(pos)
            head = f.read(16)
            if len(head) < 16:
                break
            size, ctype, hs, ts = struct.unpack("<IHHQ", head)
            if size < 28 or pos + size > self.filesize:
                break
            c = Chunk()
            c.pos, c.size, c.type, c.hs, c.ts_us = pos, size, ctype, hs, ts
            c.hdr = f.read(hs - 8) if hs > 8 else b""
            f.seek(pos + 8 + hs)
            c.psize = struct.unpack("<I", f.read(4))[0]
            c.poff = pos + 12 + hs
            if hs >= 36:
                c.unc_size, c.msg_count, _, _, c.topic_id = struct.unpack("<IIQQI", c.hdr[:28])
            else:
                c.unc_size = struct.unpack("<I", c.hdr[:4])[0] if len(c.hdr) >= 4 else 0
                c.msg_count = None
                c.topic_id = None
            if verify_crc:
                p = f.read(c.psize)
                if zlib.crc32(p) != struct.unpack("<I", f.read(4))[0]:
                    self.crc_errors += 1
            self.chunks.append(c)
            pos += size

    def payload(self, c):
        self.f.seek(c.poff)
        p = self.f.read(c.psize)
        if c.unc_size and c.unc_size != c.psize:
            p = lz4.block.decompress(p, uncompressed_size=c.unc_size)
        return p

    def _read_topics(self):
        tbl = self.payload(self.chunks[0])
        self.topics = {}
        for k in range(0, len(tbl) - 63, 64):
            tid = struct.unpack("<I", tbl[k:k + 4])[0]
            self.topics[tid] = tbl[k + 4:k + 64].split(b"\0")[0].decode("utf-8", "replace")
        self.by_topic = {}
        for c in self.chunks:
            if c.topic_id is not None:
                self.by_topic.setdefault(c.topic_id, []).append(c)

    def topic_id(self, name):
        for k, v in self.topics.items():
            if v == name:
                return k
        return None

    def messages(self, topic):
        """Yield raw protobuf message bytes of a topic (name or id)."""
        tid = self.topic_id(topic) if isinstance(topic, str) else topic
        for c in self.by_topic.get(tid, []):
            p = self.payload(c)
            for s, ln in _split(np.frombuffer(p, np.uint8)):
                yield p[s:s + ln]

    def topic_counts(self):
        out = {}
        for tid, cs in self.by_topic.items():
            out[self.topics.get(tid, str(tid))] = sum(c.msg_count or 0 for c in cs)
        return out

    # ---- decoded streams
    def files(self, topic):
        """/config_file and /project_data: {1: header, 2: name, 3: bytes}."""
        out = {}
        for m in self.messages(topic):
            d = pb_dict(m)
            if 2 in d:
                out[d[2][0].decode("utf-8", "replace")] = d[3][0] if 3 in d else b""
        return out

    def imu_raw(self):
        """-> (t_s, gyro[N,3] rad/s, acc[N,3] m/s^2), uncalibrated."""
        rows = []
        for m in self.messages("/imu"):
            d = pb_dict(m)
            if 1 not in d:
                continue
            ts2 = pb_dict(d[1][0]).get(2, [0])[0]
            v = [zigzag(d.get(k, [0])[0]) for k in (5, 6, 7, 2, 3, 4)]
            rows.append([ts2 * 0.5e-6] + v)
        a = np.array(rows, dtype=np.float64)
        return a[:, 0], a[:, 1:4] * 1e-4, a[:, 4:7] * 1e-4

    def lidar(self):
        """-> dict of flat arrays over the whole scan + per-frame table.
        xyz float32 [m, lidar frame], intensity u16, line u8, toff_us f32,
        frames: ts (s, float64), start, count."""
        tid = self.topic_id("/lidar")
        chunks = self.by_topic.get(tid, [])
        parts = []
        fts, fstart, fcount = [], [], []
        total = 0
        for c in chunks:
            p = np.frombuffer(self.payload(c), np.uint8)
            msgs = _split(p)
            cap = len(p) // 2 + 1
            X = np.empty(cap, np.int64); Y = np.empty(cap, np.int64); Z = np.empty(cap, np.int64)
            I = np.empty(cap, np.int64); L = np.empty(cap, np.int64); T = np.empty(cap, np.int64)
            ts2 = np.empty(len(msgs), np.int64)
            st = np.empty(len(msgs), np.int64)
            n = _parse_lidar_chunk(p, msgs, X, Y, Z, I, L, T, ts2, st)
            cnt = np.diff(np.append(st, n))
            keep = cnt > 0
            fts.append(ts2[keep] * 0.5e-6)
            fstart.append(st[keep] + total)
            fcount.append(cnt[keep])
            parts.append((X[:n], Y[:n], Z[:n], I[:n], L[:n], T[:n]))
            total += n
        cat = lambda k: np.concatenate([q[k] for q in parts])
        xyz = np.stack([cat(0), cat(1), cat(2)], 1).astype(np.float32) * np.float32(1e-3)
        return {
            "xyz": xyz,
            "intensity": np.clip(cat(3), 0, 65535).astype(np.uint16),
            "line": cat(4).astype(np.uint8),
            "toff_us": (cat(5) * 0.5).astype(np.float32),
            "frame_ts": np.concatenate(fts),
            "frame_start": np.concatenate(fstart),
            "frame_count": np.concatenate(fcount),
        }

    def h264_streams(self):
        """-> {camera_name: (list of (t_s, access_unit_bytes))} for non-empty /…/h264 topics."""
        out = {}
        for tid, name in sorted(self.topics.items()):
            if not name.endswith("/h264") or tid not in self.by_topic:
                continue
            aus = []
            for m in self.messages(tid):
                d = pb_dict(m)
                if 5 not in d:
                    continue
                ts2 = pb_dict(d[1][0]).get(2, [0])[0] if 1 in d else 0
                aus.append((ts2 * 0.5e-6, d[5][0]))
            if aus:
                out[name.strip("/").replace("/h264", "")] = aus
        return out

    def gnss_raw(self):
        out = []
        for name in ("/gnss_data", "/raw_gnss_log"):
            tid = self.topic_id(name)
            if tid is None:
                continue
            for m in self.messages(tid):
                d = pb_dict(m)
                ts2 = pb_dict(d[1][0]).get(2, [0])[0] if 1 in d and isinstance(d[1][0], bytes) else 0
                out.append((ts2 * 0.5e-6, name, m))
        return out
