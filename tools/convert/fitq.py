"""FITQ (Fewest-Instruction Trellis Quantization, container v1 / snapshot 1.0) reader, verifier, and Basalt packer.

Implements the normative FITQ 1.0 specification (FORMAT.md):
  * Container & canonical 1.0 header parsing with integrity verification (signature, weights_sha256, tensor_sha256)
  * All 7 trellis code types: t2, t2p5, t3 (SyAv) and t3p5, t4, t5, t6 (split-trellis Q2/Q3)
  * All 6 storage kinds: packed, plain8, int8row, packedrow, exact, signs
  * Variable Sylvester-Hadamard block rotations (rot_in 1..4096, rot_out 1..128)
  * Packing routed experts into Basalt's self-contained FitqExpertHeader binary blobs (type IDs 200..207)
  * Packing lookup-table rows (packedrow / int8row) for Basalt's n-gram / PLE tables (type IDs 210..217)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Iterator

import numpy as np

FITQ_MAGIC = b"FITQ"
FITQ_BLOB_MAGIC = 0x51544946  # 'FITQ' little-endian uint32
FITQ_TYPE_BASE = 200          # 200..207: FITQ_T2..FITQ_T6, FITQ_PLAIN8
FITQ_ROW_TYPE_BASE = 210      # 210..217: FITQR_T2..FITQR_T6, FITQR_INT8ROW

U32 = np.uint32
U64 = np.uint64
F32 = np.float32
F64 = np.float64

_SYA_K = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=U32)
_FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=U32)
_FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=U32)

EXACT_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4,
    "U64": 8, "I64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1,
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class FitqError(Exception):
    """Raised on any FITQ format, integrity, or refusal error."""


class CodeType:
    __slots__ = ("name", "index", "bits", "V", "L", "kS", "W", "c256", "centre",
                 "kS_c", "f_bits", "is_q2", "sc", "delta", "is_split")

    def __init__(self, name: str, index: int, bits: float, V: int, L: int, kS: int, W: int, c256: int, *,
                 kS_c: int = 0, f_bits: int = 0, is_q2: bool = False, sc: int = 0, delta: int = 0):
        self.name = name
        self.index = index
        self.bits = bits
        self.V = V
        self.L = L
        self.kS = kS
        self.W = W
        self.c256 = c256
        self.centre = c256 / 256.0
        self.kS_c = kS_c
        self.f_bits = f_bits
        self.is_q2 = is_q2
        self.sc = sc
        self.delta = delta
        self.is_split = f_bits > 0


CODE_TYPES: dict[str, CodeType] = {
    "t2":   CodeType("t2",   0, 2.0, 4, 32,  8, 16, 32347),
    "t2p5": CodeType("t2p5", 1, 2.5, 4, 32, 10, 20, 32347),
    "t3":   CodeType("t3",   2, 3.0, 4, 32, 12, 24, 32347),
    "t3p5": CodeType("t3p5", 3, 3.5, 4, 24, 14, 28,  5376, kS_c=6, f_bits=2, is_q2=True,  sc=1, delta=4),
    "t4":   CodeType("t4",   4, 4.0, 4, 32, 16, 32,  7296, kS_c=8, f_bits=2, is_q2=False, sc=1, delta=4),
    "t5":   CodeType("t5",   5, 5.0, 4, 32, 20, 40, 29312, kS_c=8, f_bits=3, is_q2=False, sc=4, delta=7),
    "t6":   CodeType("t6",   6, 6.0, 4, 32, 24, 48, 28800, kS_c=8, f_bits=4, is_q2=False, sc=4, delta=3),
}

CODE_INDEX_BY_NAME: dict[str, int] = {k: v.index for k, v in CODE_TYPES.items()}
CODE_INDEX_BY_NAME["plain8"] = 7


def type_id_for_record(rec: dict) -> int:
    kind = rec["kind"]
    if kind == "plain8":
        return FITQ_TYPE_BASE + 7
    if kind == "packed":
        return FITQ_TYPE_BASE + CODE_TYPES[rec["code"]].index
    raise FitqError(f"not a FITQ matrix kind: {kind!r}")


def row_type_id_for_record(rec: dict) -> int:
    kind = rec["kind"]
    if kind == "int8row":
        return FITQ_ROW_TYPE_BASE + 7
    if kind == "packedrow":
        return FITQ_ROW_TYPE_BASE + CODE_TYPES[rec["code"]].index
    raise FitqError(f"not a FITQ table-row kind: {kind!r}")


def _extract_windows(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(U64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << U64(32)) | wext[:, j + 1]
        return ((comb >> (64 - off - L).astype(U64)) & U64((1 << L) - 1)).astype(U32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = U64(1) << np.arange(L - 1, -1, -1, dtype=U64)
    return (bits[:, pos].astype(U64) * weights).sum(axis=-1, dtype=U64).astype(U32)


def _extract_fine_words(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 2:
        return (wf[:, t >> 2] >> U32(2 * (t & 3))) & U32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> U32(4 * (t & 1))) & U32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=U32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & U32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> U32(3)) & U32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & U32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> U32(3)) & U32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & U32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> U32(3)) & U32(0x07070707)
            elif s == 6:
                out[:, ti] = ((wf[:, 3 * g] >> U32(6)) & U32(0x03030303)) | ((wf[:, 3 * g + 1] >> U32(4)) & U32(0x04040404))
            else:
                out[:, ti] = ((wf[:, 3 * g + 1] >> U32(7)) & U32(0x01010101)) | ((wf[:, 3 * g + 2] >> U32(5)) & U32(0x06060606))
        return out
    raise FitqError(f"unsupported f_bits={f_bits}")


def check_ring_pad_bits(words: np.ndarray, nvals: int, ct: CodeType) -> bool:
    if nvals <= 0 or (nvals & 31):
        return False
    words = np.ascontiguousarray(words, dtype=U32)
    ns = nvals // ct.V
    if ct.is_split:
        B_c = ns * ct.kS_c
        W_c = -(-B_c // 32)
        cpad = 32 * W_c - B_c
        if cpad and np.any(words[..., W_c - 1] & U32((1 << cpad) - 1)):
            return False
        return True
    pad = -(ns * ct.kS) % 32
    if pad and np.any(words[..., -1] & U32((1 << pad) - 1)):
        return False
    return True


def decode_rings(words: np.ndarray, nvals: int, ct: CodeType) -> np.ndarray:
    """Decode n rings of nvals values each -> uint8 [n, nvals] in ring order."""
    words = np.ascontiguousarray(words, dtype=U32)
    n, nw = words.shape
    ns = nvals // ct.V
    B = ns * ct.kS
    if nw != -(-B // 32):
        raise FitqError(f"{ct.name}: ring of {nvals} values needs {-(-B // 32)} words, got {nw}")
    t = np.arange(ns, dtype=np.int64)
    if ct.is_split:
        B_c = ns * ct.kS_c
        W_c = -(-B_c // 32)
        W_f = ns // 4 if ct.f_bits == 2 else (3 * ns // 8 if ct.f_bits == 3 else ns // 2)
        if W_c + W_f != nw:
            raise FitqError(f"{ct.name}: split ring {nvals} expects {W_c}+{W_f} words, got {nw}")
        state = _extract_windows(words[:, :W_c], ns, ct.kS_c, ct.L)
        f = _extract_fine_words(words[:, W_c:], ns, ct.f_bits)
        with np.errstate(over="ignore"):
            A = state * _FITQ_K0[t & 3]
            c = (A & U32(0x0F0F0F0F)) + ((A >> U32(4)) & U32(0x0F0F0F0F))
            if not ct.is_q2:
                B_ = state * _FITQ_K1[t & 3]
                c = c + (B_ & U32(0x0F0F0F0F))
            r = U32(ct.sc) * c + U32(ct.delta) * f
    else:
        state = _extract_windows(words, ns, ct.kS, ct.L)
        with np.errstate(over="ignore"):
            r1 = state * _SYA_K[t & 3]
            r = (r1 & U32(0x87878787)) * U32(0x11) + r1
    q = np.empty((n, ns, ct.V), dtype=np.uint8)
    for v in range(ct.V):
        q[:, :, v] = (r >> U32(8 * v)) & U32(255)
    return q.reshape(n, ns * ct.V)


def row_words(d: int, ct: CodeType) -> int:
    nfull, r = divmod(d, 256)
    return nfull * ct.W + (-(-(r // ct.V * ct.kS) // 32) if r else 0)


def packed_rows_q(w: np.ndarray, d: int, ct: CodeType) -> np.ndarray:
    rows = w.shape[0]
    nfull, r = divmod(d, 256)
    pieces = []
    if nfull:
        pieces.append(decode_rings(w[:, :ct.W * nfull].reshape(-1, ct.W), 256, ct).reshape(rows, 256 * nfull))
    if r:
        if not check_ring_pad_bits(w[:, ct.W * nfull:], r, ct):
            raise FitqError(f"{ct.name}: non-zero pad bit in packedrow tail ring (r={r})")
        pieces.append(decode_rings(w[:, ct.W * nfull:], r, ct))
    return np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]


def unpack_sign_bits(words: np.ndarray, n: int) -> np.ndarray:
    """Return bool array [n] where True means -1 (bit 1) and False means +1 (bit 0). Checks unused high bits."""
    w = np.ascontiguousarray(words, dtype="<u4").reshape(-1)
    need = (n + 31) // 32
    if w.size != need:
        raise FitqError(f"signs length mismatch: expected {need} u32 words for n={n}, got {w.size}")
    rem = n & 31
    if rem and (int(w[-1]) >> rem) != 0:
        raise FitqError(f"signs: non-zero unused high bits in last word for n={n}")
    bits = np.unpackbits(w.view(np.uint8), bitorder="little")[:n]
    return bits.astype(bool)


def fwht_last_axis_f64(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester-Hadamard transform in fp64 along consecutive blocks of size `block` on the last axis."""
    if block <= 1:
        return x.astype(F64, copy=True)
    orig_shape = x.shape
    a = x.astype(F64, copy=True).reshape(-1, orig_shape[-1] // block, block)
    h = 1
    while h < block:
        a = a.reshape(-1, block // (2 * h), 2, h)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, orig_shape[-1] // block, block)
        h <<= 1
    a *= 1.0 / math.sqrt(block)
    return a.reshape(orig_shape)


def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict:
    d: dict = {}
    for k, v in pairs:
        if k in d:
            raise FitqError(f"duplicate JSON key in FITQ header: {k!r}")
        d[k] = v
    return d


def _extract_json_value_span(raw: bytes, key_bytes: bytes) -> bytes:
    """Extract the exact stored JSON text of a key's value from canonical header bytes."""
    needle = b'"' + key_bytes + b'":'
    idx = raw.find(needle)
    if idx < 0:
        raise FitqError(f"missing {key_bytes.decode()} in header")
    i = idx + len(needle)
    n = len(raw)
    if i >= n:
        raise FitqError("truncated header")
    ch = raw[i:i + 1]
    if ch not in (b"{", b"["):
        raise FitqError(f"expected object/array for {key_bytes.decode()}")
    depth = 0
    in_str = False
    esc = False
    start = i
    while i < n:
        b = raw[i]
        if in_str:
            if esc:
                esc = False
            elif b == 0x5C:  # \
                esc = True
            elif b == 0x22:  # "
                in_str = False
        else:
            if b == 0x22:
                in_str = True
            elif b in (0x7B, 0x5B):  # { [
                depth += 1
            elif b in (0x7D, 0x5D):  # } ]
                depth -= 1
                if depth == 0:
                    return raw[start:i + 1]
        i += 1
    raise FitqError(f"unterminated JSON value for {key_bytes.decode()}")


def resolve_fitq_path(path: str | os.PathLike) -> Path:
    """Resolve a `.fitq` file or a FITQ model folder containing exactly one `*.fitq` file (§2 / §11.1)."""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("*.fitq"))
        if len(found) == 0:
            raise FitqError(f"{p}: folder contains no *.fitq weights file")
        if len(found) > 1:
            raise FitqError(f"{p}: folder contains {len(found)} *.fitq files (ambiguous; §2 requires exactly one)")
        return found[0]
    if not p.is_file():
        raise FitqError(f"{p}: FITQ file or folder does not exist")
    return p


class FitqFile:
    """Spec-conformant FITQ 1.0 container reader (Windows & POSIX)."""

    def __init__(self, path: str | os.PathLike, *, verify_payload: bool = False):
        self.path = resolve_fitq_path(path)
        self.folder = self.path.parent
        self.file_size = self.path.stat().st_size
        if self.file_size < 16:
            raise FitqError(f"{self.path}: file shorter than 16-byte FITQ preamble")

        with self.path.open("rb") as f:
            pre = f.read(16)
            magic = pre[:4]
            if magic != FITQ_MAGIC:
                raise FitqError(f"{self.path}: bad magic {magic!r}, expected {FITQ_MAGIC!r}")
            ver, H = struct.unpack("<IQ", pre[4:16])
            if ver != 1:
                raise FitqError(f"{self.path}: unsupported FITQ container version {ver} (expected 1)")
            if H == 0 or (16 + H) % 64 != 0 or 16 + H > self.file_size:
                raise FitqError(f"{self.path}: invalid header length H={H} for file size {self.file_size}")
            hbytes = f.read(H)

        raw = hbytes.rstrip(b" ")
        pad_len = len(hbytes) - len(raw)
        if pad_len >= 64 or not raw or raw[-1:] != b"}":
            raise FitqError(f"{self.path}: header space padding is not minimal (§3.1)")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise FitqError(f"{self.path}: header is not valid UTF-8: {e}") from None

        try:
            header = json.loads(text, object_pairs_hook=_no_dup_pairs)
        except json.JSONDecodeError as e:
            raise FitqError(f"{self.path}: malformed JSON header: {e}") from None

        if not isinstance(header, dict) or set(header.keys()) != {"format", "version", "meta", "tensors"}:
            raise FitqError(f"{self.path}: invalid top-level keys {sorted(header.keys()) if isinstance(header, dict) else type(header)}")
        if header["format"] != "FITQ" or header["version"] != 1:
            raise FitqError(f"{self.path}: invalid format/version in header")
        meta = header["meta"]
        tensors = header["tensors"]
        if not isinstance(meta, dict) or not isinstance(tensors, dict) or not tensors:
            raise FitqError(f"{self.path}: invalid meta or empty tensors")
        if "sizes" in meta or "stats" in meta:
            raise FitqError(f"{self.path}: 1.0 header MUST NOT carry meta.sizes or meta.stats (§4.2.1)")

        # Verify meta.names (§4.2.3)
        names = meta.get("names")
        if not isinstance(names, dict) or set(names.keys()) != {"embedding", "experts", "head", "layers"} or \
                any(not isinstance(v, str) or not v for v in names.values()):
            raise FitqError(f"{self.path}: missing or malformed meta.names (§4.2.3)")

        # Verify meta.signature (§4.2.1)
        sig = meta.get("signature")
        if not isinstance(sig, str) or not HEX64_RE.match(sig):
            raise FitqError(f"{self.path}: missing or malformed meta.signature")
        marker = b'"signature":"'
        pos = raw.find(marker)
        if pos < 0 or raw.find(marker, pos + 1) >= 0:
            raise FitqError(f"{self.path}: header must contain '\"signature\":\"' exactly once (§3.2)")
        vstart = pos + len(marker)
        zeroed = raw[:vstart] + (b"0" * 64) + raw[vstart + 64:]
        got_sig = hashlib.sha256(zeroed).hexdigest()
        if got_sig != sig:
            raise FitqError(f"{self.path}: meta.signature mismatch (expected {sig}, got {got_sig})")

        # Verify meta.weights_sha256 (§4.2.1)
        wsha = meta.get("weights_sha256")
        tsha = meta.get("tensor_sha256")
        if not isinstance(wsha, str) or not HEX64_RE.match(wsha):
            raise FitqError(f"{self.path}: missing or malformed meta.weights_sha256")
        if not isinstance(tsha, dict) or set(tsha.keys()) != set(tensors.keys()) or \
                any(not isinstance(v, str) or not HEX64_RE.match(v) for v in tsha.values()):
            raise FitqError(f"{self.path}: missing or malformed meta.tensor_sha256")
        t_span = _extract_json_value_span(raw, b"tensor_sha256")
        r_span = _extract_json_value_span(raw, b"tensors")
        got_wsha = hashlib.sha256(b'{"tensor_sha256":' + t_span + b',"tensors":' + r_span + b"}").hexdigest()
        if got_wsha != wsha:
            raise FitqError(f"{self.path}: meta.weights_sha256 mismatch (expected {wsha}, got {got_wsha})")

        # Verify part layout (§3.3)
        self.payload_offset = 16 + H
        self.header = header
        self.meta = meta
        self.names = names
        self.tensors: dict[str, dict] = tensors
        self.tensor_sha256: dict[str, str] = tsha
        self._verify_parts_layout()
        if verify_payload:
            self.verify_all_tensors()

    def _verify_parts_layout(self) -> None:
        cur = 0
        for tname in sorted(self.tensors.keys()):
            rec = self.tensors[tname]
            if not isinstance(rec, dict):
                raise FitqError(f"{tname}: tensor record is not an object")
            for k in ("kind", "layer", "role", "shape", "parts"):
                if k not in rec:
                    raise FitqError(f"{tname}: missing required key {k!r}")
            parts = rec["parts"]
            if not isinstance(parts, dict) or not parts:
                raise FitqError(f"{tname}: invalid parts")
            for pname in sorted(parts.keys()):
                span = parts[pname]
                if not isinstance(span, list) or len(span) != 2 or not all(type(x) is int for x in span):
                    raise FitqError(f"{tname}.{pname}: invalid part span {span!r}")
                off, nb = span
                expect_off = (cur + 63) & ~63 if cur > 0 else 0
                if off != expect_off or nb <= 0:
                    raise FitqError(f"{tname}.{pname}: misaligned or empty part [{off}, {nb}], expected offset {expect_off}")
                cur = off + nb
        if self.payload_offset + cur != self.file_size:
            raise FitqError(f"{self.path}: file size {self.file_size} != expected {self.payload_offset + cur}")

    def read_part(self, name: str, part: str) -> bytes:
        rec = self.tensors[name]
        off, nb = rec["parts"][part]
        with self.path.open("rb") as f:
            f.seek(self.payload_offset + off)
            data = f.read(nb)
        if len(data) != nb:
            raise FitqError(f"{name}.{part}: short read ({len(data)} of {nb})")
        return data

    def part_file_offset(self, name: str, part: str) -> tuple[int, int]:
        off, nb = self.tensors[name]["parts"][part]
        return self.payload_offset + off, nb

    def verify_tensor(self, name: str) -> None:
        rec = self.tensors[name]
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for pname in sorted(rec["parts"].keys()):
                off, nb = rec["parts"][pname]
                f.seek(self.payload_offset + off)
                left = nb
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        raise FitqError(f"{name}.{pname}: unexpected EOF")
                    h.update(chunk)
                    left -= len(chunk)
        got = h.hexdigest()
        want = self.tensor_sha256[name]
        if got != want:
            raise FitqError(f"{name}: tensor_sha256 mismatch (expected {want}, got {got})")

    def verify_all_tensors(self) -> None:
        for name in sorted(self.tensors.keys()):
            self.verify_tensor(name)

    def read_signs_bits(self, name: str) -> np.ndarray:
        rec = self.tensors[name]
        if rec["kind"] != "signs":
            raise FitqError(f"{name}: expected kind 'signs', got {rec['kind']!r}")
        raw = self.read_part(name, "bits")
        return np.frombuffer(raw, dtype="<u4").copy()

    def read_signs_bool(self, name: str) -> np.ndarray:
        rec = self.tensors[name]
        return unpack_sign_bits(self.read_signs_bits(name), rec["n"])

    def decode_rotated(self, name: str) -> np.ndarray:
        """Decode a `packed` or `plain8` matrix to its bit-exact rotated fp32 weights [N, K]."""
        rec = self.tensors[name]
        kind = rec["kind"]
        N, K = rec["shape"]
        s_row = np.frombuffer(self.read_part(name, "s_row"), dtype="<f2").astype(F32)
        if not np.all(np.isfinite(s_row)) or np.any(s_row == 0):
            raise FitqError(f"{name}: non-finite or zero s_row")
        if kind == "plain8":
            u = np.frombuffer(self.read_part(name, "u8"), dtype=np.uint8).reshape(N, K)
            return (s_row[:, None] * (u.astype(F32) - F32(128.0))).astype(F32)
        if kind == "packed":
            ct = CODE_TYPES[rec["code"]]
            unit = float(rec["unit"])
            words = np.frombuffer(self.read_part(name, "streams"), dtype="<u4").reshape((N // 16) * (K // 16), ct.W)
            q = decode_rings(words, 256, ct)
            q_mat = q.reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)
            v = (q_mat.astype(F32) - F32(ct.centre)) * F32(unit)
            return (v * s_row[:, None]).astype(F32)
        raise FitqError(f"{name}: decode_rotated called on kind {kind!r}")

    def decode_original(self, name: str) -> np.ndarray:
        """Decode a `packed` or `plain8` matrix to its original-basis fp32 weights [N, K] per §7.4 (fp64 Hadamard)."""
        rec = self.tensors[name]
        w = self.decode_rotated(name).astype(F64)
        rot_in = int(rec["rot_in"])
        rot_out = int(rec["rot_out"])
        if rot_in > 1:
            w = fwht_last_axis_f64(w, rot_in)
            neg_in = self.read_signs_bool(rec["sign_in"])
            w[:, neg_in] = -w[:, neg_in]
        if rot_out > 1:
            w = fwht_last_axis_f64(w.T, rot_out).T
            neg_out = unpack_sign_bits(np.frombuffer(self.read_part(name, "out_signs"), dtype="<u4"), rec["shape"][0])
            w[neg_out, :] = -w[neg_out, :]
        return w.astype(F32)

    def decode_table_rows(self, name: str, r0: int = 0, r1: int | None = None) -> np.ndarray:
        """Decode rows [r0, r1) of an `int8row` or `packedrow` lookup table to fp32."""
        rec = self.tensors[name]
        kind = rec["kind"]
        R, d = rec["shape"]
        if r1 is None:
            r1 = R
        nr = r1 - r0
        scale_off, _ = self.part_file_offset(name, "scale")
        with self.path.open("rb") as f:
            f.seek(scale_off + r0 * 2)
            scales = np.frombuffer(f.read(nr * 2), dtype="<f2").astype(F32)
        if kind == "int8row":
            u_off, _ = self.part_file_offset(name, "u8")
            with self.path.open("rb") as f:
                f.seek(u_off + r0 * d)
                u = np.frombuffer(f.read(nr * d), dtype=np.uint8).reshape(nr, d)
            return (scales[:, None] * (u.astype(F32) - F32(128.0))).astype(F32)
        if kind == "packedrow":
            ct = CODE_TYPES[rec["code"]]
            rw = row_words(d, ct)
            s_off, _ = self.part_file_offset(name, "streams")
            with self.path.open("rb") as f:
                f.seek(s_off + r0 * rw * 4)
                w = np.frombuffer(f.read(nr * rw * 4), dtype="<u4").reshape(nr, rw)
            q = packed_rows_q(w, d, ct)
            v = (q.astype(F32) - F32(ct.centre)) * F32(float(rec["unit"]))
            return (v * scales[:, None]).astype(F32)
        raise FitqError(f"{name}: not a table kind: {kind!r}")

    def decode_exact_f32(self, name: str) -> np.ndarray:
        """Decode an `exact` tensor to fp32 (RNE)."""
        rec = self.tensors[name]
        if rec["kind"] != "exact":
            raise FitqError(f"{name}: expected kind 'exact', got {rec['kind']!r}")
        dt = rec["dtype"]
        shape = tuple(rec["shape"])
        raw = self.read_part(name, "data")
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(F32)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
            return (u16.astype(U32) << U32(16)).view(F32)
        if dt == "F64":
            return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(F32)
        if dt in ("I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"):
            np_dt = {"I8": "<i1", "U8": "<u1", "I16": "<i2", "U16": "<u2",
                     "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8"}[dt]
            return np.frombuffer(raw, dtype=np_dt).reshape(shape).astype(F32)
        raise FitqError(f"{name}: unsupported exact dtype {dt!r} for f32 decode")

    def decode_exact_bf16_bytes(self, name: str) -> bytes:
        rec = self.tensors[name]
        if rec["kind"] == "exact" and rec["dtype"] == "BF16":
            return self.read_part(name, "data")
        f32 = self.decode_exact_f32(name) if rec["kind"] == "exact" else self.decode_original(name)
        u32 = np.ascontiguousarray(f32, dtype="<f4").view("<u4")
        # Round-to-nearest-even FP32 -> BF16
        lsb = (u32 >> U32(16)) & U32(1)
        rounded = u32 + U32(0x7FFF) + lsb
        return (rounded >> U32(16)).astype("<u2").tobytes()

    def iter_packed_table_rows(self, name: str, chunk_rows: int = 16384) -> Iterator[bytes]:
        """Yield Basalt table row bytes (`[fp16 scale (2 B) | payload]`) for an `int8row` or `packedrow` tensor."""
        rec = self.tensors[name]
        kind = rec["kind"]
        R, d = rec["shape"]
        scale_off, _ = self.part_file_offset(name, "scale")
        if kind == "int8row":
            data_off, _ = self.part_file_offset(name, "u8")
            payload_rb = d
        elif kind == "packedrow":
            ct = CODE_TYPES[rec["code"]]
            data_off, _ = self.part_file_offset(name, "streams")
            payload_rb = row_words(d, ct) * 4
        else:
            raise FitqError(f"{name}: unsupported table kind {kind!r}")

        with self.path.open("rb") as fs, self.path.open("rb") as fd:
            fs.seek(scale_off)
            fd.seek(data_off)
            left = R
            while left > 0:
                n = min(chunk_rows, left)
                sb = np.frombuffer(fs.read(n * 2), dtype=np.uint8).reshape(n, 2)
                db = np.frombuffer(fd.read(n * payload_rb), dtype=np.uint8).reshape(n, payload_rb)
                yield np.ascontiguousarray(np.concatenate([sb, db], axis=1)).tobytes()
                left -= n


def _align16(n: int) -> int:
    return (n + 15) & ~15


def fitq_matrix_stream_bytes(code_idx: int, N: int, K: int) -> int:
    if code_idx == 7:
        return N * K
    ct = next(c for c in CODE_TYPES.values() if c.index == code_idx)
    return (N // 16) * (K // 16) * ct.W * 4


def fitq_expert_blob_plan(gu_type: int, d_type: int, n_embd: int, n_ff: int) -> tuple[dict[str, int], int]:
    """Compute exact byte offsets matching C++ `cpu::fitq_expert_blob_plan`."""
    gidx = gu_type - FITQ_TYPE_BASE
    didx = d_type - FITQ_TYPE_BASE
    off = 64  # sizeof(FitqExpertHeader)
    gu_streams_off = off
    off += _align16(fitq_matrix_stream_bytes(gidx, 2 * n_ff, n_embd))
    d_streams_off = off
    off += _align16(fitq_matrix_stream_bytes(didx, n_embd, n_ff))
    gu_srow_off = off
    off += _align16(2 * n_ff * 2)
    d_srow_off = off
    off += _align16(n_embd * 2)
    gu_sin_off = off
    off += _align16(((n_embd + 31) // 32) * 4)
    gu_sout_off = off
    off += _align16(((2 * n_ff + 31) // 32) * 4)
    d_sin_off = off
    off += _align16(((n_ff + 31) // 32) * 4)
    d_sout_off = off
    off += _align16(((n_embd + 31) // 32) * 4)
    return {
        "gu_streams_off": gu_streams_off,
        "d_streams_off": d_streams_off,
        "gu_srow_off": gu_srow_off,
        "d_srow_off": d_srow_off,
        "gu_sin_off": gu_sin_off,
        "gu_sout_off": gu_sout_off,
        "d_sin_off": d_sin_off,
        "d_sout_off": d_sout_off,
    }, off


def pack_fitq_expert_blob(ff: FitqFile, gu_name: str, d_name: str,
                          layer_gu_type: int, layer_d_type: int,
                          n_embd: int, n_ff: int) -> bytes:
    """Pack one FITQ routed expert (gate_up + down) into a self-contained Basalt FitqExpertHeader blob."""
    r_gu = ff.tensors[gu_name]
    r_d = ff.tensors[d_name]
    gu_code = type_id_for_record(r_gu) - FITQ_TYPE_BASE
    d_code = type_id_for_record(r_d) - FITQ_TYPE_BASE
    offs, total = fitq_expert_blob_plan(layer_gu_type, layer_d_type, n_embd, n_ff)

    rot_in_gu = int(r_gu["rot_in"])
    rot_out_gu = int(r_gu["rot_out"])
    rot_in_d = int(r_d["rot_in"])
    rot_out_d = int(r_d["rot_out"])
    unit_gu = float(r_gu["unit"]) if r_gu["kind"] == "packed" else 1.0
    unit_d = float(r_d["unit"]) if r_d["kind"] == "packed" else 1.0

    flags = 0
    if rot_in_gu > 1 and r_gu.get("sign_in"):
        flags |= 1
    if rot_out_gu > 1:
        flags |= 2
    if rot_in_d > 1 and r_d.get("sign_in"):
        flags |= 4
    if rot_out_d > 1:
        flags |= 8

    buf = bytearray(total)
    struct.pack_into(
        "<IHHHHHHffIIIIIIIIII", buf, 0,
        FITQ_BLOB_MAGIC,
        gu_code, d_code,
        rot_in_gu, rot_out_gu, rot_in_d, rot_out_d,
        unit_gu, unit_d,
        offs["gu_streams_off"], offs["d_streams_off"],
        offs["gu_srow_off"], offs["d_srow_off"],
        offs["gu_sin_off"], offs["gu_sout_off"],
        offs["d_sin_off"], offs["d_sout_off"],
        flags, 0,
    )

    def put(off_key: str, data: bytes) -> None:
        o = offs[off_key]
        buf[o:o + len(data)] = data

    put("gu_streams_off", ff.read_part(gu_name, "u8" if r_gu["kind"] == "plain8" else "streams"))
    put("d_streams_off", ff.read_part(d_name, "u8" if r_d["kind"] == "plain8" else "streams"))
    put("gu_srow_off", ff.read_part(gu_name, "s_row"))
    put("d_srow_off", ff.read_part(d_name, "s_row"))
    if flags & 1:
        put("gu_sin_off", ff.read_part(r_gu["sign_in"], "bits"))
    if flags & 2:
        put("gu_sout_off", ff.read_part(gu_name, "out_signs"))
    if flags & 4:
        put("d_sin_off", ff.read_part(r_d["sign_in"], "bits"))
    if flags & 8:
        put("d_sout_off", ff.read_part(d_name, "out_signs"))
    return bytes(buf)
