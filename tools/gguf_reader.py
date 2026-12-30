"""Minimal GGUF v3 header reader with no ggml or gguf-py dependency.

gguf-py cannot open these files: its quantization enum has no type 42 (`Q2_0`). This is the reference for
`src/artifact/`. It parses the header only; tensor data is never read.
"""
from __future__ import annotations

import dataclasses
import pathlib
import struct
from typing import Any

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian

# ggml_type values; 42 = Q2_0, the routed-expert encoding, absent from gguf-py; 43 = llama.cpp's F8_E4M3 (one E4M3 code per value, no
# scale: the Hy4 Engram table), named F8_E4M3_RAW here because 44 = F8_E4M3 (one E4M3 code per value,
# the tensor's FP32 scale a separate `<name>.scale`) and 45 = NVFP4_PLANES (NVFP4 as a code plane and a tiled scale plane,
# include/basalt/kernels/nvfp4_planes.hpp), Basalt's own
GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8",
    39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3_RAW", 44: "F8_E4M3", 45: "NVFP4_PLANES", 46: "MXFP8",
    128: "AIT2_U2_512", 129: "AIT3_U2_512", 130: "AIT4_U2_512", 131: "AI65NL",
    152: "S4G64_TEST", 155: "AIF25_V3", 157: "AIF35_V3",
    # FITQ 1.0 native matrices (200..207) and lookup-table rows (210..217), expanded INT8+FP32 (218)
    200: "FITQ_T2", 201: "FITQ_T2P5", 202: "FITQ_T3", 203: "FITQ_T3P5",
    204: "FITQ_T4", 205: "FITQ_T5", 206: "FITQ_T6", 207: "FITQ_PLAIN8",
    210: "FITQR_T2", 211: "FITQR_T2P5", 212: "FITQR_T3", 213: "FITQR_T3P5",
    214: "FITQR_T4", 215: "FITQR_T5", 216: "FITQR_T6", 217: "FITQR_INT8ROW",
    218: "I8_F32",
}

# GGUF metadata value type ids
GGUF_META = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2), 4: ("u32", 4), 5: ("i32", 4),
    6: ("f32", 4), 7: ("bool", 1), 8: ("string", None), 9: ("array", None),
    10: ("u64", 8), 11: ("i64", 8), 12: ("f64", 8),
}

# ggml block geometry per encoding: (block elements, bytes per block); makes tensor byte counts checkable
BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56), "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (64, 36), "F8_E4M3": (1, 1), "F8_E4M3_RAW": (1, 1),
    "NVFP4_PLANES": (64, 36), "MXFP8": (128, 132), "I8_F32": (32, 36),
    # AmpInteger slabs interleave 16 rows. These sizes are the per-row shares.
    "AIT2_U2_512": (512, 130), "AIT3_U2_512": (512, 194), "AIT4_U2_512": (512, 258),
    "AI65NL": (128, 106), "S4G64_TEST": (64, 34), "AIF25_V3": (256, 82), "AIF35_V3": (256, 114),
}


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def expected_bytes(self) -> int | None:
        geom = BLOCK_GEOMETRY.get(self.type_name)
        if geom is None or not self.shape:
            return None
        block_elems, block_bytes = geom
        if self.shape[0] % block_elems or self.elements % block_elems:
            return None
        return self.elements // block_elems * block_bytes


class GGUFFile:
    def __init__(self, path: pathlib.Path, *, strict=False):
        self.path = pathlib.Path(path)
        self._strict = strict
        self.metadata: dict[str, Any] = {}
        self.meta_types: dict[str, str] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = 32
        with self.path.open("rb") as fh:
            self._parse(fh)
        self.data_start = self._data_start

    # ------------------------------------------------------------------ internals
    def _parse(self, fh) -> None:
        magic = struct.unpack("<I", self._read_exact(fh, 4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path.name}: not a GGUF file (magic {magic:#x})")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", self._read_exact(fh, 20))
        if self.version != 3:
            raise ValueError(f"{self.path.name}: GGUF v{self.version}, this reader handles v3")
        for _ in range(n_kv):
            key = self._str(fh)
            if self._strict and key in self.metadata:
                raise ValueError(f"{self.path.name}: duplicate metadata key {key}")
            self.metadata[key], self.meta_types[key] = self._value(fh)
        for _ in range(n_tensors):
            name = self._str(fh)
            (n_dims,) = struct.unpack("<I", self._read_exact(fh, 4))
            if n_dims > 4 or (self._strict and n_dims == 0):
                raise ValueError(f"{self.path.name}: invalid tensor rank for {name}")
            shape = list(struct.unpack(f"<{n_dims}Q", self._read_exact(fh, 8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", self._read_exact(fh, 12))
            self.tensors.append(TensorInfo(name, shape, type_id,
                                           GGML_TYPES.get(type_id, f"type{type_id}"), offset))
        align = self.metadata.get("general.alignment")
        if self._strict and align is not None and (type(align) is not int or align < 1 or align & (align - 1)):
            raise ValueError(f"{self.path.name}: invalid GGUF alignment")
        if type(align) is int and align > 0:
            self.alignment = align
        pos = fh.tell()
        self._data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _read_exact(self, fh, n: int) -> bytes:
        if self._strict and n > 128 << 20:
            raise ValueError(f"{self.path.name}: oversized metadata value")
        raw = fh.read(n)
        if len(raw) != n:
            raise ValueError(f"{self.path.name}: truncated header ({len(raw)} of {n} bytes)")
        return raw

    def _str(self, fh) -> str:
        (n,) = struct.unpack("<Q", self._read_exact(fh, 8))
        return self._read_exact(fh, n).decode("utf-8", "strict" if self._strict else "replace")

    def _value(self, fh):
        """The next metadata value, with the type the file declares it as. A reader that keeps only the value
        loses that: `gguf_writer.GGUFWriter.add` then infers i64 for every int, which Basalt's loader accepts and
        llama.cpp's does not (`key general.file_type has wrong type i64 but expected type u32`)."""
        (t,) = struct.unpack("<I", self._read_exact(fh, 4))
        if t not in GGUF_META:
            raise ValueError(f"{self.path.name}: invalid GGUF metadata type {t}")
        name, size = GGUF_META[t]
        if name == "string":
            return self._str(fh), name
        if name == "array":
            return self._array(fh)
        fmt = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
               "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d"}[name]
        raw = self._read_exact(fh, size)
        if self._strict and name == "bool" and raw[0] > 1:
            raise ValueError(f"{self.path.name}: malformed boolean")
        return struct.unpack(f"<{fmt}", raw)[0], name

    def _array(self, fh):
        (et,) = struct.unpack("<I", self._read_exact(fh, 4))
        (count,) = struct.unpack("<Q", self._read_exact(fh, 8))
        if et not in GGUF_META:
            raise ValueError(f"{self.path.name}: invalid GGUF array type {et}")
        ename, esize = GGUF_META[et]
        if self._strict and (ename == "array" or count > 1 << 22):
            raise ValueError(f"{self.path.name}: nested or oversized metadata array")
        if ename == "string":
            return [self._str(fh) for _ in range(count)], "array:string"
        if ename == "array":
            return [self._array(fh)[0] for _ in range(count)], "array:array"
        fmt = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i",
               "f32": "f", "bool": "?", "u64": "Q", "i64": "q", "f64": "d"}[ename]
        raw = self._read_exact(fh, esize * count)
        if self._strict and ename == "bool" and any(b > 1 for b in raw):
            raise ValueError(f"{self.path.name}: malformed boolean array")
        return list(struct.unpack(f"<{count}{fmt}", raw)), "array:" + ename

    # ------------------------------------------------------------------ helpers
    def by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def find(self, needle: str) -> list[TensorInfo]:
        return [t for t in self.tensors if needle in t.name]
