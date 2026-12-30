"""Read and write the .basalt model file (the layout in include/basalt/core/model_format.hpp).

    w = ModelWriter(path)
    w.add_bytes("meta", json_bytes)
    w.add_file("experts", "/path/experts.bin")        # streamed and hashed while copied
    w.add_chunks("dense", chunk_iterator)             # streamed
    w.close()

    m = ModelFile(path)                               # version 2 only; versions=(1,) for the migration's input
    m.names(); m.section("meta") -> (offset, bytes); m.read("meta") -> bytes; m.verify("dense") -> bool

    append_section(path, "name", "/path/source", new_meta, undo_dir)   # no other section moves or changes
    undo_append(path, undo_dir)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct

MAGIC = b"BASALTMF"
VERSION = 2
VERSION_V3 = 3
V3_FLAG_PARTS_MANIFEST = 1
MIGRATION = "tools/migrations/basalt_v1_to_v2.py"
SECTION_ALIGN = 2 << 20
HEADER_BYTES = 64 << 10
TENSOR_ALIGN = 4096                            # inside the `gguf` section
HEADER = struct.Struct("<8sIIQII16sI12s")      # 64 bytes (v2 leaves trailing 40 bytes zero)
ENTRY = struct.Struct("<64sQQ32sII8s")         # 128 bytes (v2 leaves trailing 16 bytes zero)
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
COPY_CHUNK = 64 << 20
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PART1_RE = re.compile(r"^(.*-)(0+1)(\.basalt)$", re.IGNORECASE)


def _align(n: int) -> int:
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


class Stream:
    """A part of `add_parts` produced on the fly: `size` bytes yielded by the iterable `chunks`."""

    def __init__(self, size: int, chunks):
        self.size, self.chunks = size, chunks


def _pack_header(version: int, n_sections: int, file_bytes: int, part_index: int = 0, part_count: int = 0,
                 pack_id: bytes = b"\0" * 16, flags: int = 0) -> bytes:
    if len(pack_id) != 16:
        raise ValueError("pack_id must be 16 bytes")
    return HEADER.pack(MAGIC, version, n_sections, file_bytes, part_index, part_count, pack_id, flags, b"\0" * 12)


def _pack_entry(name: str, off: int, size: int, digest: bytes, part_index: int = 0) -> bytes:
    return ENTRY.pack(name.encode(), off, size, digest, part_index, 0, b"\0" * 8)


def _read_header(path: str) -> tuple[int, bytes]:
    with open(path, "rb") as f:
        actual = os.fstat(f.fileno()).st_size
        head = f.read(HEADER_BYTES)
    if len(head) != HEADER_BYTES:
        raise ValueError(f"{path}: truncated .basalt header")
    return actual, head


def _within_dir(child: str, base_dir: str) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(base_dir), os.path.realpath(child)]) == os.path.realpath(base_dir)
    except ValueError:
        return False


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


class ModelWriter:
    """Sections are appended in order; the header and table are written by close()."""

    def __init__(self, path: str, *, exclusive: bool = False, version: int | None = None,
                 part_index: int = 0, part_count: int = 0, pack_id: bytes | None = None, flags: int = 0):
        if version is None:
            version = VERSION
        if version not in (1, VERSION, VERSION_V3):
            raise ValueError(f"unsupported writer version: {version}")
        self.path = path
        self.version = version
        self.part_index = part_index if version == VERSION_V3 else 0
        self.part_count = part_count if version == VERSION_V3 else 0
        self.pack_id = (os.urandom(16) if pack_id is None else pack_id) if version == VERSION_V3 else (b"\0" * 16)
        self.flags = flags if version == VERSION_V3 else 0
        if version == VERSION_V3 and self.part_index == 0:
            self.part_index = 1
        if version == VERSION_V3 and self.part_count == 0:
            self.part_count = 1
        self.f = open(path, "xb" if exclusive else "wb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries: list[tuple[str, int, int, bytes, int]] = []

    def _start(self, name: str) -> int:
        if not name or "\0" in name:
            raise ValueError("invalid section name")
        if len(name.encode()) >= 64:
            raise ValueError(f"section name too long: {name}")
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        off = _align(self.f.tell())
        self.f.write(b"\0" * (off - self.f.tell()))
        return off

    def add_external_section(self, name: str, part_index: int, offset: int, size: int, digest: bytes) -> None:
        if self.version != VERSION_V3:
            raise ValueError("external sections require Basalt v3")
        if not name or "\0" in name or len(name.encode()) >= 64:
            raise ValueError(f"invalid section name: {name}")
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        if part_index < 2 or part_index > self.part_count:
            raise ValueError(f"external part index out of range: {part_index}")
        if offset < HEADER_BYTES or offset % SECTION_ALIGN or size < 0 or len(digest) != 32:
            raise ValueError(f"invalid external section descriptor: {name}")
        self.entries.append((name, offset, size, digest, part_index))

    def set_parts_manifest(self, parts: list[dict]) -> None:
        if self.version != VERSION_V3:
            raise ValueError("parts manifest requires Basalt v3")
        self.flags |= V3_FLAG_PARTS_MANIFEST
        raw = json.dumps({"version": 1, "parts": parts}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) > (1 << 20):
            raise ValueError("parts manifest exceeds 1 MiB")
        self.add_bytes("parts", raw)

    def add_bytes(self, name: str, data: bytes) -> None:
        off = self._start(name)
        self.f.write(data)
        self.entries.append((name, off, len(data), hashlib.sha256(data).digest(), 1 if self.version == VERSION_V3 else 0))

    def add_file(self, name: str, src: str, offset: int = 0, size: int | None = None) -> None:
        """Copy `size` bytes of `src` from `offset` (the whole rest of the file by default)."""
        off = self._start(name)
        h = hashlib.sha256()
        left = (os.path.getsize(src) - offset) if size is None else size
        n = 0
        with open(src, "rb") as s:
            s.seek(offset)
            while left > 0:
                b = s.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError(f"{src}: short read")
                h.update(b)
                self.f.write(b)
                left -= len(b)
                n += len(b)
        self.entries.append((name, off, n, h.digest(), 1 if self.version == VERSION_V3 else 0))

    def add_chunks(self, name: str, chunks) -> int:
        """One section from an iterator of byte chunks (streamed, hashed as written).  Returns its size."""
        off = self._start(name)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            h.update(b)
            self.f.write(b)
            n += len(b)
        self.entries.append((name, off, n, h.digest(), 1 if self.version == VERSION_V3 else 0))
        return n

    def add_parts(self, name: str, parts, align: int = TENSOR_ALIGN) -> list[int]:
        """One section of several parts, each at a multiple of `align` (zero padded). A part is bytes, a Stream or
        (src_path, offset, size); returns each part's offset. The hash covers the whole section."""
        off = self._start(name)
        h = hashlib.sha256()
        pos, offsets = 0, []

        def put(b: bytes) -> None:
            nonlocal pos
            h.update(b)
            self.f.write(b)
            pos += len(b)

        for part in parts:
            pad = (-pos) % align
            if pad:
                put(b"\0" * pad)
            offsets.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
                continue
            if isinstance(part, Stream):
                n0 = pos
                for b in part.chunks:
                    put(b)
                if pos - n0 != part.size:
                    raise IOError(f"stream part: {pos - n0} bytes, expected {part.size}")
                continue
            src, o, size = part
            left = size
            with open(src, "rb") as s:
                s.seek(o)
                while left > 0:
                    b = s.read(min(COPY_CHUNK, left))
                    if not b:
                        raise IOError(f"{src}: short read")
                    put(b)
                    left -= len(b)
        self.entries.append((name, off, pos, h.digest(), 1 if self.version == VERSION_V3 else 0))
        return offsets

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(_pack_header(self.version, len(self.entries), end, self.part_index, self.part_count,
                                  self.pack_id, self.flags))
        for entry in self.entries:
            name, off, n, digest = entry[:4]
            pidx = entry[4] if len(entry) >= 5 else 0
            self.f.write(_pack_entry(name, off, n, digest, pidx))
        self.f.close()


class MultiPartModelWriter:
    """Writes a sibling multi-part Basalt v3 pack (`NAME-01.basalt`, `NAME-02.basalt`, ...)."""

    def __init__(self, part1_path: str, max_part_bytes: int, *, exclusive: bool = False):
        m = _PART1_RE.match(os.path.basename(part1_path))
        if not m:
            raise ValueError(f"{part1_path}: multi-part part 1 filename must end in -01.basalt (or -001.basalt, ...)")
        if max_part_bytes < HEADER_BYTES + SECTION_ALIGN:
            raise ValueError("max_part_bytes must be at least HEADER_BYTES + SECTION_ALIGN")
        self.dir = os.path.dirname(os.path.abspath(part1_path))
        self.prefix, digits, self.ext = m.group(1), m.group(2), m.group(3)
        self.width = len(digits)
        self.max_part_bytes = max_part_bytes
        self.exclusive = exclusive
        self.pack_id = os.urandom(16)
        self.part_paths: list[str] = []
        self.part_files = []
        self.part_entries: list[list[tuple[str, int, int, bytes, int]]] = []
        self.all_entries: list[tuple[str, int, int, bytes, int]] = []
        self._open_next_part()

    def _part_path(self, index: int) -> str:
        return os.path.join(self.dir, f"{self.prefix}{index:0{self.width}d}{self.ext}")

    def _open_next_part(self) -> None:
        idx = len(self.part_files) + 1
        p = self._part_path(idx)
        f = open(p, "xb" if self.exclusive else "wb")
        f.write(b"\0" * HEADER_BYTES)
        self.part_paths.append(p)
        self.part_files.append(f)
        self.part_entries.append([])

    @property
    def f(self):
        return self.part_files[0]

    @property
    def path(self) -> str:
        return self.part_paths[0]

    @property
    def entries(self):
        return self.all_entries

    def _pick_part(self, name: str, est_size: int) -> int:
        if not name or "\0" in name or len(name.encode()) >= 64:
            raise ValueError(f"invalid section name: {name}")
        if any(e[0] == name for e in self.all_entries):
            raise ValueError(f"duplicate section: {name}")
        if len(self.all_entries) >= MAX_SECTIONS:
            raise ValueError("too many sections")
        cur = len(self.part_files) - 1
        cur_off = _align(self.part_files[cur].tell())
        if self.part_entries[cur] and est_size > 0 and cur_off + est_size > self.max_part_bytes:
            self._open_next_part()
            cur = len(self.part_files) - 1
        return cur

    def _start_on(self, cur: int) -> int:
        f = self.part_files[cur]
        off = _align(f.tell())
        f.write(b"\0" * (off - f.tell()))
        return off

    def add_bytes(self, name: str, data: bytes) -> None:
        cur = self._pick_part(name, len(data))
        off = self._start_on(cur)
        self.part_files[cur].write(data)
        rec = (name, off, len(data), hashlib.sha256(data).digest(), cur + 1)
        self.part_entries[cur].append(rec)
        self.all_entries.append(rec)

    def add_file(self, name: str, src: str, offset: int = 0, size: int | None = None) -> None:
        left = (os.path.getsize(src) - offset) if size is None else size
        cur = self._pick_part(name, left)
        off = self._start_on(cur)
        h = hashlib.sha256()
        n = 0
        with open(src, "rb") as s:
            s.seek(offset)
            while left > 0:
                b = s.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError(f"{src}: short read")
                h.update(b)
                self.part_files[cur].write(b)
                left -= len(b)
                n += len(b)
        rec = (name, off, n, h.digest(), cur + 1)
        self.part_entries[cur].append(rec)
        self.all_entries.append(rec)

    def add_chunks(self, name: str, chunks, size_hint: int = 0) -> int:
        cur = self._pick_part(name, size_hint)
        off = self._start_on(cur)
        h = hashlib.sha256()
        n = 0
        for b in chunks:
            h.update(b)
            self.part_files[cur].write(b)
            n += len(b)
        rec = (name, off, n, h.digest(), cur + 1)
        self.part_entries[cur].append(rec)
        self.all_entries.append(rec)
        return n

    def add_parts(self, name: str, parts, align: int = TENSOR_ALIGN) -> list[int]:
        parts = list(parts)
        est = 0
        for part in parts:
            est = (est + align - 1) // align * align
            if isinstance(part, (bytes, bytearray)):
                est += len(part)
            elif isinstance(part, Stream):
                est += part.size
            else:
                est += part[2]
        cur = self._pick_part(name, est)
        off = self._start_on(cur)
        h = hashlib.sha256()
        pos, offsets = 0, []

        def put(b: bytes) -> None:
            nonlocal pos
            h.update(b)
            self.part_files[cur].write(b)
            pos += len(b)

        for part in parts:
            pad = (-pos) % align
            if pad:
                put(b"\0" * pad)
            offsets.append(pos)
            if isinstance(part, (bytes, bytearray)):
                put(bytes(part))
                continue
            if isinstance(part, Stream):
                n0 = pos
                for b in part.chunks:
                    put(b)
                if pos - n0 != part.size:
                    raise IOError(f"stream part: {pos - n0} bytes, expected {part.size}")
                continue
            src, o, size = part
            left = size
            with open(src, "rb") as s:
                s.seek(o)
                while left > 0:
                    b = s.read(min(COPY_CHUNK, left))
                    if not b:
                        raise IOError(f"{src}: short read")
                    put(b)
                    left -= len(b)
        rec = (name, off, pos, h.digest(), cur + 1)
        self.part_entries[cur].append(rec)
        self.all_entries.append(rec)
        return offsets

    def close(self) -> None:
        part_count = len(self.part_files)
        for i, f in enumerate(self.part_files):
            end = f.tell()
            f.seek(0)
            entries = self.all_entries if i == 0 else self.part_entries[i]
            f.write(_pack_header(VERSION_V3, len(entries), end, i + 1, part_count, self.pack_id, 0))
            for name, off, n, digest, pidx in entries:
                f.write(_pack_entry(name, off, n, digest, pidx))
            f.close()


def _sync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def _write_zeros(f, n: int) -> None:
    while n > 0:
        k = min(COPY_CHUNK, n)
        f.write(b"\0" * k)
        n -= k


def append_section(path: str, name: str, src: str, new_meta: bytes, undo_dir: str) -> None:
    """Adds a section to a file without moving or changing any other: the section and `new_meta` go past the file's end,
    then one write replaces the header and table, then the old meta's bytes, now a gap, are zeroed. Until that one write the
    file reads as it did. `undo_dir` (new) keeps what undo_append restores."""
    m = ModelFile(path)
    if name in m.sections or len(name.encode()) >= 64:
        raise ValueError(f"{path}: cannot add a section named {name}")
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    with open(path, "r+b") as f:
        head = f.read(HEADER_BYTES)
        magic, version, n, file_bytes, part_index, part_count, pack_id, flags, reserved = HEADER.unpack_from(head, 0)
        if n + 1 > MAX_SECTIONS:
            raise ValueError(f"{path}: the section table is full")
        if version != VERSION:
            raise ValueError(f"{path}: append_section only supports single-file version {VERSION}")
        if os.path.getsize(path) != file_bytes:
            raise ValueError(f"{path}: {os.path.getsize(path)} bytes, its table says {file_bytes}")
        if not m.verify("meta"):
            raise ValueError(f"{path}: its meta section does not match its hash")
        old_off, old_size = m.section("meta")
        os.makedirs(undo_dir)
        with open(os.path.join(undo_dir, "header.bin"), "wb") as u:
            u.write(head)
            _sync(u)
        with open(os.path.join(undo_dir, "meta.bin"), "wb") as u:
            u.write(m.read("meta"))
            _sync(u)

        committed = False
        header_touched = False
        try:
            off = _align(file_bytes)
            f.seek(file_bytes)
            _write_zeros(f, off - file_bytes)
            h = hashlib.sha256()
            size = 0
            with open(src, "rb") as s:
                while b := s.read(COPY_CHUNK):
                    h.update(b)
                    f.write(b)
                    size += len(b)
            meta_off = _align(off + size)
            _write_zeros(f, meta_off - (off + size))
            f.write(new_meta)
            end = meta_off + len(new_meta)
            _sync(f)

            table = [(k, v[0], v[1], v[2]) for k, v in m.sections.items() if k != "meta"]
            table += [(name, off, size, h.digest()), ("meta", meta_off, len(new_meta), hashlib.sha256(new_meta).digest())]
            new_head = HEADER.pack(magic, version, len(table), end, part_index, part_count, pack_id, flags, reserved)
            new_head += b"".join(_pack_entry(k, o, b, d, 0) for k, o, b, d in table)
            header_touched = True
            f.seek(0)
            f.write(new_head + b"\0" * (HEADER_BYTES - len(new_head)))
            _sync(f)
            committed = True
        except BaseException:
            if not committed:
                try:
                    if header_touched:
                        f.seek(0)
                        f.write(head)
                    f.truncate(file_bytes)
                    _sync(f)
                except OSError:
                    pass
            raise

        f.seek(old_off)
        _write_zeros(f, old_size)
        _sync(f)


def undo_append(path: str, undo_dir: str) -> None:
    """Restores the file append_section changed, bit for bit."""
    with open(os.path.join(undo_dir, "header.bin"), "rb") as u:
        head = u.read()
    with open(os.path.join(undo_dir, "meta.bin"), "rb") as u:
        old_meta = u.read()
    if len(head) != HEADER_BYTES:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    magic, version, n, file_bytes, *_ = HEADER.unpack_from(head, 0)
    if magic != MAGIC or version != VERSION or n > MAX_SECTIONS:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    old_sections: dict[str, tuple[int, int, bytes]] = {}
    for i in range(n):
        raw_name, off, size, digest, *_ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
        old_sections[raw_name.rstrip(b"\0").decode()] = (off, size, digest)
    if "meta" not in old_sections:
        raise ValueError(f"{undo_dir}: not what append_section kept")
    old_off, old_size, old_digest = old_sections["meta"]
    if old_off + old_size > file_bytes or len(old_meta) != old_size or hashlib.sha256(old_meta).digest() != old_digest:
        raise ValueError(f"{undo_dir}: meta.bin does not match header.bin")
    cur = ModelFile(path)
    for k, v in old_sections.items():
        if k != "meta" and cur.sections.get(k) != v:
            raise ValueError(f"{path}: does not match {undo_dir} (section {k})")
    if cur.sections != old_sections:
        if len(cur.sections) != len(old_sections) + 1 or "meta" not in cur.sections or cur.section("meta")[0] < file_bytes:
            raise ValueError(f"{path}: does not match {undo_dir}")
    if os.path.getsize(path) < file_bytes:
        raise ValueError(f"{path}: shorter than {undo_dir}'s recorded size ({file_bytes})")
    with open(path, "r+b") as f:
        f.seek(old_off)
        f.write(old_meta)
        _sync(f)
        f.seek(0)
        f.write(head)
        _sync(f)
        f.truncate(file_bytes)
        _sync(f)


class ModelFile:
    def __init__(self, path: str, versions: tuple[int, ...] = (VERSION, VERSION_V3)):
        self.path = path
        actual, head = _read_header(path)
        magic, version, n, file_bytes, part_index, part_count, pack_id, flags, reserved = HEADER.unpack_from(head, 0)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a .basalt model file")
        if version not in versions:
            hint = f"; upgrade it with {MIGRATION}" if version < VERSION else ""
            raise ValueError(f"{path}: .basalt version {version}, this build reads version {VERSION} or {VERSION_V3}{hint}")
        self.version = version
        self.file_bytes = file_bytes
        if actual < file_bytes:
            raise ValueError(f"{path}: truncated ({actual} of {file_bytes} bytes)")
        if n > MAX_SECTIONS or file_bytes < HEADER_BYTES:
            raise ValueError(f"{path}: invalid .basalt section table")

        raw_entries = [ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size) for i in range(n)]
        self.sections: dict[str, tuple[int, int, bytes]] = {}
        self.section_paths: dict[str, str] = {}
        self.section_parts: dict[str, int] = {}

        if version < VERSION_V3:
            self.part_paths = [os.path.abspath(path)]
            self.part_count = 1
            self.total_bytes = file_bytes
            self.is_manifest = False
            for name, off, size, digest, _pidx, _eflags, _eres in raw_entries:
                key = name.rstrip(b"\0").decode()
                if not key or not name.endswith(b"\0") or "\0" in key or key in self.sections:
                    raise ValueError(f"{path}: invalid or duplicate section name")
                if off < HEADER_BYTES or off % SECTION_ALIGN or off + size > file_bytes:
                    raise ValueError(f"{path}: section {key} outside file or misaligned")
                if key == "meta" and (not size or size > 64 << 20):
                    raise ValueError(f"{path}: invalid metadata size")
                self.sections[key] = (off, size, digest)
                self.section_paths[key] = self.path
                self.section_parts[key] = 1
            end = HEADER_BYTES
            for off, size, _ in sorted(self.sections.values()):
                if size and off < end:
                    raise ValueError(f"{path}: overlapping .basalt sections")
                end = max(end, off + size)
            return

        # ---- Basalt v3: composite manifest sidecar or sibling multi-part pack
        if not 1 <= part_index <= part_count <= MAX_SECTIONS:
            raise ValueError(f"{path}: invalid v3 part_index/part_count ({part_index}/{part_count})")
        if part_index != 1:
            raise ValueError(f"{path}: part {part_index} of {part_count}; open part 1")
        if (flags & ~V3_FLAG_PARTS_MANIFEST) or any(reserved):
            raise ValueError(f"{path}: unsupported v3 header flags or non-zero reserved bytes")

        self.is_manifest = bool(flags & V3_FLAG_PARTS_MANIFEST)
        self.part_count = part_count
        self.part_paths = [""] * part_count
        self.part_paths[0] = self.path
        part_sizes = [0] * part_count
        part_sizes[0] = file_bytes
        ext_tables: list[list[tuple[str, int, int, bytes]]] = [[] for _ in range(part_count)]

        if self.is_manifest:
            parts_entry = None
            for entry in raw_entries:
                key = entry[0].rstrip(b"\0").decode()
                if key == "parts":
                    if parts_entry is not None:
                        raise ValueError(f"{path}: duplicate 'parts' manifest section")
                    parts_entry = entry
            if (parts_entry is None or parts_entry[4] > 1 or parts_entry[1] < HEADER_BYTES
                    or parts_entry[1] % SECTION_ALIGN or not 0 < parts_entry[2] <= (1 << 20)
                    or parts_entry[1] + parts_entry[2] > file_bytes):
                raise ValueError(f"{path}: missing or invalid local 'parts' manifest section")
            with open(path, "rb") as f:
                f.seek(parts_entry[1])
                raw_manifest = f.read(parts_entry[2])
            if len(raw_manifest) != parts_entry[2] or hashlib.sha256(raw_manifest).digest() != parts_entry[3]:
                raise ValueError(f"{path}: 'parts' manifest SHA-256 mismatch")
            mj = json.loads(raw_manifest, object_pairs_hook=_unique_keys)
            if (not isinstance(mj, dict) or type(mj.get("version")) is not int or mj["version"] != 1
                    or not isinstance(mj.get("parts"), list) or len(mj["parts"]) != part_count - 1):
                raise ValueError(f"{path}: unsupported 'parts' manifest schema")
            base_dir = os.path.realpath(os.path.dirname(os.path.abspath(path)))
            for item in mj["parts"]:
                if not isinstance(item, dict):
                    raise ValueError(f"{path}: invalid entry in 'parts' manifest")
                pnum = item.get("part")
                rpath = item.get("path")
                tbytes = item.get("file_bytes")
                tsha = item.get("header_sha256")
                if (type(pnum) is not int or not 2 <= pnum <= part_count or self.part_paths[pnum - 1]
                        or not isinstance(rpath, str) or not rpath or "\0" in rpath
                        or type(tbytes) is not int or tbytes < HEADER_BYTES
                        or not isinstance(tsha, str) or not _HEX64.fullmatch(tsha)):
                    raise ValueError(f"{path}: malformed part descriptor in 'parts' manifest")
                if ".." in rpath.replace("\\", "/").split("/"):
                    raise ValueError(f"{path}: path traversal rejected in 'parts' manifest")
                candidate = os.path.join(base_dir, rpath)
                resolved = os.path.realpath(candidate)
                if not os.path.isabs(rpath) and not _within_dir(resolved, base_dir):
                    raise ValueError(f"{path}: relative part path escapes directory: {rpath}")
                if os.path.normcase(os.path.abspath(candidate)) != os.path.normcase(resolved):
                    raise ValueError(f"{path}: symlink in 'parts' manifest: {rpath}")
                if not os.path.isfile(resolved):
                    raise ValueError(f"{path}: missing or invalid referenced part: {rpath}")
                t_actual, t_head = _read_header(resolved)
                if t_actual < tbytes:
                    raise ValueError(f"{resolved}: truncated referenced part")
                if hashlib.sha256(t_head).hexdigest() != tsha:
                    raise ValueError(f"{resolved}: referenced source header SHA-256 mismatch (source changed)")
                t_magic, t_ver, t_n, t_fbytes, *_ = HEADER.unpack_from(t_head, 0)
                if (t_magic != MAGIC or t_ver not in (VERSION, VERSION_V3) or t_n > MAX_SECTIONS
                        or t_fbytes < HEADER_BYTES or t_actual < t_fbytes or t_fbytes != tbytes):
                    raise ValueError(f"{resolved}: invalid or mismatched referenced .basalt header")
                for j in range(t_n):
                    ename, eoff, esize, edigest, ep, *_ = ENTRY.unpack_from(t_head, HEADER.size + j * ENTRY.size)
                    if t_ver == VERSION_V3 and ep > 1:
                        continue  # Only local bytes can be referenced through this header.
                    ekey = ename.rstrip(b"\0").decode()
                    if not ekey or not ename.endswith(b"\0") or "\0" in ekey:
                        raise ValueError(f"{resolved}: invalid section name in referenced .basalt")
                    ext_tables[pnum - 1].append((ekey, eoff, esize, edigest))
                self.part_paths[pnum - 1] = resolved
                part_sizes[pnum - 1] = t_fbytes
            self.total_bytes = file_bytes
        elif part_count > 1:
            m = _PART1_RE.match(os.path.basename(path))
            if not m:
                raise ValueError(f"{path}: multi-part v3 part 1 filename must end in -01.basalt (or -001.basalt, ...)")
            base_dir = os.path.dirname(os.path.abspath(path))
            prefix, digits, ext = m.group(1), m.group(2), m.group(3)
            width = len(digits)
            total = file_bytes
            for p in range(2, part_count + 1):
                sib = os.path.join(base_dir, f"{prefix}{p:0{width}d}{ext}")
                if not os.path.isfile(sib):
                    raise ValueError(f"{sib}: missing")
                s_actual, s_head = _read_header(sib)
                s_magic, s_ver, s_n, s_fbytes, s_pidx, s_pcnt, s_pid, s_flags, s_res = HEADER.unpack_from(s_head, 0)
                if (s_magic != MAGIC or s_ver != VERSION_V3 or s_pidx != p
                        or s_pcnt != part_count or s_pid != pack_id or s_flags != 0 or any(s_res)):
                    raise ValueError(f"{sib}: not this pack")
                if s_fbytes < HEADER_BYTES or s_actual < s_fbytes:
                    raise ValueError(f"{sib}: truncated")
                if s_n > MAX_SECTIONS:
                    raise ValueError(f"{sib}: invalid section table in part {p}")
                for j in range(s_n):
                    ename, eoff, esize, edigest, *_ = ENTRY.unpack_from(s_head, HEADER.size + j * ENTRY.size)
                    ekey = ename.rstrip(b"\0").decode()
                    ext_tables[p - 1].append((ekey, eoff, esize, edigest))
                self.part_paths[p - 1] = sib
                part_sizes[p - 1] = s_fbytes
                total += s_fbytes
            self.total_bytes = total
        else:
            self.total_bytes = file_bytes

        per_part_spans: dict[int, list[tuple[int, int]]] = {}
        for name, off, size, digest, pidx, eflags, eres in raw_entries:
            key = name.rstrip(b"\0").decode()
            if not key or not name.endswith(b"\0") or "\0" in key or key in self.sections:
                raise ValueError(f"{path}: invalid or duplicate section name")
            if eflags or any(eres):
                raise ValueError(f"{path}: unsupported flags or non-zero reserved bytes in section {key}")
            sec_part = 1 if pidx == 0 else pidx
            if not 1 <= sec_part <= part_count or not self.part_paths[sec_part - 1]:
                raise ValueError(f"{path}: section {key} references undeclared part {sec_part}")
            pbytes = part_sizes[sec_part - 1]
            if off < HEADER_BYTES or off % SECTION_ALIGN or off + size > pbytes:
                raise ValueError(f"{path}: section {key} outside part {sec_part} or misaligned")
            if sec_part >= 2:
                table = ext_tables[sec_part - 1]
                if self.is_manifest:
                    if (key, off, size, digest) not in table:
                        raise ValueError(f"{path}: external section {key} does not match any section in {self.part_paths[sec_part - 1]}")
                else:
                    if not any(tn == key and to == off and ts == size and td == digest for tn, to, ts, td in table):
                        raise ValueError(f"{path}: section {key} disagrees with part {sec_part}")
            if key == "meta" and (not size or size > 64 << 20):
                raise ValueError(f"{path}: invalid metadata size")
            self.sections[key] = (off, size, digest)
            self.section_paths[key] = self.part_paths[sec_part - 1]
            self.section_parts[key] = sec_part
            if size:
                per_part_spans.setdefault(sec_part, []).append((off, off + size))
        for sp, spans in per_part_spans.items():
            end = HEADER_BYTES
            for start, stop in sorted(spans):
                if start < end:
                    raise ValueError(f"{path}: overlapping .basalt sections in part {sp}")
                end = max(end, stop)

    def names(self) -> list[str]:
        return list(self.sections)

    def section(self, name: str) -> tuple[int, int]:
        off, size, _ = self.sections[name]
        return off, size

    def section_location(self, name: str) -> tuple[str, int, int]:
        off, size, _ = self.sections[name]
        return self.section_paths[name], off, size

    def read(self, name: str) -> bytes:
        fpath, off, size = self.section_location(name)
        with open(fpath, "rb") as f:
            f.seek(off)
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"{fpath}: truncated section {name}")
            return data

    def verify(self, name: str) -> bool:
        off, size, digest = self.sections[name]
        fpath = self.section_paths[name]
        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            f.seek(off)
            left = size
            while left > 0:
                b = f.read(min(COPY_CHUNK, left))
                if not b:
                    return False
                h.update(b)
                left -= len(b)
        return h.digest() == digest
