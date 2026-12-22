"""Build a `.basalt` v2 model pack directly from a FITQ 1.0 model folder or `.fitq` file.

Supports:
  1. MoE architectures (`qwen4exp` / Qwen3.8-Flash-Next / Qwen4-MoE / Qwen4-35B-A3B):
     - Routed experts kept in **native FITQ trellis blobs** (`FitqExpertHeader`, types 200..207), supporting
       all 7 FITQ code types (`t2`..`t6`), `plain8`, variable Hadamard rotations (`rot_in <= 4096`, `rot_out <= 128`),
       and per-expert mixed code widths within a layer!
     - N-gram / PLE tables (`role == "table"`) kept in **native FITQ rows** (`FITQR_T2..T6`, `FITQR_INT8ROW`,
       types 210..217) with exact `unit` stored in `gguf_kv["qwen4exp.ple.fitq_unit"]`.
     - Dense projections decoded in fp64 (§7.4) and quantized once to Q6_K / Q8_0 (or BF16 / F32 for norms & gates).
     - Works BOTH standalone (`--fitq DIR --out MODEL.basalt`, reading `config.json` and tokenizer files from DIR)
       AND with `--sections-from BASE.basalt` (inheriting vision/drafter sections from BASE).
  2. Dense Qwen3.5 / Qwen3.8 architectures (`qwen35`):
     - Standalone `--fitq DIR --out MODEL.basalt`: converts FITQ projections to `Q8_0` (native `dense` stack),
       embeddings/a/b to `BF16`, norms to `F32` with `+1` fold, and packs tokenizer + metadata directly.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import fitq as F
import model_sections as S
import qwen4moe_spec as Q4

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, ModelWriter, Stream, TENSOR_ALIGN  # noqa: E402


class FitqCheckpoint:
    """Adapter exposing a FITQ 1.0 folder/file with the interface `checkpoint.CheckpointDense` expects."""

    def __init__(self, path_or_dir, *, verify_payload: bool = False):
        self.ff = F.FitqFile(path_or_dir, verify_payload=verify_payload)
        self.dir = self.ff.folder
        self.path = self.ff.path
        self.shards = [self.ff.path]

        cfg_path = self.dir / "config.json"
        if cfg_path.is_file():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            model_meta = self.ff.meta.get("model") or {}
            if not isinstance(model_meta.get("config"), dict):
                raise S.ConvertError(f"{self.dir}: missing config.json and meta.model.config in {self.path.name}")
            self.config = model_meta["config"]
        self.text = self.config.get("text_config", self.config)

        # Build checkpoint-style tensor table for non-sign, non-expert tensors
        self.names = self.ff.names
        self.layer_prefix = self.names["layers"]
        self.experts_sub = self.names["experts"]
        self.t: dict[str, tuple] = {}
        self.order: list[str] = []

        exp_pat = re.compile(
            r"^" + re.escape(self.layer_prefix) + r"(\d+)\." + re.escape(self.experts_sub) + r"\.(\d+)\.(gate_up|down)$"
        )
        self.expert_records: dict[tuple[int, int, str], str] = {}
        self.table_records: list[str] = []

        for name, rec in self.ff.tensors.items():
            kind = rec["kind"]
            if kind == "signs":
                continue
            m = exp_pat.fullmatch(name)
            if m:
                self.expert_records[(int(m.group(1)), int(m.group(2)), m.group(3))] = name
                continue
            if rec.get("role") == "table" or ".ngram_embedding.shard_" in name:
                self.table_records.append(name)
                continue
            if rec.get("role") in ("vision", "mtp", "drafter") or name.startswith(("model.visual.", "mtp.")):
                continue

            shape = list(rec["shape"])
            if kind == "exact":
                dt = rec["dtype"]
                off, nb = self.ff.part_file_offset(name, "data")
            elif kind in ("packed", "plain8"):
                dt = "FITQ"
                off, nb = self.ff.part_file_offset(name, "u8" if kind == "plain8" else "streams")
            elif kind in ("int8row", "packedrow"):
                dt = "FITQROW"
                off, nb = self.ff.part_file_offset(name, "u8" if kind == "int8row" else "streams")
            else:
                raise S.ConvertError(f"{name}: unsupported FITQ storage kind {kind!r}")
            self.t[name] = (self.path, off, dt, shape, nb)
            self.order.append(name)

    def values(self, name: str) -> np.ndarray:
        rec = self.ff.tensors[name]
        kind = rec["kind"]
        if kind in ("packed", "plain8"):
            return self.ff.decode_original(name)
        if kind in ("int8row", "packedrow"):
            return self.ff.decode_table_rows(name)
        if kind == "exact":
            return self.ff.decode_exact_f32(name)
        raise S.ConvertError(f"{name}: cannot decode FITQ kind {kind!r}")


def _pack_expert_job(args):
    fitq_path, items, layer_gu_type, layer_d_type, n_embd, n_ff = args
    ff = F.FitqFile(fitq_path, verify_payload=False)
    out = []
    for gu_name, d_name in items:
        out.append(F.pack_fitq_expert_blob(ff, gu_name, d_name, layer_gu_type, layer_d_type, n_embd, n_ff))
    return b"".join(out)


class FitqExperts:
    """Packs FITQ routed experts into Basalt's `experts` section with native FitqExpertHeader blobs."""

    def __init__(self, ck: FitqCheckpoint):
        tc = ck.text
        self.ck = ck
        self.n_layers = int(tc["num_hidden_layers"])
        self.n_expert = int(tc["num_experts"])
        self.h = int(tc["hidden_size"])
        self.ff = int(tc["moe_intermediate_size"])
        if self.h % 16 or self.ff % 16:
            raise S.ConvertError(f"FITQ expert widths {self.h} x {self.ff} must be multiples of 16")

        self.entries: list[list[tuple[str, str]]] = []
        self.layout: list[tuple[int, int, int, int, int]] = []
        self.code_hist: dict[str, int] = {}
        offset = 0

        for l in range(self.n_layers):
            layer_pairs: list[tuple[str, str]] = []
            max_gu_type = F.FITQ_TYPE_BASE
            max_d_type = F.FITQ_TYPE_BASE
            for e in range(self.n_expert):
                gu_name = ck.expert_records.get((l, e, "gate_up"))
                d_name = ck.expert_records.get((l, e, "down"))
                if gu_name is None or d_name is None:
                    raise S.ConvertError(f"missing FITQ routed expert layer {l} expert {e}")
                r_gu = ck.ff.tensors[gu_name]
                r_d = ck.ff.tensors[d_name]
                if list(r_gu["shape"]) != [2 * self.ff, self.h]:
                    raise S.ConvertError(f"{gu_name}: shape {r_gu['shape']}, expected {[2 * self.ff, self.h]}")
                if list(r_d["shape"]) != [self.h, self.ff]:
                    raise S.ConvertError(f"{d_name}: shape {r_d['shape']}, expected {[self.h, self.ff]}")
                t_gu = F.type_id_for_record(r_gu)
                t_d = F.type_id_for_record(r_d)
                max_gu_type = max(max_gu_type, t_gu)
                max_d_type = max(max_d_type, t_d)
                k_gu = r_gu["code"] if r_gu["kind"] == "packed" else "plain8"
                k_d = r_d["code"] if r_d["kind"] == "packed" else "plain8"
                self.code_hist[f"gu:{k_gu}"] = self.code_hist.get(f"gu:{k_gu}", 0) + 1
                self.code_hist[f"d:{k_d}"] = self.code_hist.get(f"d:{k_d}", 0) + 1
                layer_pairs.append((gu_name, d_name))

            _, blob = F.fitq_expert_blob_plan(max_gu_type, max_d_type, self.h, self.ff)
            self.entries.append(layer_pairs)
            self.layout.append((l, max_gu_type, max_d_type, offset, blob))
            offset += blob * self.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = (
            f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {self.n_expert}, total {self.total}); "
            "FITQ 1.0 native experts (types 200..207), self-contained FitqExpertHeader blobs\n"
        )
        return (head + "".join("%d %d %d %d %d\n" % x for x in self.layout)).encode("utf-8")

    def jobs(self, group: int = 32):
        for l in range(self.n_layers):
            _, gu_type, d_type, _, _ = self.layout[l]
            for s in range(0, self.n_expert, group):
                yield (str(self.ck.path), self.entries[l][s:s + group], gu_type, d_type, self.h, self.ff)

    def chunks(self, pool, group: int = 32, depth: int = 32):
        if pool is None:
            for job in self.jobs(group):
                yield _pack_expert_job(job)
        else:
            for b in S.bounded_imap(pool, _pack_expert_job, self.jobs(group), depth):
                yield b


class FitqPleTable:
    """Native FITQ n-gram / PLE table (`packedrow` or `int8row`) streamed into Basalt's `gguf` section."""

    def __init__(self, ck: FitqCheckpoint):
        self.ck = ck
        shards = sorted(
            ck.table_records,
            key=lambda s: int(re.search(r"shard_(\d+)", s).group(1)) if re.search(r"shard_(\d+)", s) else 0,
        )
        if not shards:
            raise S.ConvertError("FITQ file has no n-gram table shards")
        self.shards = shards
        first = ck.ff.tensors[shards[0]]
        self.kind = first["kind"]
        self.type_id = F.row_type_id_for_record(first)
        if self.kind == "int8row":
            self.type_name = "FITQR_INT8ROW"
            self.unit = 1.0
            self.dim = int(first["shape"][1])
            self.row_bytes = 2 + self.dim
        elif self.kind == "packedrow":
            ct = F.CODE_TYPES[first["code"]]
            self.type_name = f"FITQR_{ct.name.upper()}"
            self.unit = float(first["unit"])
            self.dim = int(first["shape"][1])
            self.row_bytes = 2 + 4 * F.row_words(self.dim, ct)
        else:
            raise S.ConvertError(f"unsupported FITQ n-gram table kind: {self.kind!r}")

        self.rows = 0
        for s in shards:
            rec = ck.ff.tensors[s]
            if rec["kind"] != self.kind or int(rec["shape"][1]) != self.dim:
                raise S.ConvertError(f"{s}: inconsistent n-gram shard kind/width")
            if self.kind == "packedrow" and (rec["code"] != first["code"] or float(rec["unit"]) != self.unit):
                raise S.ConvertError(f"{s}: inconsistent packedrow code/unit across n-gram shards")
            self.rows += int(rec["shape"][0])
        self.nbytes = self.rows * self.row_bytes

    def stream(self) -> Stream:
        def _gen():
            for s in self.shards:
                yield from self.ck.ff.iter_packed_table_rows(s)
        return Stream(self.nbytes, _gen())


def _fitq_dense_job(args):
    fitq_path, src_name, row0, rows, how, index, ty = args
    ff = F.FitqFile(fitq_path, verify_payload=False)
    rec = ff.tensors[src_name]
    kind = rec["kind"]
    if kind in ("int8row", "packedrow"):
        x = ff.decode_table_rows(src_name, row0, row0 + rows)
    elif kind in ("packed", "plain8"):
        x = ff.decode_original(src_name)
        if how == "id":
            x = x[row0:row0 + rows]
        elif how == "all_rows":
            x = x[index]
        elif how == "all_cols":
            x = x[:, index]
    else:
        x = ff.decode_exact_f32(src_name)
        if how == "id":
            x = x[row0:row0 + rows]
        elif how == "all_rows":
            x = x[index]
        elif how == "all_cols":
            x = x[:, index]
    if not np.isfinite(x).all():
        return f"{src_name}: non-finite decoded value"
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    return S.q6_k(x) if ty == "Q6_K" else S.q8_0(x)


class FitqDense(C.CheckpointDense):
    """`checkpoint.CheckpointDense` backed by a `FitqCheckpoint` (decodes FITQ tensors once in fp64)."""

    def __init__(self, ck: FitqCheckpoint, q6k: bool = True):
        self.rounded: dict[str, int] = {}
        super().__init__(ck, q6k=q6k)

    def _source(self, name, dt, shape, f32=False):
        return None, dt.lower()

    def _mat_type(self, key, ne) -> str:
        rec = self.ck.ff.tensors.get(key)
        if rec is not None and rec["kind"] == "plain8":
            return "Q8_0"
        return super()._mat_type(key, ne)

    def bytes(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        if t.type_name != "BF16":
            return super().bytes(name)
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name}: non-finite value")
        u = np.ascontiguousarray(x, dtype="<f4").view(np.uint32)
        inexact = int(np.count_nonzero(u & 0xFFFF))
        if inexact:
            self.rounded[name] = inexact
        out = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
        return np.frombuffer(out.tobytes(), dtype=np.uint8)

    def jobs(self, name: str):
        t = self.tensors[name]
        rec = self.ck.ff.tensors[t.src]
        ne0, ne1 = t.ne
        if rec["kind"] in ("int8row", "packedrow"):
            for r in range(0, ne1, 4096):
                yield (str(self.ck.path), t.src, r, min(4096, ne1 - r), "id", None, t.type_name)
            return
        if t.how == "id":
            # Full matrix decoded once per job (fast for typical <=16K rows; chunk large output heads)
            yield (str(self.ck.path), t.src, 0, ne1, "id", None, t.type_name)
        elif t.how in ("vrows", "zrows"):
            first = self.gdn_first if t.how == "vrows" else 0
            yield (str(self.ck.path), t.src, 0, ne1, "all_rows",
                   C._index(t.how, ne1, first, self.gdn[1], self.gdn[0], self.gdn[2]), t.type_name)
        elif t.how == "vcols":
            yield (str(self.ck.path), t.src, 0, ne1, "all_cols",
                   C._index(t.how, ne0, 0, self.gdn[1], self.gdn[0], self.gdn[2]), t.type_name)
        else:
            raise S.ConvertError(f"{name}: unsupported FITQ transform {t.how!r}")

    def chunks(self, name: str, pool, depth: int = 16):
        if pool is None:
            for job in self.jobs(name):
                b = _fitq_dense_job(job)
                if isinstance(b, str):
                    raise S.ConvertError(b)
                yield b
            return
        for b in S.bounded_imap(pool, _fitq_dense_job, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


def convert_fitq_to_basalt(fitq_path: str | pathlib.Path, out_path: str | pathlib.Path, *,
                           sections_from: str | pathlib.Path | None = None,
                           dense_q8_0: bool = False,
                           name: str | None = None,
                           workers: int = 8,
                           force: bool = False,
                           verify_payload: bool = False) -> None:
    """Convert a FITQ 1.0 folder/file into a runnable `.basalt` v2 pack."""
    out = pathlib.Path(out_path)
    if out.exists() and not force:
        raise S.ConvertError(f"{out} exists (use --force to overwrite)")
    ck = FitqCheckpoint(fitq_path, verify_payload=verify_payload)
    base = ModelFile(str(sections_from)) if sections_from else None
    base_meta = json.loads(base.read("meta")) if base is not None else {}
    q6k = not dense_q8_0

    is_moe = bool(ck.expert_records)
    experts = FitqExperts(ck) if is_moe else None
    dense_src = FitqDense(ck, q6k=q6k)
    dense = S.Dense(dense_src, False)
    ple = FitqPleTable(ck) if ck.table_records else None

    if base is not None:
        kv = dict(base_meta.get("gguf_kv", {}))
    else:
        kv = C.model_kv(ck, 18 if q6k else 7, name)

    if ple is not None:
        arch = kv.get("general.architecture", "qwen4exp")
        kv[f"{arch}.ple.fitq_unit"] = float(ple.unit)
        # Populate PLE hash constants from exact table_const tensors if absent
        for suffix, key in (("layer_multipliers", "layer_multipliers"),
                            ("ngram_heads_offsets", "head_offsets"),
                            ("ngram_heads_vocab_sizes", "head_vocab_sizes")):
            if f"{arch}.ple.{key}" not in kv:
                match = [k for k in ck.ff.tensors if k.endswith(suffix)]
                if match:
                    raw = ck.ff.read_part(match[0], "data")
                    kv[f"{arch}.ple.{key}"] = [int(v) for v in np.frombuffer(raw, dtype="<i8")]

    if name:
        kv["general.name"] = name
    kv["general.file_type"] = 18 if any(t.type_name == "Q6_K" for t in dense_src.tensors.values()) else 7

    t0 = time.time()
    partial, w = S.stage_pack(out)
    ok = False
    try:
        pool = multiprocessing.Pool(workers) if workers > 1 else None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                if base is not None:
                    replaced = {"experts", "experts.layout", "meta", "dense", "dense.index", "gguf", "hc8"}
                    for sname in base.names():
                        if sname not in replaced:
                            off, sz = base.section(sname)
                            w.add_file(sname, str(sections_from), off, sz)
                else:
                    import tokenizer
                    tokenizer.extract_metadata(kv, pathlib.Path(tmp))
                    for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                        w.add_file(f"tokenizer/{p.name}", str(p))

                w.add_chunks("dense", dense.chunks())
                w.add_bytes("dense.index", dense.index_text())
                if experts is not None:
                    w.add_chunks("experts", experts.chunks(pool))
                    w.add_bytes("experts.layout", experts.layout_text())

                parts = []
                names = list(dense_src.tensors)
                for n, info in dense_src.tensors.items():
                    if info.type_name in ("Q8_0", "Q6_K"):
                        parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                    else:
                        parts.append(dense_src.bytes(n).tobytes())
                if ple is not None:
                    parts.append(ple.stream())
                    names.append("per_layer_token_embd.weight")
                offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))

                # Build hc8 section when hyper-connection tensors are present
                import hc8 as H
                w.f.flush()
                at = {e[0]: (e[1], e[2]) for e in w.entries}
                if "dense.index" in at:
                    with open(w.path, "rb") as hf:
                        def _read_sec(sec_name, off, n):
                            base_off = at[sec_name][0]
                            hf.seek(base_off + off)
                            return hf.read(n)
                        didx = _read_sec("dense.index", 0, at["dense.index"][1])
                        midx = _read_sec("mtp/dense.index", 0, at["mtp/dense.index"][1]) if "mtp/dense.index" in at else None
                        hc8_bytes = H.section(_read_sec, didx, midx)
                    if hc8_bytes:
                        w.add_bytes("hc8", hc8_bytes)

                tensors = {
                    n: {"type": i.type_name, "type_id": i.type_id, "shape": [int(d) for d in i.ne],
                        "bytes": i.expected_bytes(), "offset": offs[n]}
                    for n, i in dense_src.tensors.items()
                }
                if ple is not None:
                    tensors["per_layer_token_embd.weight"] = {
                        "type": ple.type_name,
                        "type_id": ple.type_id,
                        "shape": [ple.dim, ple.rows],
                        "bytes": ple.nbytes,
                        "offset": offs["per_layer_token_embd.weight"],
                    }

                meta = {
                    "format": "basalt",
                    "version": 2,
                    "name": name or f"{ck.dir.name} FITQ",
                    "gguf_kv": kv,
                    "tensors": tensors,
                    "conversions": {"compat_bf16": False, "tensors": []},
                    **({k: base_meta[k] for k in ("license", "mtp", "dflash2", "vision") if k in base_meta}
                       if base is not None else {}),
                    "fitq": {
                        "file": ck.path.name,
                        "snapshot": ck.ff.meta.get("snapshot", "1.0"),
                        "weights_sha256": ck.ff.meta.get("weights_sha256"),
                        "signature": ck.ff.meta.get("signature"),
                        "experts": experts.code_hist if experts is not None else {},
                        "ple": {"type": ple.type_name, "unit": ple.unit, "rows": ple.rows} if ple is not None else None,
                    },
                }
                w.add_bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
                w.close()
                S.publish_pack(partial, out, force)
                ok = True
                print(
                    f"done: {len(w.entries)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, "
                    f"{time.time() - t0:.1f} s -> {out}",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
