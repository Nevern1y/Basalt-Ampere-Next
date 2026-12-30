"""Pack Muse Glimmer 1.5 GGUFs. Keep the text and draft projections in their source block formats."""
import hashlib
import json
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

import checkpoint_museglimmer as MG
import ggufq
import model_sections as S
from gguf_reader import GGUFFile
from model_file import HEADER_BYTES, TENSOR_ALIGN, VERSION_V3, ModelFile, ModelWriter, Stream, _unique_keys

AIT2 = 128
S4G64 = 152
ATX = {128, 129, 130, 131, 155, 157}
TEXT = {6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 40, 42} | ATX
DRAFT = {2, 8, 12, 13, 14, 30}
FINGERPRINT = "fingerprint_sha256_first_last_64mib_and_size"
A = "museglimmer."
COMMON_TOKENIZER_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_sep_token",
    "tokenizer.chat_template",
    "tokenizer.ggml.eot_token_id",
)
DFLASH_KEYS = {
    "dflash.block_count",
    "dflash.context_length",
    "dflash.embedding_length",
    "dflash.feed_forward_length",
    "dflash.attention.head_count",
    "dflash.attention.head_count_kv",
    "dflash.attention.causal",
    "dflash.rope.freq_base",
    "dflash.attention.layer_norm_rms_epsilon",
    "dflash.attention.key_length",
    "dflash.attention.value_length",
    "dflash.block_size",
    "dflash.conv_kernel_size",
    "dflash.conv_group_size",
    "dflash.selector_rank",
    "dflash.selector_top_k",
    "dflash.target_layers",
    "dflash.attention.sliding_window",
    "dflash.attention.sliding_window_pattern",
}


def _check_output(out, sources):
    check(not out.is_symlink(), f"refusing symlink output: {out}")
    if out.exists():
        for path in sources:
            check(not out.samefile(path), f"refusing to replace source: {path}")


def _source_record(path, fingerprint, full=False):
    record = {"path": path.name, "size": path.stat().st_size, FINGERPRINT: fingerprint(path)}
    if full:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(8 << 20):
                digest.update(block)
        record["sha256"] = digest.hexdigest()
    return record


def _base_record(path, fingerprint):
    with path.open("rb") as f:
        head = f.read(HEADER_BYTES)
    return dict(_source_record(path, fingerprint), header_sha256=hashlib.sha256(head).hexdigest())


def check(ok, message):
    if not ok:
        raise S.ConvertError(message)


def neox(x, hd):
    """ggml interleaves rotary pairs. Restore the two halves per head, moving whole rows."""
    return x.reshape(-1, hd // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


class Source:
    def __init__(self, path, arch):
        g = GGUFFile(Path(path), strict=True)
        self.meta_types = g.meta_types
        self.path, self.kv, self.start = g.path, g.metadata, g.data_start
        self.ts = {t.name: t for t in g.tensors}
        check(self.kv.get("general.architecture") == arch and len(self.ts) == len(g.tensors),
              f"{path}: expected {arch} with unique tensor names")
        size = self.path.stat().st_size
        end = 0
        for t in sorted(g.tensors, key=lambda t: t.offset):
            n = t.expected_bytes()
            check(n and self.start + t.offset + n <= size, f"{path}: unsupported or truncated {t.name} ({t.type_name})")
            check(t.offset >= end, f"{path}: overlapping tensor {t.name}")
            check(t.offset % g.alignment == 0, f"{path}: misaligned tensor {t.name}")
            end = t.offset + n
            if t.type_id in ATX:
                k_align = 512 if t.type_id in (128, 129, 130) else 256
                check(len(t.shape) == 2 and t.shape[1] % 16 == 0 and t.shape[0] % k_align == 0,
                      f"{path}: {t.name} needs whole ATX slabs and H256 groups")
            elif t.type_id == S4G64:
                check(arch == "dflash" and t.name.endswith((".attn_conv_proj.weight", ".ffn_conv_proj.weight")),
                      f"{path}: unexpected S4G64 role {t.name}")
                check(len(t.shape) == 2 and t.shape[1] % 16 == 0 and t.shape[0] % 64 == 0,
                      f"{path}: {t.name}: partial group or slab (S4G64 needs 16-row slabs and K%64==0)")
                expect = (t.shape[1] // 16) * (t.shape[0] // 64) * 544
                check(n == expect, f"{path}: {t.name}: S4G64 byte count mismatch")
                scales = self.raw(t).reshape(-1, 544)[:, :32].view('<u2')
                check(not np.any((scales & 0x7FFF) >= 0x7C00), f"{path}: nonfinite S4G64 scale in {t.name}")

    def need(self, name, *shape):
        t = self.ts.get(name)
        check(t is not None and t.shape[:len(shape)] == list(shape) and all(i == 1 for i in t.shape[len(shape):]),
              f"{self.path}: expected {name} {shape}, got {t.shape if t else 'no tensor'}")
        return t

    def raw(self, t):
        return np.memmap(self.path, 'u1', 'r', offset=self.start + t.offset, shape=(t.expected_bytes(),))

    def values(self, t):
        x = self.raw(t)
        if t.type_id == 0:
            return x.view('<f4')
        if t.type_id == 1:
            return x.view('<f2').astype('<f4')
        if t.type_id == 30:
            return (x.view('<u2').astype('<u4') << 16).view('<f4')
        check(t.type_id in DRAFT | {3}, f"{t.name}: cannot widen {t.type_name}")
        return ggufq.dequantize(x.reshape(-1, t.expected_bytes() // (t.elements // t.shape[0])),
                                ggufq.GGMLQuantizationType(t.type_id)).reshape(-1)


def bf16(x):
    arr = np.ascontiguousarray(x, dtype='<f4')
    check(bool(np.all(np.isfinite(arr))), "nonfinite float value in BF16 conversion")
    u = arr.view('<u4')
    rounded = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')
    check(not np.any((rounded & 0x7fff) >= 0x7f80), "overflow in BF16 conversion")
    return rounded.tobytes()


def stream_raw(src, t, n):
    def blocks():
        raw = src.raw(t)
        step = 8 << 20
        for offset in range(0, n, step):
            yield memoryview(raw[offset:offset + step])
    return Stream(n, blocks())


class Plan:
    def __init__(self, src, name):
        self.items = []
        self.sections = {}
        self.sources = [src]
        self.draft_atx = False
        check(not any(key.startswith(A) or key.startswith("muse-glimmer.dflash.") for key in src.kv),
              f"{src.path}: unexpected preexisting Muse runtime or DFlash metadata")
        kv = self.kv = {k.replace("muse-glimmer.", A, 1): v for k, v in src.kv.items()}
        tokens = kv["tokenizer.ggml.tokens"]
        E, F, V = kv[A+"embedding_length"], kv[A+"feed_forward_length"], len(tokens)
        check(kv[A+"attention.sliding_window"] == 2048, "expected 2048 sliding window")
        check((E, F, V, kv[A+"block_count"], kv[A+"attention.head_count"], kv[A+"attention.head_count_kv"],
               kv[A+"attention.key_length"], kv[A+"attention.value_length"]) == (6656, 19968, 202048, 52, 32, 2, 128, 128),
              "expected Muse Glimmer 1.5 30B geometry")
        kv.update({"general.architecture": "museglimmer", "general.name": name, "tokenizer.ggml.pre": "museglimmer",
                   A+"vocab_size": V, A+"output_multiplier": kv[A+"logit_scale"], A+"attention.post_norm_epsilon": 1e-8,
                   A+"image_token_id": tokens.index("<|patch|>"), A+"video_token_id": tokens.index("<|video|>"),
                   A+"native_gguf": True, A+"attention.q_scale": 1.0, A+"attention.channel_norm": True})
        self.target_kv = dict(kv)
        for key in ("token_embd", "output"):
            self.matrix(src, key+".weight", E, V)
        self.norm(src, "output_norm.weight", E)
        for i in range(52):
            b = f"blk.{i}."
            for k in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                self.norm(src, b+k+".weight", E)
            for k, cols, rows in (("attn_q", E, 4096), ("attn_gate", E, 4096), ("attn_k", E, 256),
                                  ("attn_v", E, 256), ("attn_output", 4096, E), ("ffn_gate", E, F),
                                  ("ffn_up", E, F), ("ffn_down", F, E)):
                self.matrix(src, b+k+".weight", cols, rows, rotary=k in ("attn_q", "attn_k"))
            for k in ("q", "k"):
                self.head_norm(src, b+"attn_"+k+"_norm.weight")
        if any(t.type_id in ATX for t in src.ts.values()):
            check(set(src.ts) == {item[0] for item in self.items}, f"{src.path}: unexpected target tensors")

    def section_of(self, name):
        return self.sections.get(name, "gguf")

    def head_norm(self, src, key):
        # The healed layers have nonuniform factors. Follow the same rotary pairs as Q and K.
        x = src.values(src.need(key, 128))
        check(np.all(np.isfinite(x)), f"{key}: nonfinite attention norm")
        data = neox(x, 128).astype('<f4', copy=False).tobytes()
        self.add(key, "F32", 0, [128], len(data), lambda: data, "rotary_rows")

    def add(self, name, ty, tid, shape, size, read, how, section="gguf"):
        def chunks():
            yield read()
        self.add_stream(name, ty, tid, shape, size, lambda: Stream(size, chunks()), how, section)

    def add_stream(self, name, ty, tid, shape, size, stream_fn, how, section="gguf"):
        self.items.append((name, ty, tid, shape, size, stream_fn, how))
        if section != "gguf":
            self.sections[name] = section

    def norm(self, src, key, width):
        t = src.need(key, width)
        check(t.type_id == 0, f"{key}: expected folded F32 norm")
        self.add(key, "F32", 0, [width], width*4, lambda: src.raw(t).tobytes(), "as_stored")

    def matrix(self, src, key, cols, rows, rotary=False, draft=False, part=None, section="gguf"):
        t = src.need(key, cols if part is None else cols*5, rows)
        check(t.type_id in (DRAFT | {AIT2} if draft else TEXT), f"{key}: unsupported {t.type_name}")
        n = t.expected_bytes() // (5 if part is not None else 1)
        # A trellis can cross a row boundary. Never permute encoded rows: the kernel
        # scatters Q/K products into rotate-half order instead. Stream even the large embedding.
        check(t.type_id not in ATX or key != "token_embd.weight", "ATX slabs do not support embedding lookup")
        dst = ("dflash." if draft else "") + (f"fc.{part}.weight" if part is not None else key)
        if draft and t.type_id == AIT2:
            check(not rotary, f"{key}: ATX drafter projections must not permute rotary rows")
            check(rows % 16 == 0 and cols % 512 == 0, f"{key}: partial group or slab")
            if part is None:
                self.add_stream(dst, t.type_name, t.type_id, [cols, rows], n,
                                lambda src=src, t=t, n=n: stream_raw(src, t, n), "as_stored", section=section)
                return
            unit_bytes = (cols // 512) * 2080
            check(n == (rows // 16) * unit_bytes and t.expected_bytes() == n * 5, f"{key}: FC length mismatch")

            def read_atx_fc():
                raw = src.raw(t).reshape(rows // 16, 5, unit_bytes)
                return raw[:, part, :].tobytes()

            self.add(dst, t.type_name, t.type_id, [cols, rows], n, read_atx_fc, "fc_slab_slice", section=section)
            return
        if not draft and t.type_id != 40 and (not rotary or t.type_id in ATX):
            self.add_stream(key, t.type_name, t.type_id, [cols, rows], n,
                            lambda src=src, t=t, n=n: stream_raw(src, t, n), "as_stored", section=section)
            return

        def read():
            x = src.raw(t).reshape(rows, -1)
            if part is not None:
                x = x.reshape(rows, 5, -1)[:, part]
            return (neox(x, 128) if rotary else x).tobytes()
        self.add(dst, t.type_name, t.type_id, [cols, rows], n, read,
                 "rotary_rows" if rotary else "fc_slice" if part is not None else "as_stored", section=section)
        if t.type_id == 40:
            # GGUF stores an extra multiplier per NVFP4 projection. Activations here are Q8_1.
            scale = key.removesuffix(".weight") + ".scale"
            factor = src.need(scale, 1)
            check(factor.type_id == 0, f"{scale}: expected F32")
            value = src.values(factor)[0]
            check(np.isfinite(value) and value > 0, f"{scale}: expected a positive finite multiplier")
            self.add(scale, "F32", 0, [1], 4, lambda: value.tobytes(), "as_stored", section=section)

    def small(self, src, key, dst, *shape, section="gguf"):
        t = src.need(key, *shape)
        if section == "dflash" and self.draft_atx:
            expected = 8 if key == "selector_hidden.weight" else 0
            check(t.type_id == expected and t.shape == list(shape), f"{key}: invalid ATX draft role/type/shape")
        self.add(dst, "BF16", 30, list(shape), t.elements*2, lambda: bf16(src.values(t)),
                 "to_bf16", section=section)

    def drafter(self, src):
        k = src.kv
        self.sources.append(src)
        E, F, V = 6656, 19968, 202048
        target = self.sources[0]
        src_kv = target.kv
        fc_t = src.need("fc.weight", E * 5, E)
        is_atx = fc_t.type_id == AIT2
        if is_atx:
            check(any(t.type_id in ATX for t in target.ts.values()), "ATX drafter requires an ATX target")
            check(isinstance(k.get("general.base_model.0.name"), str) and
                  isinstance(k.get("general.base_model.0.repo_url"), str), "missing DFlash base model")
            check(k.get("general.base_model.count") == 1 and
                  k.get("general.base_model.0.name", "").replace(" ", "-") == src_kv.get("general.name") and
                  k.get("general.base_model.0.repo_url", "").rstrip("/").split("/")[-1] == src_kv.get("general.name"),
                  "DFlash base model differs from target")
            fields = {key for key in k if key.startswith("dflash.")}
            check(fields == DFLASH_KEYS, f"unexpected or missing model fields: {sorted(fields ^ DFLASH_KEYS)}")
            for key in DFLASH_KEYS:
                expected = {"dflash.attention.causal": "bool", "dflash.target_layers": "array:i32",
                            "dflash.attention.sliding_window_pattern": "array:bool", "dflash.rope.freq_base": "f32",
                            "dflash.attention.layer_norm_rms_epsilon": "f32"}.get(key, "u32")
                check(src.meta_types[key] == expected, f"{key}: expected {expected}")
            for key in ("context_length", "rope.freq_base", "attention.layer_norm_rms_epsilon"):
                value = k["dflash." + key]
                check(value == src_kv.get("muse-glimmer." + key) and np.isfinite(value) and value > 0,
                      f"dflash.{key}: expected matching positive target value")
            check(src_kv.get("muse-glimmer.attention.sliding_window_pattern") == [True, True, True, False] * 13,
                  "expected Glimmer sliding window pattern")
            for tk in COMMON_TOKENIZER_KEYS:
                check(tk in src_kv and tk in k and target.meta_types[tk] == src.meta_types[tk], f"tokenizer field: {tk}")
            for tk, token in (("bos", "<|begin_of_text|>"), ("eos", "<|end_of_text|>"),
                              ("eot", "<|eot|>"), ("padding", "<|finetune_right_pad|>")):
                idx = k["tokenizer.ggml." + tk + "_token_id"]
                check(type(idx) is int and 0 <= idx < V and src_kv["tokenizer.ggml.tokens"][idx] == token,
                      f"invalid special id {tk}")
            check(len(k["tokenizer.ggml.token_type"]) == V, "tokenizer token types")
            keys = {key for key in src_kv.keys() | k.keys() if key.startswith("tokenizer.")}
            keys.discard("tokenizer.ggml.mask_token_id")
        else:
            check(not any(t.type_id in ATX or t.type_id == S4G64 for t in src.ts.values()),
                  "mixed ATX and legacy DFlash projections")
            keys = COMMON_TOKENIZER_KEYS
        for tk in keys:
            check(k.get(tk) == src_kv.get(tk), f"tokenizer bytes: {tk}")
        check(k.get("dflash.block_count") == 5, "dflash.block_count")
        check(k.get("dflash.attention.sliding_window") == 2048, "dflash.attention.sliding_window")
        check(k.get("dflash.target_layers") == [2, 14, 26, 38, 50], "dflash.target_layers")
        check(k.get("dflash.embedding_length") == E, "dflash.embedding_length")
        check(k.get("dflash.attention.head_count") == 32, "dflash.attention.head_count")
        check(k.get("dflash.attention.head_count_kv") == 8, "dflash.attention.head_count_kv")
        check(k.get("dflash.attention.key_length") == 128, "dflash.attention.key_length")
        check(k.get("dflash.attention.value_length", 128) == 128, "dflash.attention.value_length")
        check(k.get("dflash.feed_forward_length") == F, "dflash.feed_forward_length")
        check(k.get("dflash.block_size", 16) == 16, "dflash.block_size")
        check(k.get("dflash.conv_kernel_size", 2) == 2, "dflash.conv_kernel_size")
        check(k.get("dflash.conv_group_size") == 16, "dflash.conv_group_size")
        check(k.get("dflash.selector_rank") == 256, "dflash.selector_rank")
        check(k.get("dflash.selector_top_k", 16) == 16, "dflash.selector_top_k")
        check(k.get("dflash.attention.causal", False) is False, "dflash.attention.causal")
        check(k.get("dflash.attention.sliding_window_pattern", [True] * 5) == [True] * 5,
              "dflash.attention.sliding_window_pattern")
        if "dflash.rope.freq_base" in k:
            check(k["dflash.rope.freq_base"] == src_kv.get("muse-glimmer.rope.freq_base"), "dflash.rope.freq_base")
        mask_id = k.get("tokenizer.ggml.mask_token_id")
        check(type(mask_id) is int and 0 <= mask_id < V, "special id mask")
        if is_atx:
            check(mask_id == 201818 and src_kv.get("tokenizer.ggml.mask_token_id", mask_id) == mask_id and
                  k["tokenizer.ggml.tokens"][mask_id] == "<|reserved_special_token_1818|>", "special id mask")
        self.draft_atx = is_atx
        sec = "dflash" if is_atx else "gguf"
        prefix = A+"dflash."
        self.kv.update({A+key: val for key, val in k.items() if key.startswith("dflash.")})
        # GGUF numbers tapped hidden states including the embedding. Basalt numbers completed layers.
        self.kv.update({prefix+"target_layers": [i-1 for i in k["dflash.target_layers"]],
                        prefix+"mask_token_id": mask_id,
                        prefix+"sliding_window": k["dflash.attention.sliding_window"],
                        prefix+"conv_kernel": k["dflash.conv_kernel_size"], prefix+"conv_group": 16})
        used = {"fc.weight", "enc.output_norm.weight", "output_norm.weight",
                "selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"}
        for j in range(5):
            self.matrix(src, "fc.weight", E, E, draft=True, part=j, section=sec)
        for key, dst, shape in (("enc.output_norm.weight", "hidden_norm.weight", (E,)),
                                ("output_norm.weight", "norm.weight", (E,)),
                                ("selector_hidden.weight", "selector.hidden.weight", (E, 256))):
            self.small(src, key, "dflash."+dst, *shape, section=sec)
        for key, dst in (("selector_predecessor.weight", "dflash.selector.pred"),
                         ("selector_successor.weight", "dflash.selector.succ")):
            if is_atx:
                t = src.need(key, 256, V)
                check(t.type_id == 2 and t.shape == [256, V],
                      f"{key}: draft role/type/shape (expected Q4_0, got {t.type_name})")
                n = t.expected_bytes()
                self.add_stream(dst, "Q4_0", 2, [256, V], n,
                                lambda src=src, t=t, n=n: stream_raw(src, t, n), "as_stored", section=sec)
            else:
                self.small(src, key, dst, 256, V, section=sec)
        for i in range(k["dflash.block_count"]):
            b = f"blk.{i}."
            for key, cols, rows in (("attn_q", E, 4096), ("attn_k", E, 1024), ("attn_v", E, 1024),
                                    ("attn_output", 4096, E), ("ffn_gate", E, F), ("ffn_up", E, F), ("ffn_down", F, E)):
                used.add(b + key + ".weight")
                if is_atx:
                    t = src.need(b + key + ".weight", cols, rows)
                    check(t.type_id == AIT2, f"{b}{key}.weight: draft role/type/shape (expected AIT2_U2_512, got {t.type_name})")
                self.matrix(src, b+key+".weight", cols, rows, draft=True, section=sec)
            for key in ("attn", "ffn"):
                p = b+key
                used.update({p + "_conv_proj.weight", p + "_conv_base", p + "_norm.weight"})
                if is_atx:
                    t = src.need(p + "_conv_proj.weight", E, 1664)
                    check(t.type_id == S4G64, f"{p}_conv_proj.weight: draft role/type/shape (expected S4G64_TEST, got {t.type_name})")
                    n = t.expected_bytes()
                    self.add_stream("dflash." + p + "_conv.weight", "S4G64_TEST", S4G64, [E, 1664], n,
                                    lambda src=src, t=t, n=n: stream_raw(src, t, n), "as_stored", section=sec)
                else:
                    self.small(src, p+"_conv_proj.weight", "dflash."+p+"_conv.weight", E, 1664, section=sec)
                self.small(src, p+"_conv_base", "dflash."+p+"_conv.base", E, 2, 2, section=sec)
                self.small(src, p+"_norm.weight", "dflash."+b+("attn" if key == "attn" else "post_attention")+"_norm.weight", E,
                           section=sec)
            for key in ("attn_q_norm.weight", "attn_k_norm.weight"):
                used.add(b + key)
                self.small(src, b+key, "dflash."+b+key, 128, section=sec)
        extra_tensors = set(src.ts) - used
        check(not extra_tensors, f"{src.path}: unexpected drafter tensors: {', '.join(sorted(extra_tensors)[:8])}")

    def vision(self, src):
        k = src.kv
        self.sources.append(src)
        W, F = 1536, 8960
        check(k["clip.vision.projector_type"] == "muse-glimmer-1.5" and
              [k["clip.vision."+n] for n in ("embedding_length", "feed_forward_length", "attention.head_count",
               "block_count", "patch_size", "spatial_merge_size", "projection_dim")] == [W, F, 16, 50, 14, 2, 6656],
              "expected the Muse Glimmer 1.5 vision tower")
        v = {"block_count": 50, "embedding_length": W, "feed_forward_length": F, "attention.head_count": 16,
             "attention.layer_norm_epsilon": k["clip.vision.attention.layer_norm_epsilon"],
             "full_attention_pattern": [(i+1) % 4 == 0 or i == 49 for i in range(50)], "patch_size": 14,
             "merge_size": 2, "temporal_patch_size": 2, "position_grid": 32, "rope.freq_base": 10000.,
             "projector_hidden_size": 4096, "max_image_tokens": 4096, "max_video_frame_tokens": 256,
             "video_fps": 2., "video_max_frames": 600, "video_compression_ratio": 4, "bf16": True}
        self.kv.update({A+"vision."+key: val for key, val in v.items()})
        patches = [src.need("v.patch_embd.weight"+suffix, 14, 14, 3, W) for suffix in ("", ".1")]
        self.add("v.patch_embd", "BF16", 30, [1176, W], 1176*W*2,
                 lambda: bf16(np.stack([src.values(t).reshape(W, -1) for t in patches], axis=1)), "temporal_slabs")
        self.small(src, "v.position_embd.weight", "v.position_embd", W, 1024)
        for i, (key, cols, rows) in enumerate((("adapter_fc1", 6144, 4096), ("adapter_fc2", 4096, 4096),
                                              ("projection", 4096, 6656))):
            self.small(src, f"mm.{i}.weight", "v."+key, cols, rows)
        for p in ("pre", "post"):
            for s in ("weight", "bias"):
                self.small(src, f"v.{p}_ln.{s}", f"v.ln_{p}.{s}", W)

        def qkv(tensors):
            q, k, v = [src.values(t).reshape(W, -1) for t in tensors]
            return bf16(np.concatenate([neox(q, 96), neox(k, 96), v]))

        for i in range(50):
            b = f"v.blk.{i}."
            for s in ("weight", "bias"):
                for n in ("ln1.", "ln2."):
                    self.small(src, b+n+s, b+n+s, W)
                shape = [W, W] if s == "weight" else [W]
                ts = [src.need(b+"attn_"+n+"."+s, *shape) for n in "qkv"]
                self.add(b+"attn_qkv."+s, "BF16", 30, shape[:-1]+[3*W], 6*ts[0].elements,
                         lambda ts=ts: qkv(ts), "rotary_rows")
            for n, cols, rows in (("attn_out", W, W), ("ffn_up", W, F), ("ffn_down", F, W)):
                self.small(src, b+n+".weight", b+n+".weight", cols, rows)
                self.small(src, b+n+".bias", b+n+".bias", rows)


def _metadata(m, kv, sources):
    check(m.verify("meta"), f"{m.path}: meta: section checksum mismatch")
    meta = json.loads(m.read("meta"), object_pairs_hook=_unique_keys)
    check(isinstance(meta, dict) and meta.get("arch") == "museglimmer" and isinstance(meta.get("gguf_kv"), dict)
          and isinstance(meta.get("tensors"), dict), f"{m.path}: invalid Muse Glimmer metadata")
    actual = meta["gguf_kv"]
    actual["general.name"] = kv["general.name"]  # --name is a display name, not the source identity.
    check(actual == kv, f"{m.path}: metadata differs from source GGUF")
    if sources is not None:
        check(meta.get("format") == "basalt" and meta.get("version") == m.version, f"{m.path}: invalid pack version")
        records = meta.get("sources")
        check(isinstance(records, list) and len(records) == len(sources), f"{m.path}: source count mismatch")
        for expected, record in zip(sources, records):
            check(isinstance(record, dict) and all(expected.get(k) == record.get(k) for k in ("path", "size", FINGERPRINT))
                  and ("sha256" not in record or record["sha256"] == expected.get("sha256")),
                  f"{m.path}: source fingerprint or SHA-256 mismatch: {expected['path']}")
    return meta


def _tokenizer(m, kv):
    import tokenizer
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.extract_metadata(kv, Path(tmp))
        files = {"tokenizer/" + f.name: f for f in (Path(tmp) / "tokenizer").iterdir() if f.is_file()}
        check(set(files) == {n for n in m.names() if n.startswith("tokenizer/")}, "tokenizer file set differs from GGUF")
        for name, f in files.items():
            check(m.section(name)[1] == f.stat().st_size and m.verify(name) and m.read(name) == f.read_bytes(),
                  f"{name}: tokenizer differs from GGUF")


def _weights(m, tensors, items, section):
    """Check the canonical offset of every role, then stream payload and padding once."""
    file, base, length = m.section_location(section)
    end = 0
    for name, ty, tid, shape, size, _, how in items:
        t = tensors[name]
        start = end + (-end) % TENSOR_ALIGN
        check(isinstance(t, dict) and t.get("section", "gguf") == section and t.get("how") == how
              and type(t.get("type_id")) is int and type(t.get("bytes")) is int and type(t.get("offset")) is int
              and (t.get("type"), t["type_id"], t.get("shape"), t["bytes"], t["offset"]) == (ty, tid, shape, size, start)
              and all(type(d) is int for d in t["shape"]) and start + size <= length,
              f"{name}: invalid tensor descriptor, alignment or overlap in {section}")
        end = start + size
    check(end == length, f"{section}: section size mismatch")
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        f.seek(base)
        for name, _, _, _, size, fn, _ in items:
            pad = tensors[name]["offset"] - (f.tell() - base)
            if pad:
                gap = f.read(pad)
                check(gap == bytes(pad), f"{section}: invalid alignment padding before {name}")
                digest.update(gap)
            remaining = size
            for chunk in fn().chunks:
                data = f.read(len(chunk))
                check(data == chunk, f"{section}: section checksum mismatch or source differs at {name}")
                digest.update(data)
                remaining -= len(data)
            check(not remaining, f"{name}: tensor size mismatch")
    check(digest.digest() == m.sections[section][2], f"{section}: section checksum mismatch")


def _base(path, plan, items, sources, fingerprint):
    path = Path(path)
    check(path.is_file() and not path.is_symlink(), f"missing or symlink --sections-from pack: {path}")
    base = ModelFile(str(path))
    check(base.part_count == 1 and not base.is_manifest and base.file_bytes == path.stat().st_size
          and {n for n in base.names() if not n.startswith("tokenizer/")} == {"meta", "gguf"},
          f"{path}: --sections-from requires a standalone text-only target pack")
    meta = _metadata(base, plan.target_kv, sources[:1] if sources is not None else None)
    check(set(meta["tensors"]) == {it[0] for it in items}, f"{path}: target tensor set differs from GGUF")
    _tokenizer(base, plan.target_kv)
    return base, meta["tensors"], _base_record(path, fingerprint)


def write_pack_sections(a, Job, die, plan, meta_base, fingerprint):
    """An explicit --sections-from references a verified target instead of copying it."""
    import tokenizer
    out = Path(a.out)
    base_path = Path(a.sections_from) if a.sections_from else None
    _check_output(out, [s.path for s in plan.sources] + ([base_path] if base_path else []))
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    groups = {sec: [it for it in plan.items if plan.section_of(it[0]) == sec] for sec in ("gguf", "dflash")}
    if not base_path and not groups["dflash"]:
        MG.write_pack(a, Job, die, plan.kv, plan.items, lambda tens: dict(meta_base, tensors=tens))
        return

    tensors = {}
    meta = dict(meta_base, tensors=tensors)
    if base_path:
        check(groups["dflash"] and not a.mmproj, "--sections-from requires --drafter and no --mmproj")
        items = groups.pop("gguf")
        base, target, record = _base(base_path, plan, items, meta.get("sources"), fingerprint)
        _weights(base, target, items, "gguf")
        tensors.update(target)
        meta.update(version=VERSION_V3, sections_from=record)
        resolved = base_path.resolve()
        parent = out.parent.resolve()
        ref = resolved.relative_to(parent).as_posix() if resolved.is_relative_to(parent) else str(resolved)
        partial = out.with_name(f".{out.name}.{uuid4().hex}.partial")
        w = ModelWriter(str(partial), exclusive=True, version=VERSION_V3, part_index=1, part_count=2)
    else:
        partial, w = S.stage_pack(out)
    try:
        job = Job(w)
        if base_path:
            w.set_parts_manifest([{"part": 2, "path": ref, "file_bytes": base.file_bytes,
                                   "header_sha256": record["header_sha256"]}])
            w.add_external_section("gguf", 2, *base.sections["gguf"])
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(plan.kv, Path(tmp))
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
        for section, items in groups.items():
            start = time.time()
            offsets = w.add_parts(section, (item[5]() for item in items), TENSOR_ALIGN)
            job._report(section, w.entries[-1][2], time.time() - start)
            for (name, ty, tid, shape, size, _, how), off in zip(items, offsets):
                tensors[name] = {"type": ty, "type_id": tid, "shape": shape, "bytes": size, "offset": off, "how": how}
                if section != "gguf":
                    tensors[name]["section"] = section
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        w.close()
        if base_path:
            ModelFile(str(partial))  # Recheck the referenced header before atomic publication.
        S.publish_pack(partial, out, a.force)
    finally:
        if not w.f.closed:
            w.f.close()
        partial.unlink(missing_ok=True)
    print(f"done: {len(job.rows)} local sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def verify(path, plan, sources=None, fingerprint=None, sections_from=None):
    """Verify the complete source binding, then compare every planned tensor with its stored bytes."""
    m = ModelFile(str(path))
    meta = _metadata(m, plan.kv, sources)
    tensors = meta["tensors"]
    check(set(tensors) == {item[0] for item in plan.items}, "tensor set differs from source GGUF")
    _tokenizer(m, plan.kv)
    split = "dflash" in m.sections
    check(not plan.draft_atx or split, "ATX drafter requires a separate dflash section")
    check(not sections_from or m.is_manifest, "--sections-from requires a companion pack")
    expected = {"meta", "gguf"}
    if split:
        expected.add("dflash")
    if m.is_manifest:
        expected.add("parts")
    check(expected == {n for n in m.names() if not n.startswith("tokenizer/")}, "unexpected or missing pack section")
    groups = {"gguf": plan.items}
    if split:
        groups = {sec: [it for it in plan.items if plan.section_of(it[0]) == sec] for sec in ("gguf", "dflash")}
        check(groups["dflash"], "unexpected dflash section")
    if m.is_manifest:
        check(split and m.part_count == 2 and all(p == (2 if n == "gguf" else 1) for n, p in m.section_parts.items()),
              "invalid Muse companion layout")
        base_path = Path(m.part_paths[1])
        check(not sections_from or base_path == Path(sections_from).resolve(), "wrong --sections-from base path")
        base, target, record = _base(base_path, plan, groups["gguf"], sources, fingerprint)
        check(meta.get("sections_from") == record and base.sections["gguf"] == m.sections["gguf"]
              and all(tensors[n] == t for n, t in target.items()), "companion target or source binding mismatch")
    else:
        check(m.part_count == 1 and "sections_from" not in meta, "unexpected Muse base reference")
    for section, items in groups.items():
        _weights(m, tensors, items, section)
    print(f"verified {len(tensors)} tensors and {len(m.names())} section checksums")


def build(a, Job, fingerprint, die):
    if (len(a.gguf) != 1 or a.dry_run or a.mtp_source or a.mtp_dense or a.draft_vocab or a.compat_bf16 or a.head
            or a.dfly or a.dspark or a.max_part_gib or a.hf_dir or a.vision_from or a.trunk or (a.mmproj and a.no_vision)):
        die("Muse Glimmer needs one --gguf, optional --drafter, --sections-from and --mmproj, and --out or --verify")
    if a.sections_from and (not a.drafter or a.mmproj):
        die("--sections-from for Muse Glimmer requires --drafter and no --mmproj")
    try:
        if a.out:
            _check_output(Path(a.out), [p for p in (a.gguf[0], a.drafter, a.mmproj, a.sections_from) if p])
            if Path(a.out).exists() and not a.force:
                die(f"{a.out} exists (use --force to overwrite)")
        src = Source(a.gguf[0], "muse-glimmer")
        name = a.name or src.path.stem
        plan = Plan(src, name)
        if a.drafter:
            plan.drafter(Source(a.drafter, "dflash"))
        if a.sections_from:
            check(plan.draft_atx, "--sections-from requires an ATX DFlash GGUF")
        if a.mmproj:
            plan.vision(Source(a.mmproj, "clip"))
        sources = [_source_record(s.path, fingerprint, plan.draft_atx) for s in plan.sources]
        if a.verify:
            verify(a.verify, plan, sources, fingerprint, a.sections_from)
        else:
            meta = {"format": "basalt", "version": 2, "name": name, "arch": "museglimmer",
                    "converter": {"tool": "tools/convert/convert.py"}, "sources": sources, "gguf_kv": plan.kv}
            write_pack_sections(a, Job, die, plan, meta, fingerprint)
    except (S.ConvertError, OSError, ValueError, KeyError, TypeError, OverflowError) as e:
        die(f"Muse Glimmer GGUF: {e}")
