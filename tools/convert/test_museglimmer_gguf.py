"""GGUF block layout, folded norms and the DFlash tap columns, independent of a downloaded checkpoint."""
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from convert_job import Job, die  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402


class GlimmerBlocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = pathlib.Path(tmp.name) / "tiny.gguf"
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        self.q = np.arange(256*66, dtype=np.uint8).reshape(256, 66)
        w.add_raw("q", [256, 256, 1, 1], "IQ2_XXS", self.q)
        self.nv = np.arange(256*144, dtype=np.uint8).reshape(256, 144)
        w.add_raw("nv", [256, 256], "NVFP4", self.nv)
        w.add_f32("nv.scale", np.array([0.125], dtype="<f4"))
        self.b = np.arange(256*256, dtype="<u2").reshape(256, 256)
        w.add_raw("bf", [256, 256], "BF16", self.b)
        self.fc = np.arange(7*5*18, dtype=np.uint8).reshape(7, 5, 18)
        w.add_raw("fc.weight", [160, 7], "Q4_0", self.fc)
        self.norm = np.linspace(.5, 1.5, 32, dtype="<f4")
        w.add_f32("norm", self.norm)
        w.write(self.file)
        self.src = mg.Source(self.file, "muse-glimmer")
        self.plan = mg.Plan.__new__(mg.Plan)
        self.plan.items = []

    def data(self, index=-1):
        n, ty, tid, shape, size, read, how = self.plan.items[index]
        raw = b"".join(read().chunks)
        self.assertEqual(size, len(raw))
        return raw

    def test_streamed_pack_roundtrip_and_atomic_failure(self):
        self.plan.kv = {"general.name": "tiny", "tokenizer.ggml.model": "gpt2",
                        "tokenizer.ggml.tokens": ["a", "b", "ab"], "tokenizer.ggml.merges": ["a b"]}
        self.plan.norm(self.src, "norm", 32)
        self.plan.matrix(self.src, "q", 256, 256, rotary=True)
        self.plan.matrix(self.src, "bf", 256, 256)
        out = self.file.with_suffix(".basalt")
        args = SimpleNamespace(out=out, force=False)

        def publish():
            mg.MG.write_pack(args, Job, die, self.plan.kv, self.plan.items,
                             lambda ts: dict(arch="museglimmer", gguf_kv=self.plan.kv, tensors=ts))

        publish()
        mg.verify(out, self.plan)
        original = out.read_bytes()
        m = mg.ModelFile(str(out))
        tensors = json.loads(m.read("meta"))["tensors"]
        self.assertEqual(tensors["q"]["how"], "rotary_rows")
        self.assertEqual(tensors["bf"]["type_id"], 30)
        self.assertEqual(m.read("gguf")[tensors["bf"]["offset"]:], self.b.tobytes())
        with self.assertRaisesRegex(SystemExit, "--force"):
            publish()
        args.force = True
        with self.file.open("r+b") as f:
            f.truncate(self.src.start + self.src.ts["bf"].offset + 1)
        with self.assertRaises((OSError, ValueError)):
            publish()
        self.assertEqual(out.read_bytes(), original)
        self.assertEqual(list(out.parent.glob("*.partial")), [])
        with out.open("r+b") as f:
            f.seek(m.section_location("gguf")[1] + tensors["bf"]["offset"])
            f.write(b"\xff")
        with self.assertRaisesRegex(mg.S.ConvertError, "gguf: section checksum mismatch"):
            mg.verify(out, self.plan)
    def test_rotary_moves_rows_only(self):
        self.plan.matrix(self.src, "q", 256, 256, rotary=True)
        self.assertEqual(self.plan.items[-1][1:4], ("IQ2_XXS", 16, [256, 256]))
        order = [head+i for head in (0, 128) for start in (0, 1) for i in range(start, 128, 2)]
        self.assertEqual(self.data(), self.q[order].tobytes())

    def test_atx_rotary_keeps_whole_slabs_and_reorders_healed_gains(self):
        rng = np.random.default_rng(3080)
        w = GGUFWriter()
        w.add('general.architecture', 'muse-glimmer')
        gains = np.linspace(.97, 1.02, 128, dtype='<f4')
        w.add_f32('gain', gains)
        blobs = {}
        for tid, size in [(128, 130), (129, 194), (130, 258), (131, 424), (155, 164), (157, 228)]:
            ty = GGML_TYPES[tid]
            blobs[ty] = rng.bytes(128 * size)
            w.add_raw(ty, [512, 128], ty, blobs[ty])
        path = self.file.with_name('compact.gguf')
        with patch.dict(TYPE_IDS, {GGML_TYPES[t]: t for t in mg.ATX}):
            w.write(path)
        src = mg.Source(path, 'muse-glimmer')
        for ty, raw in blobs.items():
            self.plan.matrix(src, ty, 512, 128, rotary=True)
            self.assertEqual(self.data(), raw)
        self.plan.head_norm(src, 'gain')
        self.assertEqual(self.data(), np.concatenate((gains[::2], gains[1::2])).tobytes())

    def test_incomplete_atx_slab(self):
        w = GGUFWriter()
        w.add('general.architecture', 'muse-glimmer')
        w.add_raw('output.weight', [512, 15], 'AIT2_U2_512', bytes(15 * 130))
        with patch.dict(TYPE_IDS, {'AIT2_U2_512': 128}):
            w.write(self.file)
        with self.assertRaisesRegex(mg.S.ConvertError, 'whole ATX slabs'):
            mg.Source(self.file, 'muse-glimmer')

    def test_gsq_rco_q2_0(self):
        # GSQ-RCO uses Q2_0 in both ordinary projections and rotary Q rows.
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        raw = np.random.default_rng(7).integers(256, size=(256, 4 * 18), dtype=np.uint8)
        w.add_raw("blk.0.attn_q.weight", [256, 256], "Q2_0", raw)
        path = self.file.with_name("gsq.gguf")
        w.write(path)
        src = mg.Source(path, "muse-glimmer")
        self.plan.matrix(src, "blk.0.attn_q.weight", 256, 256, rotary=True)
        self.assertEqual(self.plan.items[-1][1:5], ("Q2_0", 42, [256, 256], raw.nbytes))
        order = np.arange(256).reshape(2, 64, 2).transpose(0, 2, 1).reshape(-1)
        self.assertEqual(self.data(), raw[order].tobytes())
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(src, "blk.0.attn_q.weight", 256, 256, draft=True)

    def test_taps_by_column(self):
        for j in range(5):
            self.plan.matrix(self.src, "fc.weight", 32, 7, draft=True, part=j)
            self.assertEqual(self.data(), self.fc[:, j].tobytes())

    def test_native_precision_and_rotation(self):
        order = np.arange(256).reshape(2, 64, 2).transpose(0, 2, 1).reshape(-1)
        for key, ty, tid, raw in (("nv", "NVFP4", 40, self.nv), ("bf", "BF16", 30, self.b)):
            index = len(self.plan.items)
            self.plan.matrix(self.src, key, 256, 256, rotary=True)
            self.assertEqual(self.plan.items[index][1:4], (ty, tid, [256, 256]))
            self.assertEqual(self.data(index), raw[order].tobytes())
            if tid == 40:
                self.assertEqual(self.plan.items[-1][0], "nv.scale")
                self.assertEqual(self.data(), np.float32(.125).tobytes())
        self.plan.matrix(self.src, "bf", 256, 256, draft=True)
        self.assertEqual(self.data(), self.b.tobytes())

    def test_mixed_text_blocks(self):
        # Unsloth varies the quantizer by matrix. Exercise all the text block sizes in one file.
        formats = (6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 42)
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        expected = {}
        for tid in formats:
            ty = GGML_TYPES[tid]
            block, size = BLOCK_GEOMETRY[ty]
            expected[ty] = np.arange(256 * 3 // block * size, dtype=np.uint8).tobytes()
            w.add_raw(ty, [256, 3], ty, expected[ty])
        path = self.file.with_name("mixed.gguf")
        with patch.dict(TYPE_IDS, {GGML_TYPES[t]: t for t in formats}):
            w.write(path)
        src = mg.Source(path, "muse-glimmer")
        for ty, raw in expected.items():
            with self.subTest(ty=ty):
                self.plan.matrix(src, ty, 256, 3)
                self.assertEqual(self.data(), raw)

    def test_norm_is_already_folded(self):
        self.plan.norm(self.src, "norm", 32)
        self.assertEqual(self.data(), self.norm.tobytes())

    def test_reject_wrong_shape_type_and_truncation(self):
        del self.src.ts["nv.scale"]
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "nv", 256, 256)
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 128)
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 256, draft=True)
        with self.file.open("rb+") as f:
            f.truncate(self.src.start+32)
        with self.assertRaises(mg.S.ConvertError):
            mg.Source(self.file, "muse-glimmer")
