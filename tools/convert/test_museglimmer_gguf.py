"""GGUF block layout, folded norms and the DFlash tap columns, independent of a downloaded checkpoint."""
import hashlib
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
from convert_job import Job, die, fingerprint  # noqa: E402
from model_file import HEADER, ENTRY  # noqa: E402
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
        self.plan.sections = {}
        self.plan.draft_atx = False
        self.plan.sources = [self.src]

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
        source = self.file.read_bytes()
        with self.file.open("r+b") as f:
            f.truncate(self.src.start + self.src.ts["bf"].offset + 1)
        with self.assertRaises((OSError, ValueError)):
            publish()
        self.assertEqual(out.read_bytes(), original)
        self.assertEqual(list(out.parent.glob("*.partial")), [])
        # The next negative is pack corruption, independent of the interrupted source above.
        self.file.write_bytes(source)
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

    def test_atx_fc_slab_slice_and_s4g64_validation(self):
        rng = np.random.default_rng(152)
        w = GGUFWriter()
        w.add("general.architecture", "dflash")
        # 2 slabs (32 rows) x 5 cuts x 1 unit (512 cols) of AIT2_U2_512 (2080 B per unit)
        fc = rng.integers(0, 256, size=(2, 5, 2080), dtype=np.uint8)
        w.add_raw("fc.weight", [5 * 512, 32], "AIT2_U2_512", fc)
        # 2 slabs (32 rows) x 2 K64 units of S4G64_TEST (544 B per unit) with valid finite FP16 scales
        s4 = np.zeros((4, 544), dtype=np.uint8)
        s4[:, :32] = np.full((4, 16), 0x3800, dtype="<u2").view(np.uint8)
        s4[:, 32:] = rng.integers(0, 256, size=(4, 512), dtype=np.uint8)
        w.add_raw("blk.0.attn_conv_proj.weight", [128, 32], "S4G64_TEST", s4)
        path = self.file.with_name("atx_draft.gguf")
        with patch.dict(TYPE_IDS, {"AIT2_U2_512": 128, "S4G64_TEST": 152}):
            w.write(path)
        src = mg.Source(path, "dflash")
        rebuilt = []
        for j in range(5):
            self.plan.matrix(src, "fc.weight", 512, 32, draft=True, part=j, section="dflash")
            self.assertEqual(self.plan.items[-1][1:5], ("AIT2_U2_512", 128, [512, 32], 2 * 2080))
            self.assertEqual(self.plan.items[-1][6], "fc_slab_slice")
            self.assertEqual(self.plan.section_of(f"dflash.fc.{j}.weight"), "dflash")
            part_bytes = self.data()
            self.assertEqual(part_bytes, fc[:, j, :].tobytes())
            rebuilt.append(np.frombuffer(part_bytes, dtype=np.uint8).reshape(2, 1, 2080))
        self.assertEqual(np.concatenate(rebuilt, axis=1).tobytes(), fc.tobytes())

        # Reject nonfinite FP16 scale (0x7C00 Inf / 0x7E00 NaN) in S4G64
        bad_s4 = s4.copy()
        bad_s4[1, :2] = np.array([0x7E00], dtype="<u2").view(np.uint8)
        w2 = GGUFWriter()
        w2.add("general.architecture", "dflash")
        w2.add_raw("blk.0.attn_conv_proj.weight", [128, 32], "S4G64_TEST", bad_s4)
        bad_path = self.file.with_name("bad_s4_nan.gguf")
        with patch.dict(TYPE_IDS, {"S4G64_TEST": 152}):
            w2.write(bad_path)
        with self.assertRaisesRegex(mg.S.ConvertError, "nonfinite S4G64 scale"):
            mg.Source(bad_path, "dflash")

        # Reject partial S4G64 slab (rows % 16 != 0)
        w3 = GGUFWriter()
        w3.add("general.architecture", "dflash")
        w3.add_raw("blk.0.attn_conv_proj.weight", [128, 15], "S4G64_TEST", bytes(15 * 2 * 34))
        bad_slab = self.file.with_name("bad_s4_slab.gguf")
        with patch.dict(TYPE_IDS, {"S4G64_TEST": 152}):
            w3.write(bad_slab)
        with self.assertRaisesRegex(mg.S.ConvertError, "partial group or slab"):
            mg.Source(bad_slab, "dflash")

    def test_v3_companion_pack_roundtrip_and_tamper_rejection(self):
        # Write a base v2 pack and a zero-copy v3 companion pack adding a separate dflash section.
        kv_base = {"general.name": "tiny", "tokenizer.ggml.model": "gpt2",
                   "tokenizer.ggml.tokens": ["a", "b", "ab"], "tokenizer.ggml.merges": ["a b"]}
        base_plan = mg.Plan.__new__(mg.Plan)
        base_plan.items, base_plan.sections, base_plan.kv, base_plan.target_kv = [], {}, dict(kv_base), dict(kv_base)
        base_plan.sources = [self.src]
        sources = [mg._source_record(self.file, fingerprint, full=True)]
        base_plan.norm(self.src, "norm", 32)
        base_plan.matrix(self.src, "bf", 256, 256)
        base_out = self.file.with_name("base.basalt")
        args_base = SimpleNamespace(out=base_out, force=False, sections_from=None, mmproj=None)
        mg.write_pack_sections(args_base, Job, die, base_plan,
                               {"format": "basalt", "version": 2, "name": "tiny", "arch": "museglimmer",
                                "gguf_kv": base_plan.kv, "sources": sources}, fingerprint)

        comp_plan = mg.Plan.__new__(mg.Plan)
        comp_plan.items, comp_plan.sections = [], {}
        comp_plan.sources = [self.src]
        comp_plan.draft_atx = False
        comp_plan.kv = dict(kv_base, **{"museglimmer.dflash.block_count": 5})
        comp_plan.target_kv = dict(kv_base)
        comp_plan.norm(self.src, "norm", 32)
        comp_plan.matrix(self.src, "bf", 256, 256)
        comp_plan.add("dflash.norm.weight", "BF16", 30, [32], 64, lambda: bytes(64), "to_bf16", section="dflash")
        comp_out = self.file.with_name("comp.basalt")
        args_comp = SimpleNamespace(out=comp_out, force=False, sections_from=base_out, mmproj=None)
        def build():
            mg.write_pack_sections(args_comp, Job, die, comp_plan,
                                   {"format": "basalt", "version": 2, "name": "tiny", "arch": "museglimmer",
                                    "gguf_kv": comp_plan.kv, "sources": sources}, fingerprint)

        build()
        mg.verify(comp_out, comp_plan, sources, fingerprint, base_out)
        with self.assertRaisesRegex(mg.S.ConvertError, "wrong --sections-from"):
            mg.verify(comp_out, comp_plan, sources, fingerprint, self.file)
        with self.assertRaisesRegex(mg.S.ConvertError, "source fingerprint or SHA-256"):
            mg.verify(comp_out, comp_plan, [dict(sources[0], sha256="f" * 64)], fingerprint)
        args_comp.force = True
        for source in (base_out, self.file):
            args_comp.out = source
            with self.assertRaisesRegex(mg.S.ConvertError, "replace source"):
                build()
        args_comp.out = comp_out
        m = mg.ModelFile(str(comp_out))
        self.assertEqual(m.version, mg.VERSION_V3)
        self.assertEqual(m.section_parts["gguf"], 2)
        self.assertEqual(m.section_parts["dflash"], 1)
        # Re-sign malformed descriptors: checks must not rely on a stale metadata checksum.
        original = m.read("meta")
        idx = m.names().index("meta")
        with comp_out.open("r+b") as f:
            def rewrite(data):
                self.assertEqual(len(data), len(original))
                f.seek(m.section("meta")[0])
                f.write(data)
                f.seek(HEADER.size + idx * ENTRY.size + 80)
                f.write(hashlib.sha256(data).digest())
                f.flush()

            rewrite(original.replace(b'"offset":4096', b'"offset":0   '))
            with self.assertRaisesRegex(mg.S.ConvertError, "binding mismatch|overlap"):
                mg.verify(comp_out, comp_plan, sources, fingerprint)
            rewrite(original.replace(b'"section":"dflash"', b'"section":"gguf"  '))
            with self.assertRaisesRegex(mg.S.ConvertError, "descriptor"):
                mg.verify(comp_out, comp_plan, sources, fingerprint)
            rewrite(original)
        # A structurally compatible but byte-different base is rejected before publication.
        base = mg.ModelFile(str(base_out))
        with base_out.open("r+b") as f:
            f.seek(base.section("gguf")[0] + 4096)
            f.write(b"\xaa")
            f.flush()
            with self.assertRaisesRegex(mg.S.ConvertError, "checksum mismatch|source differs"):
                build()
            f.seek(base.section("gguf")[0] + 4096)
            f.write(b"\0")
        self.assertTrue(m.verify("dflash"))
        # Tampering the dflash section fails checksum verification
        with comp_out.open("r+b") as f:
            f.seek(m.section_location("dflash")[1])
            f.write(b"\xaa")
        with self.assertRaisesRegex(mg.S.ConvertError, "dflash: section checksum mismatch"):
            mg.verify(comp_out, comp_plan, sources, fingerprint)
        # Tampering base header fails v3 manifest verification on open
        with base_out.open("r+b") as f:
            f.seek(63 << 10)
            f.write(b"\x55")
        with self.assertRaisesRegex(ValueError, "header SHA-256 mismatch"):
            mg.ModelFile(str(comp_out))

    def test_manifest_rejects_traversal_truncation_and_relabelled_sections(self):
        base = self.file.with_suffix(".basalt")
        writer = mg.ModelWriter(str(base))
        writer.add_bytes("gguf", b"target")
        writer.close()
        target = mg.ModelFile(str(base))
        digest = mg._base_record(base, fingerprint)["header_sha256"]
        sidecar = base.with_name("sidecar.basalt")

        def companion(path, name="gguf", sha=digest):
            writer = mg.ModelWriter(str(sidecar), version=mg.VERSION_V3, part_count=2)
            writer.set_parts_manifest([dict(part=2, path=path, file_bytes=target.file_bytes, header_sha256=sha)])
            writer.add_external_section(name, 2, *target.sections["gguf"])
            writer.close()
            return mg.ModelFile(str(sidecar))

        for path in ("../" + base.parent.name + "/" + base.name, str(base.parent / ".." / base.parent.name / base.name)):
            with self.assertRaisesRegex(ValueError, "traversal"):
                companion(path)
        with self.assertRaisesRegex(ValueError, "malformed"):
            companion(base.name, sha=digest + "\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            companion(base.name, "dflash")
        with base.open("r+b") as f:
            f.truncate(target.file_bytes - 1)
        with self.assertRaisesRegex(ValueError, "truncated"):
            companion(base.name)

    def test_manifest_rejects_symlink_to_valid_pack(self):
        base = self.file.with_suffix(".basalt")
        writer = mg.ModelWriter(str(base))
        writer.add_bytes("gguf", b"target")
        writer.close()
        link = base.with_name("substituted.basalt")
        try:
            link.symlink_to(base)
        except OSError as e:
            if getattr(e, "winerror", None) == 1314:
                self.skipTest("Creating a symlink requires Windows Developer Mode or privilege")
            raise
        target = mg.ModelFile(str(base))
        sidecar = base.with_name("sidecar.basalt")
        for path in (link.name, str(link)):
            writer = mg.ModelWriter(str(sidecar), version=mg.VERSION_V3, part_count=2)
            writer.set_parts_manifest([dict(part=2, path=path, file_bytes=target.file_bytes,
                                            header_sha256=mg._base_record(base, fingerprint)["header_sha256"])])
            writer.add_external_section("gguf", 2, *target.sections["gguf"])
            writer.close()
            with self.assertRaisesRegex(ValueError, "symlink"):
                mg.ModelFile(str(sidecar))

    def test_atx_rejects_wrong_small_role_and_bf16_overflow(self):
        self.plan.draft_atx = True
        with self.assertRaisesRegex(mg.S.ConvertError, "role/type/shape"):
            self.plan.small(self.src, "bf", "dflash.blk.0.attn_conv.base", 256, 256, section="dflash")
        with self.assertRaisesRegex(mg.S.ConvertError, "overflow"):
            mg.bf16(np.array([np.finfo(np.float32).max], dtype="<f4"))

    def test_atx_rejects_s4g64_as_target(self):
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        w.add_raw("blk.0.attn_q.weight", [64, 16], "S4G64_TEST", bytes(544))
        with patch.dict(TYPE_IDS, {"S4G64_TEST": 152}):
            w.write(self.file)
        with self.assertRaisesRegex(mg.S.ConvertError, "S4G64 role"):
            mg.Source(self.file, "muse-glimmer")
