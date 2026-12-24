"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
    BASALT_QWEN4_GGUF_DIR=<dir with moe/moe.gguf, nople/nople.gguf, dense/dense.gguf> ...   # also converts the real tiny GGUFs
    (those come from ~/poc/qwen4/mk_gguf.py: tiny transformers checkpoints through llama.cpp's convert_hf_to_gguf.py at 74e7f4465)"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from model_file import ModelFile  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0), TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})

    def test_qwen4_35b_default_name_and_embedded_mtp_layers(self):
        arch = A.for_architecture("qwen4exp")
        self.assertEqual(
            arch.default_name("Qwen4-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf", {"qwen4exp.embedding_length": 2048}),
            "Qwen4-35B-A3B Uncensored-HauhauCS-Aggressive-Q4_K_P",
        )
        self.assertEqual(
            arch.default_name("Qwen4-35B-A3B-Swift-Q8_0-BF16PLE-00001-of-00002.gguf", {"qwen4exp.embedding_length": 2048}),
            "Qwen4-35B-A3B Swift-Q8_0-BF16PLE",
        )
        self.assertEqual(arch.mtp_layers({"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}), [40])
        self.assertEqual(arch.mtp_layers({"qwen4exp.block_count": 40, "qwen4exp.nextn_predict_layers": 0}), [])


class Qwen4FineTuneConvertTest(unittest.TestCase):
    def test_q8_0_moe_bf16_ple_and_multipart_v3_convert_and_verify(self):
        import contextlib
        import io
        import convert
        import verify_pack
        from gguf_writer import GGUFWriter
        from model_file import ModelFile

        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            g = GGUFWriter()
            g.add("general.architecture", "qwen4exp")
            g.add("general.license", "apache-2.0")
            g.add("qwen4exp.block_count", 1, "u32")
            g.add("qwen4exp.embedding_length", 64, "u32")
            g.add("qwen4exp.expert_count", 2, "u32")
            g.add("qwen4exp.expert_feed_forward_length", 32, "u32")
            g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
            g.add("tokenizer.chat_template", "{{ messages }}")
            g.add_f32("token_embd.weight", rng.standard_normal((64, 4)).astype(np.float32))
            ple_bf16 = rng.integers(0, 100, size=(8, 64), dtype=np.uint16)
            g.add_raw("per_layer_token_embd.weight", [64, 8], "BF16", ple_bf16.tobytes())
            g.add_f32("blk.0.ffn_gate_inp.weight", rng.integers(-4, 5, size=(64, 2)).astype(np.float32))
            g.add_raw("blk.0.ffn_gate_exps.weight", [64, 32, 2], "Q8_0", bytes(2 * 32 * 68))
            g.add_raw("blk.0.ffn_up_exps.weight", [64, 32, 2], "Q8_0", bytes(2 * 32 * 68))
            g.add_raw("blk.0.ffn_down_exps.weight", [32, 64, 2], "Q8_0", bytes(2 * 64 * 34))
            g.add_f32("blk.0.hc_attn_down.weight", np.zeros((64, 4), dtype=np.float32))
            g.add_f32("output_hc_up.weight", np.zeros((64, 4), dtype=np.float32))
            src = t / "Qwen4-35B-A3B-Swift-Q8_0-BF16PLE-00001-of-00001.gguf"
            g.write(src)

            orig_tok = convert.export_tokenizer
            tok = {"tokenizer.json": b"{}", "vocab.json": b'{"a":0,"b":1,"c":2,"d":3}',
                   "merges.txt": b"a b\n", "token_type.json": b"[1,1,1,1]",
                   "chat_template.jinja": b"{{ messages }}"}

            def fake_tok(_first, out_dir):
                d = Path(out_dir) / "tokenizer"
                d.mkdir(parents=True, exist_ok=True)
                for k, v in tok.items():
                    (d / k).write_bytes(v)
                return sorted(d.iterdir())

            convert.export_tokenizer = fake_tok
            try:
                out_v3 = t / "Qwen4-Q8-01.basalt"
                args = convert.argparse.Namespace(
                    gguf=[str(src)], mmproj=None, hf_dir=None, dspark=None, dfly=None,
                    sections_from=None, mtp_source=None, mtp_dense=None, draft_vocab=None,
                    out=str(out_v3), name=None, compat_bf16=False, no_vision=True,
                    force=True, dry_run=False, workers=1, max_part_gib=0.003,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    convert.convert(args)
                mf = ModelFile(str(out_v3))
                self.assertEqual(mf.version, 3)
                self.assertGreaterEqual(mf.part_count, 2)
                meta = json.loads(mf.read("meta"))
                self.assertEqual(meta["name"], "Qwen4-35B-A3B Swift-Q8_0-BF16PLE")
                self.assertEqual(meta["tensors"]["per_layer_token_embd.weight"]["type"], "BF16")
                self.assertEqual(meta["license"]["name"], "Apache License 2.0")
                with contextlib.redirect_stdout(io.StringIO()):
                    ok = verify_pack.verify(str(out_v3), str(src), workers=2)
                self.assertTrue(ok)
            finally:
                convert.export_tokenizer = orig_tok


@unittest.skipUnless(os.environ.get("BASALT_QWEN4_GGUF_DIR"), "set BASALT_QWEN4_GGUF_DIR to convert llama.cpp's tiny Qwen4 GGUFs")
class TinyGgufTest(unittest.TestCase):
    def convert(self, kind):
        d = Path(os.environ["BASALT_QWEN4_GGUF_DIR"]) / kind / f"{kind}.gguf"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.basalt"
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--gguf", str(d), "--out",
                                  str(out), "--no-vision"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            index = {line.split()[0] for line in mf.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
            return set(mf.names()), meta, index | set(meta["tensors"])

    def test_moe_with_ple(self):
        names, meta, tensors = self.convert("moe")
        self.assertIn("experts", names)
        self.assertLessEqual({"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
                              "blk.3.hc_attn_down.weight", "blk.3.hc_ffn_inject.weight", "per_layer_token_embd.weight"}, tensors)
        self.assertFalse([n for n in tensors if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "qwen4")

    def test_without_ple(self):
        names, meta, tensors = self.convert("nople")
        self.assertNotIn("per_layer_token_embd.weight", tensors)
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.")])

    def test_dense_has_no_experts_section(self):
        names, meta, tensors = self.convert("dense")
        self.assertFalse([n for n in names if n.startswith("experts")])
        self.assertLessEqual({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.3.ffn_down.weight"}, tensors)
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "qwen4exp")
        self.assertEqual(meta["gguf_kv"]["qwen4exp.feed_forward_length"], 384)


if __name__ == "__main__":
    unittest.main()
