"""End-to-end tests for tools/convert/checkpoint_museglimmer_exl3.py: the mini Muse Glimmer release and drafter of the NVFP4
tests with random EXL3 matrices in place of the NVFP4 ones, converted with convert.py --exl3 and checked against the
checkpoints' bytes and exl3.py's decoder."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import exl3 as X  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_drafter as TD  # noqa: E402
from model_file import ModelFile  # noqa: E402

RATES = (3, 4, 5, 6, 7, 8)   # half bits per weight


def to_exl3(d: pathlib.Path, tens: dict, file: str) -> dict:
    """Rewrite the mini release in `d` as an EXL3 checkpoint with a BF16 embedding; its tensors."""
    rng = np.random.default_rng(3)
    out, i = {}, 0

    def matrix(stem, k, rows):
        nonlocal i
        R, k2 = (rows + 127) // 128 * 128, RATES[i % len(RATES)]
        i += 1
        shape = (k // 16, R // 16, 8 * k2)
        out[stem + ".trellis"] = ("I16", shape, rng.integers(0, 1 << 16, shape, np.uint16).tobytes())
        for part, n in (("suh", k), ("svh", R)):
            out[f"{stem}.{part}"] = ("F16", (n,), (rng.standard_normal(n) * 0.1).astype("<f2").tobytes())
        out[stem + ".mul1"] = ("I32", (), X.MUL1_MULT.to_bytes(4, "little"))

    for name, (dt, shape, raw) in tens.items():
        if name == T.TEXT + "embed_tokens.weight":
            out[name] = ("BF16", (T.V, T.H), rng.integers(0, 0x7F00, (T.V, T.H), np.uint16).tobytes())
        elif dt == "U8":
            matrix(name.removesuffix(".weight"), shape[1] * 2, shape[0])
        elif name.endswith("kernel_projection.weight"):
            matrix(name.removesuffix(".weight"), shape[1], shape[0])
        elif name == "candidate_selector.hidden_projection.weight":
            x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            out[name] = ("F16", shape, x.astype("<f2").tobytes())
        elif not name.endswith(("weight_scale", "weight_scale_2", "input_scale")):
            out[name] = (dt, shape, raw)
    T.write_safetensors(d / file, out)
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1"}
    (d / "config.json").write_text(json.dumps(cfg))
    return out


def run(*args):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args)], capture_output=True, text=True)


class MuseGlimmerExl3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = pathlib.Path(tmp.name)
        cls.rel, cls.draft, cls.pack = cls.d / "rel", cls.d / "draft", cls.d / "mini.basalt"
        cls.rel.mkdir()
        cls.draft.mkdir()
        cls.src = to_exl3(cls.rel, T.Release(cls.rel).tens, "model-00001-of-00001.safetensors")
        with mock.patch.object(TD, "GROUP", 8):   # 128 kernel outputs: a whole Hadamard block
            cls.dsrc = to_exl3(cls.draft, TD.Drafter(cls.draft).tens, "model.safetensors")
        r = run("--exl3", cls.rel, "--drafter", cls.draft, "--out", cls.pack)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))
        cls.gguf = bytes(cls.m.read("gguf"))

    def tensor(self, name):
        t = self.meta["tensors"][name]
        return self.gguf[t["offset"]:t["offset"] + t["bytes"]], t

    @staticmethod
    def weight(src, stem):
        tr, su, sv = (src[f"{stem}.{p}"] for p in ("trellis", "suh", "svh"))
        return X.weight(np.frombuffer(tr[2], "<u2").reshape(tr[1]), np.frombuffer(su[2], "<f2"), np.frombuffer(sv[2], "<f2"))

    def test_every_matrix_is_the_checkpoints_bytes(self):
        pairs = {"output": "lm_head"}
        for l in range(T.L):
            for a, b in (("attn_q", "self_attn.q_proj"), ("attn_gate", "self_attn.gate_proj"), ("attn_k", "self_attn.k_proj"),
                         ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"), ("ffn_gate", "mlp.gate_proj"),
                         ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")):
                pairs[f"blk.{l}.{a}"] = f"{T.TEXT}layers.{l}.{b}"
        for dst, stem in pairs.items():
            raw, t = self.tensor(dst + ".weight")
            shape = self.src[stem + ".trellis"][1]
            self.assertEqual(raw, b"".join(self.src[f"{stem}.{p}"][2] for p in ("trellis", "suh", "svh")), dst)
            self.assertEqual((t["type_id"], t["shape"]),
                             (160 + shape[2] // 8, [shape[0] * 16, T.V if dst == "output" else shape[1] * 16]))
        self.assertEqual(self.tensor("token_embd.weight")[0], self.src[T.TEXT + "embed_tokens.weight"][2])
        self.assertEqual({t["type_id"] for t in self.meta["tensors"].values()}, {0, 30, *range(163, 169)})

    def test_layer_norms_are_folded_and_the_final_one_is_not(self):
        for name, src, bias in (("blk.1.post_ffw_norm.weight", T.TEXT + "layers.1.post_feedforward_layernorm.weight", 1),
                                ("output_norm.weight", T.TEXT + "norm.weight", 0)):
            w = (np.frombuffer(self.src[src][2], "<u2").astype("<u4") << 16).view("<f4")
            np.testing.assert_array_equal(np.frombuffer(self.tensor(name)[0], "<f4"), np.float32(bias) + w)

    def test_fc_slices_add_up_and_the_kernels_keep_their_bits(self):
        whole = self.weight(self.dsrc, "fc")
        for j in range(len(TD.TARGETS)):
            raw, t = self.tensor(f"dflash.fc.{j}.weight")
            K, R = t["shape"]
            words = 8 * (t["type_id"] - 160)
            n = K * R * words // 256
            u = np.frombuffer(raw, "<u2")
            w = X.weight(u[:n].reshape(K // 16, R // 16, words), u[n:n + K].view("<f2"), u[n + K:].view("<f2"))
            np.testing.assert_array_equal(w, whole[j * K:(j + 1) * K])
        raw, t = self.tensor("dflash.blk.1.ffn_conv.weight")
        stem = "layers.1.mlp_conv.kernel_projection"
        self.assertIn(t["type_id"], range(163, 169))
        self.assertEqual(raw, b"".join(self.dsrc[stem + "." + k][2] for k in ("trellis", "suh", "svh")))

    def test_metadata_has_no_vision(self):
        kv = self.meta["gguf_kv"]
        self.assertTrue(kv["museglimmer.native_gguf"] and kv["museglimmer.native_exl3"])
        self.assertEqual((kv["museglimmer.dflash.target_layers"], kv["museglimmer.dflash.conv_group"]), (TD.TARGETS, 8))
        self.assertFalse([k for k in kv if ".vision." in k])

    def test_verify_and_dry_run(self):
        args = ("--exl3", self.rel, "--drafter", self.draft)
        r = run(*args, "--verify", self.pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotEqual(run("--exl3", self.rel, "--verify", self.pack).returncode, 0)
        bad = self.d / "bad.basalt"
        data = bytearray(self.pack.read_bytes())
        t = self.meta["tensors"]["blk.1.ffn_up.weight"]
        data[self.m.section("gguf")[0] + t["offset"] + 5] ^= 1
        bad.write_bytes(data)
        self.assertNotEqual(run(*args, "--verify", bad).returncode, 0)
        r = run(*args, "--out", self.d / "dry.basalt", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, rf"gguf +\d+ +{len(self.gguf)}\n")
        self.assertFalse((self.d / "dry.basalt").exists() or list(self.d.glob("*.partial")))

    def test_ring_single_and_sharded_with_drafter(self):
        import shutil
        import museglimmer_gguf as gg
        rng = np.random.default_rng(417)
        stem = T.TEXT + "embed_tokens"
        data = dict(self.src)
        del data[stem + ".weight"]
        signs = rng.choice([-1, 1], size=(T.H // X.RING, X.RING)).astype("<f2")
        rows = rng.integers(0, 65536, size=(T.V, len(signs), 33), dtype=np.uint16)
        rows[:, :, 0] = np.float16(0.125).view(np.uint16)
        rows = rows.reshape(T.V, -1)
        data[stem + ".signs"] = ("F16", signs.shape, signs.tobytes())
        data[stem + ".trellis"] = ("I16", rows.shape, rows.tobytes())
        expected = gg.bf16(X.embedding_rows(rows, signs))
        for count in (1, 2):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                directory = pathlib.Path(tmp)
                for path in self.rel.iterdir():
                    if path.suffix != ".safetensors":
                        shutil.copy(path, directory)
                for i in range(count):
                    fname = "model.safetensors" if count == 1 else f"model-{i + 1:05}-of-00002.safetensors"
                    T.write_safetensors(directory / fname, dict(list(data.items())[i::count]))
                out = directory / "ring.basalt"
                args = ("--exl3", directory, "--drafter", self.draft)
                for option in ("--out", "--verify"):
                    r = run(*args, option, out)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                pack = ModelFile(str(out))
                t = json.loads(pack.read("meta"))["tensors"]["token_embd.weight"]
                self.assertEqual(pack.read("gguf")[t["offset"]:t["offset"] + t["bytes"]], expected)
                shard = directory / fname
                shard.write_bytes(shard.read_bytes()[:-1])
                self.assertNotEqual(run(*args, "--out", out, "--dry-run").returncode, 0)

    def test_force_cannot_overwrite_checkpoint_or_drafter(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            src = shutil.copytree(self.rel, pathlib.Path(tmp) / "model")
            draft = shutil.copytree(self.draft, pathlib.Path(tmp) / "assistant")
            for path in (src / "config.json", src / "model-00001-of-00001.safetensors", draft / "model.safetensors"):
                with self.subTest(path=path):
                    before = path.read_bytes()
                    r = run("--exl3", src, "--drafter", draft, "--out", path, "--force")
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn("refusing to replace source", r.stderr)
                    self.assertEqual(path.read_bytes(), before)

    def test_sharded_drafter_mixed_conv_and_force(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            draft = pathlib.Path(tmp)
            shutil.copy(self.draft / "config.json", draft)
            # Keep one kernel projection in BF16 and its partner in EXL3.
            stem = "layers.0.attention_conv.kernel_projection"
            data = {k: v for k, v in self.dsrc.items() if not k.startswith(stem + ".")}
            conv = np.arange(128 * T.H, dtype="<u2").reshape(128, T.H)
            data[stem + ".weight"] = ("BF16", conv.shape, conv.tobytes())
            for i in range(2):
                T.write_safetensors(draft / f"model-{i + 1:05}-of-00002.safetensors", dict(list(data.items())[i::2]))
            out = draft / "result.basalt"
            out.write_bytes(b"old pack")
            args = ("--exl3", self.rel, "--drafter", draft)
            for operation in (("--out", out, "--force"), ("--verify", out)):
                r = run(*args, *operation)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            pack = ModelFile(str(out))
            index = json.loads(pack.read("meta"))["tensors"]
            tensor = index["dflash.blk.0.attn_conv.weight"]
            self.assertEqual(tensor["type"], "BF16")
            self.assertEqual(pack.read("gguf")[tensor["offset"]:tensor["offset"] + tensor["bytes"]], conv.tobytes())
            self.assertIn(index["dflash.blk.0.ffn_conv.weight"]["type_id"], range(163, 169))
            shutil.copy(self.draft / "model.safetensors", draft)
            r = run(*args, "--out", out, "--force")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("both single and sharded", r.stderr)
            self.assertTrue(pack.verify("gguf"))

    def test_selector_width_rejected_before_writing(self):
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            draft = pathlib.Path(folder) / "draft"
            shutil.copytree(self.draft, draft)
            cfg = draft / "config.json"
            data = json.loads(cfg.read_text(encoding="utf-8"))
            data["dflash_config"]["selector_top_k"] = 8
            cfg.write_text(json.dumps(data), encoding="utf-8")
            out = draft.parent / "bad.basalt"
            result = run("--exl3", self.rel, "--drafter", draft, "--out", out)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("selector_top_k=16", result.stderr + result.stdout)
            self.assertFalse(out.exists())

    def test_refusals(self):
        def change(name, value):
            with tempfile.TemporaryDirectory() as tmp:
                d = pathlib.Path(tmp)
                for p in self.rel.iterdir():
                    (d / p.name).write_bytes(p.read_bytes())
                T.write_safetensors(d / "model-00001-of-00001.safetensors", {**self.src, name: value})
                r = run("--exl3", d, "--out", d / "x.basalt")
                self.assertFalse((d / "x.basalt").exists() or list(d.glob("*.partial")))
                return r.returncode, r.stderr
        for name, value, message in (
                ("lm_head.mul1", ("I32", (), b"\1\0\0\0"), "mul1 codebook"),
                ("lm_head.svh", ("F16", (T.V,), bytes(2 * T.V)), "lm_head.svh is F16"),
                ("lm_head.suh", ("F16", (T.H,), b"\0\x7c" * T.H), "non-finite"),
                (T.TEXT + "layers.0.extra", ("F16", (1,), b"\0\0"), "no pack counterpart")):
            code, err = change(name, value)
            self.assertNotEqual(code, 0, name)
            self.assertIn(message, err)
        r = run("--exl3", self.rel, "--sections-from", self.pack, "--out", self.d / "y.basalt")
        self.assertEqual(r.returncode, 2, r.stderr)


if __name__ == "__main__":
    unittest.main()
