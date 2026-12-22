"""Unit & conformance tests for tools/convert/fitq.py (FITQ 1.0)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitq  # noqa: E402


def _xorshift32_words(count: int) -> np.ndarray:
    x = 0x12345678
    out = np.empty(count, dtype=np.uint32)
    for i in range(count):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        out[i] = x
    return out


class TestFitqCodec(unittest.TestCase):
    # Normative 256-value tile vectors from FORMAT.md §6.8 (sum, check, w[0:2] fp32 hex)
    TILE_VECTORS = [
        ("t2",   0x3C99E99B, 32953, 0x0043D88E, 0xBF2DADD8, 0x3E824B99),
        ("t2p5", 0x3CA84241, 31815, 0x003F11F1, 0x3E17B545, 0xBE8D6D5D),
        ("t3",   0x3CAB35F1, 33981, 0x0040FF36, 0x3F5553CD, 0x3EA2C4EE),
        ("t3p5", 0x3E14F4B8,  5395, 0x000A6906, 0xBF3A2642, 0xBEADBD4F),
        ("t4",   0x3DF62ACF,  7444, 0x000E8E63, 0x3E0F8FFF, 0x3DCD16DA),
        ("t5",   0x3D073D59, 29464, 0x00395CEA, 0xBD4ACF58, 0x3E5BB5F4),
        ("t6",   0x3D16A4F8, 29236, 0x0038D490, 0xBE03C81C, 0xBCFB0341),
    ]

    def test_normative_tile_vectors_and_all_zero_invariant(self):
        srow = np.array([0x3555], dtype="<u2").view("<f2").astype(np.float32)[0]
        for name, unit_bits, want_sum, want_check, w0_bits, w1_bits in self.TILE_VECTORS:
            ct = fitq.CODE_TYPES[name]
            words = _xorshift32_words(ct.W).reshape(1, ct.W)
            q = fitq.decode_rings(words, 256, ct)[0]
            self.assertEqual(int(q.sum()), want_sum, name)
            chk = int((np.arange(1, 257, dtype=np.uint64) * q.astype(np.uint64)).sum()) & 0xFFFFFFFF
            self.assertEqual(chk, want_check, name)
            unit = struct.unpack("<f", struct.pack("<I", unit_bits))[0]
            w = ((q.astype(np.float32) - np.float32(ct.centre)) * np.float32(unit)) * srow
            got0, got1 = struct.unpack("<II", w[:2].tobytes())
            self.assertEqual(got0, w0_bits, name)
            self.assertEqual(got1, w1_bits, name)

            # All-zero invariant (§6.2, §6.3, §11.2)
            z = fitq.decode_rings(np.zeros((1, ct.W), dtype=np.uint32), 256, ct)
            self.assertTrue(np.all(z == 0), name)

    def test_short_ring_pad_bit_checks(self):
        # t2p5 ring 32: 10*8=80 bits in 3 words -> 16 pad bits in word 2
        ct_2p5 = fitq.CODE_TYPES["t2p5"]
        ok = np.array([[0x87985AA5, 0x155B24A3, 0x48200000]], dtype=np.uint32)
        self.assertTrue(fitq.check_ring_pad_bits(ok, 32, ct_2p5))
        q = fitq.decode_rings(ok, 32, ct_2p5)[0]
        self.assertEqual(int(q.sum()), 3584)
        bad = ok.copy()
        bad[0, 2] |= 1
        self.assertFalse(fitq.check_ring_pad_bits(bad, 32, ct_2p5))

        # t3p5 ring 32: coarse 6*8=48 bits in 2 words -> 16 coarse pad bits in word 1
        ct_3p5 = fitq.CODE_TYPES["t3p5"]
        ok35 = np.array([[0x87985AA5, 0x155B0000, 0x4820F4C4, 0x81B3AC98]], dtype=np.uint32)
        self.assertTrue(fitq.check_ring_pad_bits(ok35, 32, ct_3p5))
        q35 = fitq.decode_rings(ok35, 32, ct_3p5)[0]
        self.assertEqual(int(q35.sum()), 633)
        bad35 = ok35.copy()
        bad35[0, 1] |= 1
        self.assertFalse(fitq.check_ring_pad_bits(bad35, 32, ct_3p5))

    def test_expert_blob_plan_alignment(self):
        offs, total = fitq.fitq_expert_blob_plan(fitq.FITQ_TYPE_BASE + 2, fitq.FITQ_TYPE_BASE + 4, 2560, 1024)
        self.assertEqual(offs["gu_streams_off"], 64)
        for k, v in offs.items():
            self.assertEqual(v % 16, 0, k)
        self.assertEqual(total % 16, 0)

    def test_synthetic_fitq_roundtrip_and_expert_blob(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.fitq"
            n_embd, n_ff = 64, 32
            # Build minimal valid FITQ 1.0 container with 1 routed expert (t3 gate_up + t4 down) + 1 packedrow table
            rng = np.random.default_rng(42)
            gu_streams = rng.integers(0, 0xFFFFFFFF, size=((2 * n_ff // 16) * (n_embd // 16) * 24,), dtype=np.uint32).tobytes()
            gu_srow = np.full(2 * n_ff, 0.25, dtype="<f2").tobytes()
            gu_sout = np.array([0xAAAAAAAA, 0x55555555], dtype="<u4").tobytes()
            d_streams = rng.integers(0, 0xFFFFFFFF, size=((n_embd // 16) * (n_ff // 16) * 32,), dtype=np.uint32).tobytes()
            d_srow = np.full(n_embd, 0.125, dtype="<f2").tobytes()
            d_sout = np.array([0x12345678, 0x9ABCDEF0], dtype="<u4").tobytes()
            sin_gu = np.array([0xF0F0F0F0, 0x0F0F0F0F], dtype="<u4").tobytes()
            sin_d = np.array([0x33333333], dtype="<u4").tobytes()

            records_raw = {
                "L0.in.gu": ("signs", {"n": n_embd, "block": 64}, {"bits": sin_gu}, [n_embd], "signs", 0),
                "L0.in.d0": ("signs", {"n": n_ff, "block": 32}, {"bits": sin_d}, [n_ff], "signs", 0),
                "m.layers.0.mlp.experts.0.gate_up": (
                    "packed",
                    {"code": "t3", "effort": "1x", "unit": float(np.float32(0.02)), "centre": 32347 / 256.0,
                     "L": 32, "kS": 12, "V": 4, "rot_in": 64, "rot_out": 32, "sign_in": "L0.in.gu"},
                    {"out_signs": gu_sout, "s_row": gu_srow, "streams": gu_streams},
                    [2 * n_ff, n_embd], "experts", 0,
                ),
                "m.layers.0.mlp.experts.0.down": (
                    "packed",
                    {"code": "t4", "effort": "1x", "unit": float(np.float32(0.12)), "centre": 7296 / 256.0,
                     "L": 32, "kS": 16, "V": 4, "rot_in": 32, "rot_out": 64, "sign_in": "L0.in.d0"},
                    {"out_signs": d_sout, "s_row": d_srow, "streams": d_streams},
                    [n_embd, n_ff], "experts", 0,
                ),
            }

            payload = bytearray()
            tensors_hdr = {}
            tsha = {}
            for tname in sorted(records_raw):
                kind, extra, parts_map, shape, role, layer = records_raw[tname]
                parts_hdr = {}
                h = hashlib.sha256()
                for pname in sorted(parts_map):
                    if len(payload) % 64:
                        payload.extend(b"\0" * (64 - len(payload) % 64))
                    off = len(payload)
                    data = parts_map[pname]
                    payload.extend(data)
                    parts_hdr[pname] = [off, len(data)]
                    h.update(data)
                tsha[tname] = h.hexdigest()
                rec = {"kind": kind, "layer": layer, "role": role, "shape": shape, "parts": parts_hdr}
                rec.update(extra)
                tensors_hdr[tname] = rec

            def canon_json(obj) -> bytes:
                return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")

            wsha = hashlib.sha256(canon_json({"tensor_sha256": tsha, "tensors": tensors_hdr})).hexdigest()
            hdr_obj = {
                "format": "FITQ",
                "version": 1,
                "meta": {
                    "snapshot": "1.0",
                    "names": {"embedding": "emb", "experts": "mlp.experts", "head": "lm_head", "layers": "m.layers."},
                    "tensor_sha256": tsha,
                    "weights_sha256": wsha,
                    "signature": "0" * 64,
                },
                "tensors": tensors_hdr,
            }
            raw_zero = canon_json(hdr_obj)
            sig = hashlib.sha256(raw_zero).hexdigest()
            hdr_obj["meta"]["signature"] = sig
            raw_hdr = canon_json(hdr_obj)
            H = ((16 + len(raw_hdr) + 63) // 64) * 64 - 16
            p.write_bytes(b"FITQ" + struct.pack("<IQ", 1, H) + raw_hdr + b" " * (H - len(raw_hdr)) + bytes(payload))

            ff = fitq.FitqFile(p, verify_payload=True)
            blob = fitq.pack_fitq_expert_blob(
                ff, "m.layers.0.mlp.experts.0.gate_up", "m.layers.0.mlp.experts.0.down",
                fitq.FITQ_TYPE_BASE + 2, fitq.FITQ_TYPE_BASE + 4, n_embd, n_ff,
            )
            magic, gu_code, d_code, rig, rog, rid, rod, ugu, ud = struct.unpack_from("<IHHHHHHff", blob, 0)
            self.assertEqual(magic, fitq.FITQ_BLOB_MAGIC)
            self.assertEqual((gu_code, d_code), (2, 4))
            self.assertEqual((rig, rog, rid, rod), (64, 32, 32, 64))
            self.assertAlmostEqual(ugu, 0.02, places=6)
            self.assertAlmostEqual(ud, 0.12, places=6)

    def test_golden_vectors_if_present(self):
        env_vdir = os.environ.get("FITQ_VECTORS_DIR")
        if not env_vdir:
            return
        vdir = Path(env_vdir)
        exp = json.loads((vdir / "EXPECTED.json").read_text(encoding="utf-8"))
        for rel, fexp in exp["files"].items():
            ff = fitq.FitqFile(vdir / rel, verify_payload=True)
            for tname, texp in fexp["tensors"].items():
                k = texp["kind"]
                if k in ("packed", "plain8"):
                    rot = ff.decode_rotated(tname)
                    self.assertEqual(hashlib.sha256(rot.tobytes()).hexdigest(), texp["rotated_f32_sha256"])
                    orig = ff.decode_original(tname)
                    ref = np.frombuffer(base64.b64decode(texp["orig_f32_b64"]), dtype="<f4").reshape(orig.shape)
                    for r in range(orig.shape[0]):
                        rmax = float(np.max(np.abs(ref[r])))
                        err = float(np.max(np.abs(orig[r] - ref[r])))
                        if rmax > 0:
                            self.assertLessEqual(err, (2.0 ** -22) * rmax)
                        else:
                            self.assertEqual(err, 0.0)
                elif k in ("int8row", "packedrow"):
                    vals = ff.decode_table_rows(tname)
                    self.assertEqual(hashlib.sha256(vals.tobytes()).hexdigest(), texp["values_f32_sha256"])
                elif k == "exact":
                    raw = ff.read_part(tname, "data")
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), texp["raw_sha256"])
                elif k == "signs":
                    neg = ff.read_signs_bool(tname).astype(np.uint8)
                    self.assertEqual(hashlib.sha256(neg.tobytes()).hexdigest(), texp["neg_sha256"])


if __name__ == "__main__":
    unittest.main()
