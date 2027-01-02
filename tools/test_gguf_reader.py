"""BASALT_GGUF_BIN=path/to/basalt-gguf (with Muse built) python -m unittest tools.test_gguf_reader"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402

CLI = Path(os.environ.get("BASALT_GGUF_BIN", TOOLS.parent / "bin" / ("basalt-gguf.exe" if os.name == "nt" else "basalt-gguf")))


@unittest.skipUnless(CLI.is_file(), "build basalt-gguf with Muse and set BASALT_GGUF_BIN")
class GgufCheckTest(unittest.TestCase):
    def test_row_geometry_and_unknown_types(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(TYPE_IDS, I8_F32=218, EXL3R=181, unknown=0xFFFFFFFF):
            for ty, shape, size, bad, unknown in (
                ("I8_F32", [32, 2], 72, 0, 0),
                ("I8_F32", [48, 2], 108, 1, 0),  # whole blocks only if flattened
                ("I8_F32", [32, 0], 0, 1, 0),
                # Supply exactly the payload a wrapping uint64 calculation would accept.
                ("I8_F32", [32, (1 << 59) + 1], 36, 1, 0),  # element count overflow
                ("I8_F32", [32, (1 << 64) // 36 + 1], 36 - (1 << 64) % 36, 1, 0),  # byte count overflow
                ("Q8_0", [48, 2], 102, 1, 0),
                ("EXL3R", [24, 2], 10, 1, 0),  # known type, invalid dynamic width
                ("unknown", [32, 2], 72, 0, 1),
            ):
                with self.subTest(ty=ty, shape=shape):
                    w = GGUFWriter()
                    w.add("general.architecture", "museglimmer")
                    for key in ("block_count", "embedding_length", "attention.head_count", "attention.sliding_window",
                                "feed_forward_length"):
                        w.add("museglimmer." + key, 32, "u32")
                    w.add_raw("blk.0.attn_q.weight", shape, ty, bytes(size))
                    path = w.write(Path(tmp) / "check.gguf")
                    result = subprocess.run([str(CLI), str(path), "--check"], capture_output=True, text=True)
                    self.assertIn("architecture guard: PASS", result.stdout)
                    self.assertIn(f"geometry bracket: {bad} out of range, {unknown} types unknown", result.stdout)
                    self.assertEqual(result.returncode, int(bool(bad or unknown)), result.stdout + result.stderr)
