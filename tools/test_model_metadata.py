"""docs/models/models.json, which other sites read: well formed, and one entry for every model of the engine's model registry."""
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = json.loads((ROOT / "docs/models/models.json").read_text(encoding="utf-8"))["models"]
KEYS = {"id", "name", "type", "maxContext", "input", "maxGpus", "expertsInRam", "pack", "guide"}


def engine_names():
    table = (ROOT / "src/models/registry_table.cpp").read_text(encoding="utf-8").split("// registry:begin", 1)[1].split("// registry:end", 1)[0]
    return set(re.findall(r'^\s*\{"([^"]+)", "', table, re.M))


def test_one_entry_per_engine_model():
    ids = [m["id"] for m in MODELS]
    assert len(ids) == len(set(ids))
    assert set(ids) == engine_names()


def test_entries():
    for m in MODELS:
        assert set(m) == KEYS, m["id"]
        assert m["type"] in ("moe", "dense"), m["id"]
        assert m["input"][0] == "text" and set(m["input"]) <= {"text", "image", "video", "audio"}, m["id"]
        assert m["maxContext"] > 0 and m["maxGpus"] >= 1 and isinstance(m["expertsInRam"], bool), m["id"]
        assert m["pack"] is None or m["pack"].startswith("https://huggingface.co/"), m["id"]
        assert (ROOT / "docs/models" / m["guide"]).is_file(), m["id"]


def test_matches_binary_capabilities():
    binary = Path(os.environ.get("BASALT_ENGINE_BIN") or (ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")))
    if not binary.is_file():
        return
    caps = json.loads(subprocess.check_output([str(binary), "--capabilities"], text=True, encoding="utf-8"))
    shapes = {shape["model"]: (model, shape) for model in caps["models"] for shape in model["shapes"]}
    assert set(shapes) == {entry["id"] for entry in MODELS}
    assert len(MODELS) == len(shapes)
    for entry in MODELS:
        model, shape = shapes[entry["id"]]
        assert model["registered"] == model["compiled"], entry["id"]
        assert (entry["type"] == "moe") == (shape["experts"] != 0), entry["id"]
        if not model["registered"]:
            continue
        assert model["max_slots"] >= 1, entry["id"]
        assert entry["maxGpus"] <= max(1, *model["max_cards"].values()), entry["id"]
        assert ("image" not in entry["input"]) or model["vision"], entry["id"]
