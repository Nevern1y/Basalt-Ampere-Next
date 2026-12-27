#!/usr/bin/env python3
"""A pass that continues a reply takes no turn checkpoint inside it (`--serve --prompt-cache 1`).

    reply_checkpoint_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

With a chain of one checkpoint, the turn boundary of a prompt is what the chat's next turn mounts through (the reply
it wrote, thinking included, is not sent back). The pass that follows a thinking budget extends the prompt by the
reply so far: a checkpoint at its last token would replace the turn boundary and the next turn would read everything
again. `reply=N` names where the reply begins. The test runs a prompt, a continuation of it with and without the key,
then a next turn that diverges inside the reply, and checks what each leaves to reuse.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine, default_fixtures


def _run(eng: Engine, keys: str, ids: list[int]) -> int:
    """One GEN to its DONE: the tokens it reused."""
    eng.send(f"GEN 4{keys} {','.join(map(str, ids))}")
    reused = None
    while True:
        fields = eng.read("DONE").split()
        if fields[0] == "REUSED":
            reused = int(fields[1])
        elif fields[0] == "DONE":
            if reused is None or int(fields[8]) != reused:
                raise RuntimeError(f"inconsistent reuse: REUSED {reused}, DONE {fields[8]}")
            return reused


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    ids = [int(t) for t in (fixtures / "conv.ids").read_text().splitlines()[0].split(",") if t.strip()]
    third = len(ids) // 3
    prompt, reply, other = ids[:third], ids[third:2 * third], ids[2 * third:3 * third]
    n = len(prompt)

    results = {}
    with tempfile.TemporaryDirectory(prefix="basalt_reply_ckpt_") as tmp:
        for name, keys in (("with reply=N", f" reply={n}"), ("without", "")):
            eng = Engine([args.engine, "--model", args.model, "--serve", "--prompt-cache", "1", "--max-context", "4096", *extra],
                         Path(tmp) / "engine.log")
            try:
                _run(eng, "", prompt)                            # the turn boundary becomes the chain's checkpoint
                _run(eng, keys, prompt + reply)                  # the pass that continues the reply
                results[name] = _run(eng, "", prompt + other)    # the next turn: the reply is not sent back
            finally:
                eng.stop()
    ok = results["with reply=N"] >= n - 1 and results["without"] < n - 1
    print(f"next turn reused {results['with reply=N']} tokens with reply=N and {results['without']} without "
          f"(the prompt is {n}): {'ok' if ok else 'FAIL'}")
    if not ok:
        return 1
    print("reply_checkpoint_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
