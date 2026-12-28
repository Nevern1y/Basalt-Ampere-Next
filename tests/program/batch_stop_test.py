#!/usr/bin/env python3
"""A batch slot stopped by its client holds what the client saw (`--serve` with two slots, `--spec 1 --prompt-cache 1`).

    batch_stop_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

A client that stops a reply at a token (a thinking budget) continues the conversation with the tokens it kept and a
close of its own. The engine answers a BSTOP before the next window feeds a token, like the solo loop does, so the slot
holds at most the one window that was already running and the continuation reads only its tail. A slot that ran one more
window held a token the client never saw: the continuation did not match and read the whole reply again through the
prompt path, whose cells differ from the decode windows' in the last bits.

For several stop points the test reads J tokens of a reply in slot 0, sends BSTOP, then sends the conversation as the
client keeps it (the prompt, the J tokens, a token of its own) and checks that all but the tail is reused.
"""
from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STOPS = (6, 17, 40)


def default_fixtures(model: str) -> Path:
    base = ROOT / "data" / "bench"
    low = Path(model).name.lower()
    if "inkling" in low and (base / "inkling2" / "conv.ids").is_file():
        return base / "inkling2"
    return base


class Engine:
    # Pipes cannot be select()ed on Windows. Keep draining stdout even during QUIT.
    _READ_TIMEOUT = 120

    def __init__(self, cmd: list[str], log_path: Path):
        self._log_path = log_path
        self._lines: queue.SimpleQueue[str | Exception | None] = queue.SimpleQueue()
        with log_path.open("w") as log:
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                      text=True, bufsize=1)
        self._reader = threading.Thread(target=self._drain, daemon=True)
        try:
            self._reader.start()
            self.info: dict[str, str] = {}
            while True:
                parts = self.read("READY").split()
                if parts[0] == "READY":
                    break
                if parts[0] == "INFO":
                    for item in parts[1:]:
                        key, _, value = item.partition("=")
                        self.info[key] = value
        except BaseException:
            self.stop()
            raise

    def _drain(self) -> None:
        try:
            with self.p.stdout as stdout:
                for line in stdout:
                    if line.strip():
                        self._lines.put(line.rstrip("\n"))
        except (OSError, UnicodeError) as exc:
            self._lines.put(exc)
        finally:
            self._lines.put(None)

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self, waiting_for: str = "reply") -> str:
        try:
            line = self._lines.get(timeout=self._READ_TIMEOUT)
        except queue.Empty as exc:
            raise RuntimeError(f"engine timed out waiting for {waiting_for}") from exc
        if isinstance(line, Exception):
            raise line
        if line is None:
            raise RuntimeError(f"engine EOF waiting for {waiting_for} (exit status: {self.p.poll()})")
        if line.startswith("ERR"):
            raise RuntimeError(f"engine error waiting for {waiting_for}: {line}")
        return line

    def stop(self) -> None:
        if self.p.stdin.closed:
            return
        try:
            # All callers stop in finally. A failed startup or protocol exchange may
            # leave the child unable to read QUIT; do not wait for it to cooperate.
            if sys.exception() is None:
                if self.p.poll() is not None:
                    raise RuntimeError(f"engine exited before QUIT with status {self.p.returncode}")
                self.send("QUIT")
                if self.p.wait(timeout=60):
                    raise RuntimeError(f"engine exited with status {self.p.returncode}")
        finally:
            error = sys.exception()
            try:
                if self.p.poll() is None:
                    self.p.kill()
                    self.p.wait(timeout=60)
                if self._reader.ident is not None:
                    self._reader.join(timeout=5)
                else:
                    self.p.stdout.close()
                self.p.stdin.close()
            except (OSError, subprocess.TimeoutExpired) as exc:
                if error is None:
                    raise
                error.add_note(f"engine cleanup: {exc}")
            if error is not None:
                # The surrounding TemporaryDirectory will remove the log on unwind.
                try:
                    with self._log_path.open("rb") as log:
                        size = log.seek(0, 2)
                        log.seek(max(0, size - 4096))
                        tail = log.read().decode("utf-8", errors="replace").strip()
                    error.add_note(f"{self._log_path.name} tail:\n{tail or '(empty)'}")
                except OSError as exc:
                    error.add_note(f"cannot read {self._log_path.name}: {exc}")


def admit(eng: Engine, ids: list[int], max_new: int) -> tuple[list[int], int]:
    """BGEN into slot 0: the tokens the admission wrote and the tokens it reused; the slot decodes on."""
    eng.send(f"BGEN 0 {max_new} {','.join(map(str, ids))}")
    toks: list[int] = []
    reused = -1
    while True:
        f = eng.read("BADM").split()
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "BADM":
            if f[1:] not in (["0", "1"], ["0", "2"]):
                raise RuntimeError("slot 0 did not go on decoding")
            return toks, reused
        elif f[0] in ("BT", "BDONE"):
            raise RuntimeError(f"unexpected {f[0]} before BADM")


def _stop_slot(eng: Engine) -> None:
    eng.send("BSTOP 0")
    while True:
        f = eng.read("BDONE").split()
        if f[0] == "BDONE":
            if f[1] != "0":
                raise RuntimeError("wrong slot stopped")
            return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    prompt = [int(t) for t in (fixtures / "conv.ids").read_text().splitlines()[0].split(",") if t.strip()][:200]

    failures = 0
    with tempfile.TemporaryDirectory(prefix="basalt_batch_stop_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2", "--spec", "1",
                      "--prompt-cache", "1", "--max-context", "4096", *extra], Path(tmp) / "engine.log")
        try:
            for j in STOPS:
                toks, _ = admit(eng, prompt, 512)
                while len(toks) < j:
                    f = eng.read("BT").split()
                    if f[0] == "BT":
                        toks.extend(int(x) for x in f[2:])
                    elif f[0] == "BDONE":
                        raise RuntimeError(f"slot ended after {len(toks)} tokens before stop point {j}")
                _stop_slot(eng)
                conversation = prompt + toks[:j] + [prompt[-1]]
                _, reused = admit(eng, conversation, 2)
                _stop_slot(eng)
                want = len(prompt) + j - 1
                ok = reused >= want
                print(f"stop after {j} tokens: continuation reused {reused} of {len(conversation) - 1} (at least {want}): "
                      f"{'ok' if ok else 'FAIL'}")
                failures += not ok
        finally:
            eng.stop()
    if failures:
        print(f"batch_stop_test: {failures} stop points re-read the reply")
        return 1
    print("batch_stop_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
