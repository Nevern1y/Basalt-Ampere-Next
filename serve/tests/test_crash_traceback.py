"""A crash inside the server process leaves a Python traceback on stderr, not just a dead process.

`basalt serve` runs `python -m serve.server`; importing that module enables `faulthandler`, so a SIGSEGV in the
engine boundary or in a native extension dumps the Python stack of the process. Issue #956 is a crash report
with no traceback to attach to it.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# import the server the way the launcher does, then die of the signal a native crash raises
CRASH = """
import os
import signal

import serve.server

os.kill(os.getpid(), signal.SIGSEGV)
"""
if os.name == "nt":
    # Windows: os.kill maps to TerminateProcess (the exit status is the signal number, and the handler
    # never runs). raise_signal() goes through the CRT instead, which reaches faulthandler the way a
    # real access violation does; after the dump the CRT returns and the process exits normally.
    CRASH = CRASH.replace("os.kill(os.getpid(), signal.SIGSEGV)", "signal.raise_signal(signal.SIGSEGV)")


class CrashTraceback(unittest.TestCase):
    def test_a_segfault_after_the_server_is_imported_dumps_a_python_traceback(self):
        proc = subprocess.run([sys.executable, "-c", CRASH], cwd=ROOT, capture_output=True, text=True,
                              timeout=120)
        self.assertEqual(0 if os.name == "nt" else -signal.SIGSEGV, proc.returncode, proc.stderr)
        self.assertIn("Fatal Python error: Segmentation fault", proc.stderr)
        self.assertIn("<string>", proc.stderr)   # the Python frame that was running, not only the signal name
