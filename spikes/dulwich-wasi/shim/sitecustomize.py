"""WASI cannot spawn processes; report every executable as missing.

Dulwich treats a missing hook as "no hook" (FileNotFoundError), so hooks are
skipped instead of failing every commit. Hooks never run in the sandbox.
"""
import subprocess
import sys

if sys.platform == "wasi":

    class _NoProcesses(subprocess.Popen):
        def __init__(self, args, *a, **kw):
            raise FileNotFoundError(2, "WASI cannot spawn processes", str(args))

    subprocess.Popen = _NoProcesses
