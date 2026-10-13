"""git as a wasi:cli/command component: dulwich, fully imported at build time.

componentize-py snapshots the interpreter after imports, and only modules
imported then are available at run time, so every dulwich/urllib3 submodule
is imported here. Optional extras (paramiko, gpg, fastimport) are skipped.
"""
import importlib
import pkgutil
import sys

from wit_world import exports
from wit_world.imports import environment

import dulwich
import dulwich.cli
import urllib3

for package in (dulwich, urllib3):
    for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        try:
            importlib.import_module(module.name)
        except Exception:  # optional extra not installed
            pass


class Run(exports.Run):
    def run(self) -> None:
        args = environment.get_arguments()[1:]
        try:
            code = dulwich.cli.main(args)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        sys.stdout.flush()
        sys.stderr.flush()
        if code:
            raise SystemExit(code)
