"""CPython as a wasi:cli/command component, pre-initialised by componentize-py.

componentize-py snapshots the interpreter after the imports below, and only
modules imported by then are available at run time. The frozen stdlib is walked
and every module imported here, so `import` works for all of it at run time.
`__main__` modules are skipped because importing them runs their entry point.
"""
import importlib
import pkgutil
import runpy
import sys
import traceback

from wit_world import exports
from wit_world.imports import environment, exit as wasi_exit


# Importing these prints or opens a browser at build time.
_SIDE_EFFECT_MODULES = {"antigravity", "this"}


def _import_everything() -> None:
    # Platform-only modules (Windows, msvc, gnu-dbm) cannot import on WASI and are
    # expected to fail, so their errors are ignored.
    for module in pkgutil.walk_packages(onerror=lambda _name: None):
        if module.name in _SIDE_EFFECT_MODULES:
            continue
        if module.name.rsplit(".", 1)[-1] == "__main__":
            continue
        try:
            importlib.import_module(module.name)
        except BaseException:
            pass


_import_everything()


def _exit_status(code: object) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def _run_code(source: str, filename: str) -> None:
    exec(compile(source, filename, "exec"), {"__name__": "__main__"})


def _execute(args: list[str]) -> int:
    try:
        if args[:1] == ["-c"]:
            sys.argv = ["-c", *args[2:]]
            _run_code(args[1], "<string>")
        elif args:
            sys.argv = list(args)
            runpy.run_path(args[0], run_name="__main__")
        else:
            sys.argv = ["-"]
            _run_code(sys.stdin.read(), "<stdin>")
    except SystemExit as exc:
        return _exit_status(exc.code)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


class Run(exports.Run):
    def run(self) -> None:
        code = _execute(environment.get_arguments()[1:])
        sys.stdout.flush()
        sys.stderr.flush()
        if code:
            # An exception escaping run() reaches the host as exit code 1, so the
            # real code must go through wasi:cli/exit.
            wasi_exit.exit_with_code(code & 0xFF)
