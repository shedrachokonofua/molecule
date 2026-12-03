"""CPython as a wasi:cli/command component, pre-initialised by componentize-py.

componentize-py snapshots the interpreter after the imports below, and only
modules imported by then are available at run time. The frozen stdlib is walked
and every module imported here, so `import` works for all of it at run time.
`__main__` modules are skipped because importing them runs their entry point.

The stdlib sources are not on any file system at run time, so `python3 -m`
cannot re-read them: the code of every `__main__` submodule and of every
module with a `__main__` block is compiled here, at snapshot time, and run
from memory.
"""
import importlib
import importlib.util
import os
import pkgutil
import platform
import runpy
import sys
import traceback
import types
import warnings

from wit_world import exports
from wit_world.imports import environment, exit as wasi_exit


# Importing these prints or opens a browser at build time.
_SIDE_EFFECT_MODULES = {"antigravity", "this"}

# `python3 -m NAME` targets compiled at snapshot time: NAME -> (code, origin,
# package). A package's entry is its `__main__` submodule's code.
_MAIN_CODE: dict[str, tuple[types.CodeType, str, str]] = {}

# Options that change nothing here: there is no bytecode cache or user site.
_IGNORED_FLAGS = set("bBEIOqsSR")
# Options that take a value, as `-X dev` or `-Xdev`.
_VALUE_FLAGS = set("WX")


def _capture_main(name: str) -> None:
    """Keeps NAME's code when `python3 -m` could run it."""
    try:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None or not spec.origin:
            return
        source = spec.loader.get_source(name)
        if not source:
            return
        is_main_module = name.rsplit(".", 1)[-1] == "__main__"
        # A package runs only through its `__main__` submodule, as in CPython.
        is_package = spec.submodule_search_locations is not None
        if not is_main_module and (is_package or "__main__" not in source):
            return
        code = spec.loader.get_code(name)
    except BaseException:
        return
    if is_main_module:
        package = name.rsplit(".", 1)[0]
        _MAIN_CODE[package] = (code, spec.origin, package)
    else:
        _MAIN_CODE[name] = (code, spec.origin, name.rpartition(".")[0])


def _import_everything() -> None:
    # Platform-only modules (Windows, msvc, gnu-dbm) cannot import on WASI and are
    # expected to fail, so their errors are ignored.
    for module in pkgutil.walk_packages(onerror=lambda _name: None):
        if module.name in _SIDE_EFFECT_MODULES:
            continue
        if module.name.rsplit(".", 1)[-1] == "__main__":
            _capture_main(module.name)
            continue
        try:
            importlib.import_module(module.name)
        except BaseException:
            continue
        _capture_main(module.name)


_import_everything()


class _Usage(Exception):
    """A command line CPython would refuse; exits 2 like CPython."""


def _exit_status(code: object) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def _run_code(source: str, filename: str) -> None:
    exec(compile(source, filename, "exec"), {"__name__": "__main__"})


def _enter_cwd() -> None:
    """Makes the command's working directory the interpreter's.

    The host passes it as `wasi:cli/environment.initial-cwd`, which wasi-libc
    does not apply on its own, so relative paths and `os.getcwd()` would
    otherwise start from `/`.
    """
    cwd = environment.initial_cwd() or os.environ.get("PWD")
    if cwd:
        try:
            os.chdir(cwd)
        except OSError:
            pass


def _run_main_module(name: str, args: list[str]) -> None:
    """`python3 -m NAME ARGS`: a module on `sys.path` first, then the stdlib."""
    sys.path.insert(0, os.getcwd())
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin and os.path.exists(spec.origin):
        sys.argv = [spec.origin, *args]
        runpy.run_module(name, run_name="__main__", alter_sys=True)
        return
    entry = _MAIN_CODE.get(name)
    if entry is None:
        print(f"python3: No module named {name}", file=sys.stderr)
        raise SystemExit(1)
    code, origin, package = entry
    sys.argv = [origin, *args]
    main = types.ModuleType("__main__")
    main.__file__ = origin
    main.__package__ = package
    main.__builtins__ = __builtins__
    previous = sys.modules.get("__main__")
    sys.modules["__main__"] = main
    try:
        exec(code, main.__dict__)
    finally:
        if previous is not None:
            sys.modules["__main__"] = previous


class _Unbuffered:
    def __init__(self, stream):
        self._stream = stream

    def write(self, data):
        result = self._stream.write(data)
        self._stream.flush()
        return result

    @property
    def buffer(self):
        return _Unbuffered(self._stream.buffer)

    @property
    def write_through(self):
        return True

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _unbuffer_output():
    sys.stdout = _Unbuffered(sys.stdout)
    sys.stderr = _Unbuffered(sys.stderr)


def _execute(args: list[str]) -> int:
    try:
        _enter_cwd()
        if os.environ.get("PYTHONUNBUFFERED") not in (None, "", "0"):
            _unbuffer_output()
        index = 0
        while index < len(args):
            arg = args[index]
            if arg == "--":
                index += 1
                break
            if arg in ("-V", "--version", "-VV"):
                print(f"Python {platform.python_version()}")
                return 0
            if arg in ("-h", "--help", "-?"):
                print("usage: python3 [option] ... [-c cmd | -m mod | file | -] [arg] ...")
                return 0
            if not arg.startswith("-") or arg == "-":
                break
            flag, rest = arg[1], arg[2:]
            if flag == "c":
                code = rest or (args[index + 1] if index + 1 < len(args) else None)
                if code is None:
                    raise _Usage("Argument expected for the -c option")
                tail = args[index + 1 :] if rest else args[index + 2 :]
                sys.argv = ["-c", *tail]
                sys.path.insert(0, "")
                _run_code(code, "<string>")
                return 0
            if flag == "m":
                name = rest or (args[index + 1] if index + 1 < len(args) else None)
                if name is None:
                    raise _Usage("Argument expected for the -m option")
                tail = args[index + 1 :] if rest else args[index + 2 :]
                _run_main_module(name, tail)
                return 0
            if flag in _VALUE_FLAGS:
                value = rest or (args[index + 1] if index + 1 < len(args) else None)
                if value is None:
                    raise _Usage(f"Argument expected for the -{flag} option")
                if flag == "W":
                    sys.warnoptions.append(value)
                    process = getattr(warnings, "_processoptions", None)
                    if process is not None:
                        process([value])
                index += 1 if rest else 2
                continue
            if all(f in _IGNORED_FLAGS or f == "u" for f in arg[1:]):
                if "u" in arg[1:]:
                    _unbuffer_output()
                index += 1
                continue
            raise _Usage(f"python3: option {arg} is not supported")
        rest = args[index:]
        if rest and rest[0] != "-":
            sys.argv = list(rest)
            sys.path.insert(0, os.path.dirname(os.path.abspath(rest[0])))
            runpy.run_path(rest[0], run_name="__main__")
        else:
            sys.argv = ["-", *rest[1:]]
            sys.path.insert(0, "")
            _run_code(sys.stdin.read(), "<stdin>")
    except _Usage as exc:
        print(exc, file=sys.stderr)
        return 2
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
