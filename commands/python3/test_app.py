import contextlib
import importlib.util
import io
import os
import pkgutil
import sys
import types
import unittest
from unittest.mock import patch


class PythonBufferingTests(unittest.TestCase):
    def test_unbuffered_flag_and_environment(self):
        exports = types.SimpleNamespace(Run=object)
        world = types.ModuleType("wit_world")
        world.exports = exports
        imports = types.ModuleType("wit_world.imports")
        imports.environment = types.SimpleNamespace()
        imports.exit = types.SimpleNamespace()
        with patch.dict(sys.modules, {"wit_world": world, "wit_world.imports": imports}), patch.object(pkgutil, "walk_packages", return_value=[]):
            spec = importlib.util.spec_from_file_location("molecule_python_app", os.path.join(os.path.dirname(__file__), "app.py"))
            app = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(app)
        for args, environ in ((["-u"], {}), ([], {"PYTHONUNBUFFERED": "1"})):
            output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with self.subTest(args=args), patch.dict(os.environ, environ, clear=True), patch.object(app, "_enter_cwd"), contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                code = app._execute(args + ["-c", "import sys; assert sys.stdout.write_through"])
                self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
