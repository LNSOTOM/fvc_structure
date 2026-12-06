import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "gefolki" / "python_myscripts"
sys.path.insert(0, str(SCRIPTS))

from gefolki_backend import calculate_flow


class FakeEngine:
    def __init__(self):
        self.workspace = {}
        self.added_paths = []
        self.expressions = []
        self.quit_called = False

    def addpath(self, path, nargout):
        self.added_paths.append(path)

    def eval(self, expression, nargout):
        self.expressions.append(expression)
        if expression.startswith("GeFolki("):
            return np.dstack(
                (
                    np.full((2, 3), 1.5, dtype=np.float32),
                    np.full((2, 3), -2.0, dtype=np.float32),
                )
            ).tolist()
        return None

    def quit(self):
        self.quit_called = True


class GeFolkiImportTest(unittest.TestCase):
    def test_vendored_library_imports_from_another_directory(self):
        code = (
            f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); "
            "from phase2_config import add_gefolki_to_path; "
            "add_gefolki_to_path(); "
            "from python.algorithm import EFolki; "
            "from python.tools import wrapData"
        )
        subprocess.run([sys.executable, "-c", code], cwd=SCRIPTS.parent, check=True)

    def test_python_backend_remains_the_default(self):
        python_module = types.ModuleType("python")
        python_module.__path__ = []
        algorithm_module = types.ModuleType("python.algorithm")
        call = {}

        def fake_efolki(base_image, moving_image, **parameters):
            call["parameters"] = parameters
            return np.zeros(base_image.shape), np.zeros(moving_image.shape)

        algorithm_module.EFolki = fake_efolki
        with patch.dict(
            sys.modules,
            {"python": python_module, "python.algorithm": algorithm_module},
        ):
            calculate_flow(
                np.zeros((2, 2)),
                np.ones((2, 2)),
                {"iteration": 3},
                default_radius=[16, 8, 4],
            )

        self.assertEqual(call["parameters"]["iteration"], 3)
        self.assertEqual(call["parameters"]["radius"], [16, 8, 4])

    def test_matlab_backend_returns_horizontal_and_vertical_flow(self):
        engine = FakeEngine()
        engine_module = types.ModuleType("matlab.engine")
        engine_module.start_matlab = lambda: engine
        matlab_module = types.ModuleType("matlab")
        matlab_module.engine = engine_module
        matlab_module.single = lambda value: value
        matlab_module.double = lambda value: value

        with patch.dict(
            sys.modules,
            {"matlab": matlab_module, "matlab.engine": engine_module},
        ):
            u, v = calculate_flow(
                np.zeros((2, 3), dtype=np.float32),
                np.ones((2, 3), dtype=np.float32),
                {
                    "backend": "matlab",
                    "iteration": 5,
                    "radius": [8, 4],
                    "rank": 3,
                    "levels": 2,
                    "matlab_contrast_adapt": True,
                },
                default_radius=[16, 8, 4],
            )

        self.assertTrue(np.all(u == 1.5))
        self.assertTrue(np.all(v == -2.0))
        self.assertTrue(engine.quit_called)
        self.assertIn("matlab", engine.added_paths[-1])
        self.assertEqual(engine.workspace["fvc_radius"], [[8.0, 4.0]])
        self.assertEqual(engine.workspace["fvc_iteration"], 5.0)
        self.assertTrue(
            any(
                expression.startswith("fvc_para = struct")
                for expression in engine.expressions
            )
        )

    def test_matlab_backend_reports_missing_engine_api(self):
        with patch.dict(sys.modules, {"matlab": None, "matlab.engine": None}):
            with self.assertRaisesRegex(RuntimeError, "requires MATLAB"):
                calculate_flow(
                    np.zeros((2, 2)),
                    np.ones((2, 2)),
                    {"backend": "matlab"},
                    default_radius=[8, 4],
                )

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected 'python' or 'matlab'"):
            calculate_flow(
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                {"backend": "octave"},
                default_radius=[8, 4],
            )


if __name__ == "__main__":
    unittest.main()
