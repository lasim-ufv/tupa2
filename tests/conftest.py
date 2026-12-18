# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""The tests run the installed ``tupa2`` package (python -m tupa2)."""

import subprocess
import sys
import tempfile

import pytest


def pytest_configure(config):
    with tempfile.TemporaryDirectory() as tmp:
        found = subprocess.run([sys.executable, "-c", "import tupa2"],
                               cwd=tmp, capture_output=True).returncode == 0
    if not found:
        pytest.exit("TUPÃ2 is not installed in this Python environment. From the "
                    "repository folder, run:  python -m pip install -e .", returncode=4)
