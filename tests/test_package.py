# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""The installed package: tupa2 command, -version and -pymol.

Run with:  python -m pytest
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

import tupa2


def run(*args, command=(sys.executable, "-m", "tupa2"), cwd=None):
    proc = subprocess.run([*command, *args], capture_output=True, text=True, cwd=cwd)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_version():
    # Release numbers such as 2.0.0, 2.0.0a1, 2.0.0rc2 or 2.0.0.post1
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?",
                        tupa2.__version__)
    assert run("-version").strip() == f"TUPÃ2 {tupa2.__version__}"
    assert run("--version").strip() == f"TUPÃ2 {tupa2.__version__}"


def test_banner_shows_version(tmp_path):
    out = run("-h", cwd=tmp_path)
    assert f"version {tupa2.__version__} - LaSIM / UFV" in out


def test_pymol_prints_plugin_path(tmp_path):
    path = run("-pymol", cwd=tmp_path).strip()
    assert os.path.isabs(path) and os.path.basename(path) == "pyTUPAmol.py"
    # Compare with the package the command runs, i.e. the installed one.
    # (Inside pytest, `import tupa2` may find the repository's tupa2/
    # folder instead, when the package was installed without -e.)
    installed = subprocess.run(
        [sys.executable, "-c", "import os, tupa2; print(os.path.dirname(tupa2.__file__))"],
        capture_output=True, text=True, cwd=tmp_path).stdout.strip()
    assert os.path.dirname(path) == installed
    source = open(path, encoding="utf-8").read()
    for command in ("efield_point", "efield_bond", "draw_bond_axis", "help_tupa"):
        assert f'cmd.extend("{command}"' in source or f"cmd.extend('{command}'" in source


def test_console_script(tmp_path):
    """The `tupa2` command created by pip/conda (next to this Python)."""
    exe = shutil.which("tupa2", path=os.path.dirname(sys.executable)) or shutil.which("tupa2")
    if exe is None:
        pytest.skip("tupa2 command not on PATH (package not installed with pip/conda)")
    assert run("-version", command=(exe,), cwd=tmp_path).strip() == f"TUPÃ2 {tupa2.__version__}"
