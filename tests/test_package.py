# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""The installed package: the tupa2 command, -version and -pymol.

Run with:  python -m pytest
"""
import os
import re
import shutil
import subprocess
import sys

import tupa2


def run(*args, command=(sys.executable, "-m", "tupa2"), cwd=None):
    """Run tupa2 (by default as python -m tupa2); it must succeed. Returns stdout."""
    proc = subprocess.run([*command, *args], capture_output=True, text=True, cwd=cwd)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def installed_command():
    """The tupa2 command created by pip/conda in THIS Python environment, or None.
    (Scripts sit next to python, or in Scripts/ on Windows with conda.)"""
    folder = os.path.dirname(sys.executable)
    for path in (folder, os.path.join(folder, "Scripts"), os.path.join(folder, "bin")):
        found = shutil.which("tupa2", path=path)
        if found:
            return found
    return None


# The version must be a valid release number (2.0.0, 2.0.0a1, 2.0.0rc2,
# 2.0.0.post1...), and -version, --version and the tupa2 command of this
# environment must all print it. Another environment's tupa2, found on the
# PATH, is not used: it could have a different version.
def test_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?",
                        tupa2.__version__)
    assert run("-version").strip() == f"TUPÃ2 {tupa2.__version__}"
    assert run("--version").strip() == f"TUPÃ2 {tupa2.__version__}"
    command = installed_command()
    if command:
        assert run("-version", command=(command,)).strip() == f"TUPÃ2 {tupa2.__version__}"


# -pymol must print the full path of the pyTUPÃmol plugin inside the
# installed package (the one the command runs, not a copy in the
# repository), and that file must register the six PyMOL commands.
def test_pymol_prints_plugin_path(tmp_path):
    path = run("-pymol", cwd=tmp_path).strip()
    assert os.path.isabs(path) and os.path.basename(path) == "pyTUPAmol.py"
    # Inside pytest, `import tupa2` may find the repository's tupa2/ folder
    # instead (when installed without -e), so ask a fresh Python.
    installed = subprocess.run(
        [sys.executable, "-c", "import os, tupa2; print(os.path.dirname(tupa2.__file__))"],
        capture_output=True, text=True, cwd=tmp_path).stdout.strip()
    assert os.path.dirname(path) == installed
    source = open(path, encoding="utf-8").read()
    for command in ("efield_point", "efield_bond", "efield_traj", "efield_grid",
                    "draw_bond_axis", "help_tupa"):
        assert f'cmd.extend("{command}"' in source or f"cmd.extend('{command}'" in source
