# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""The configuration template written by -template must be a valid input.

Run with:  python -m pytest tests/
"""
import os
import re
import subprocess
import sys

import pytest

import tupa2
from tupa2.lib.config_parser import Configuration

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """The text written by -template (run once for the whole module)."""
    folder = tmp_path_factory.mktemp("template")
    proc = subprocess.run([sys.executable, "-m", "tupa2", "-template", "t.conf"],
                          cwd=folder, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return (folder / "t.conf").read_text()


def set_key(text, key, value):
    new, n = re.subn(rf"^{key}\s*=.*$", f"{key} = {value}", text, flags=re.M)
    assert n == 1, key
    return new


@pytest.mark.parametrize("mode", ["ATOM", "BOND", "COORDINATE", "LIST", "GRID"])
def test_template_parses_in_every_mode(mode, template, tmp_path):
    text = set_key(template, "mode", mode)
    path = tmp_path / "c.conf"
    path.write_text(text)
    config = Configuration(str(path))
    assert config.mode == mode.lower()
    assert config.dt == 10 and config.include_solvent is False


def test_template_runs_after_editing_selections(template, tmp_path):
    text = set_key(template, "sele_environment", "segid ENV")
    text = set_key(text, "mode", "BOND")
    text = set_key(text, "selbond1", "segid PRB and name C")
    text = set_key(text, "selbond2", "segid PRB and name O")
    path = tmp_path / "c.conf"
    path.write_text(text)
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges.pdb", "-config", str(path),
         "-outdir", str(tmp_path / "out")],
        cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert (tmp_path / "out" / "residue_alignment_to_bond.dat").is_file()


def test_help_runs():
    proc = subprocess.run([sys.executable, "-m", "tupa2", "-h"],
                          capture_output=True, text=True)
    assert proc.returncode == 0
    for word in ("-begin", "-end", "-skip", "GRID", "grid_resolution",
                 tupa2.__version__):                       # banner shows the version
        assert word in proc.stdout
