# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""The configuration template written by -template, and the -h help.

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


def run(args, cwd):
    """Run tupa2 with args in cwd; return (return code, console output)."""
    proc = subprocess.run([sys.executable, "-m", "tupa2", *args], cwd=cwd,
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """The text written by -template (run once for the whole module)."""
    folder = tmp_path_factory.mktemp("template")
    returncode, log = run(["-template", "t.conf"], cwd=folder)
    assert returncode == 0, log
    return (folder / "t.conf").read_text()


def set_key(text, key, value):
    """Text with the line 'key = ...' replaced by 'key = value' (it must appear once)."""
    new, count = re.subn(rf"^{key}\s*=.*$", f"{key} = {value}", text, flags=re.M)
    assert count == 1, key
    return new


# The template must be a valid input as written: choosing any of the five
# modes must give a file that Configuration reads without errors, with the
# template's defaults (dt = 10 ps, no solvent).
@pytest.mark.parametrize("mode", ["ATOM", "BOND", "COORDINATE", "LIST", "GRID"])
def test_template_parses_in_every_mode(mode, template, tmp_path):
    path = tmp_path / "c.conf"
    path.write_text(set_key(template, "mode", mode))
    config = Configuration(str(path))
    assert config.mode == mode.lower()
    assert config.dt == 10 and config.include_solvent is False


# After editing only the selections, as a user would, the template must
# run to the end: BOND mode on the C-O probe of the test system, writing
# the BOND-only output files.
def test_template_runs_after_editing_selections(template, tmp_path):
    text = set_key(template, "sele_environment", "segid ENV")
    text = set_key(text, "mode", "BOND")
    text = set_key(text, "selbond1", "segid PRB and name C")
    text = set_key(text, "selbond2", "segid PRB and name O")
    path = tmp_path / "c.conf"
    path.write_text(text)
    returncode, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                           "-config", str(path), "-outdir", str(tmp_path / "out")], cwd=DATA)
    assert returncode == 0, log[-2000:]
    assert (tmp_path / "out" / "residue_alignment_to_bond.dat").is_file()


# -template with no name writes config.conf. It must never overwrite a
# file that already exists (the user may have edited it): a second call
# fails and leaves the file as it was. Another name still works.
def test_template_default_name_and_no_overwrite(tmp_path):
    returncode, log = run(["-template"], cwd=tmp_path)
    assert returncode == 0, log
    written = tmp_path / "config.conf"
    assert written.is_file() and "[Probe Selection]" in written.read_text()

    written.write_text("my edits")
    returncode, log = run(["-template"], cwd=tmp_path)
    assert returncode != 0
    assert written.read_text() == "my edits"

    returncode, log = run(["-template", "other.conf"], cwd=tmp_path)
    assert returncode == 0 and (tmp_path / "other.conf").is_file()


# -h must work and describe the frame options, GRID mode and its options,
# and show the version in the banner.
def test_help_runs(tmp_path):
    returncode, log = run(["-h"], cwd=tmp_path)
    assert returncode == 0
    for word in ("-begin", "-end", "-skip", "GRID", "grid_resolution", tupa2.__version__):
        assert word in log
