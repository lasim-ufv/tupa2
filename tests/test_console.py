# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Console output: progress bar, -verbose, and warnings shown once.

System: tests/data/point_charges.psf + point_charges_5frames.pdb (5 frames).

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def run(tmp_path, probe_lines, environment="segid ENV", flags=()):
    conf = tmp_path / "c.conf"
    conf.write_text(
        "[Environment Selection]\n"
        f"sele_environment = {environment}\n\n"
        "[Probe Selection]\n" + "".join(f"{ln}\n" for ln in probe_lines) +
        "\n[Time]\ndt = 1\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges_5frames.pdb", "-config", str(conf),
         "-outdir", str(tmp_path / "out"), *flags],
        cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout, proc.stderr


ATOM = ["mode = ATOM", "selatom = segid PRB"]


def test_default_shows_progress_bar_not_frame_lines(tmp_path):
    out, err = run(tmp_path, ATOM)
    assert "Time (ps) =" not in out
    assert "ATOM mode" in err and "5/5" in err          # tqdm bar, finished


def test_verbose_prints_one_line_per_frame(tmp_path):
    out, err = run(tmp_path, ATOM, flags=["-verbose"])
    assert out.count("Time (ps) =") == 5
    assert "5/5" not in err                             # no progress bar


# The Ca2+ ion is both the probe and part of the environment, so in every
# frame an environment atom sits exactly on the probe point.
ON_PROBE = ["mode = ATOM", "selatom = segid ENV and resid 1"]
MESSAGE = "WARNING! Some atoms are closer than 0.0 A"


@pytest.mark.parametrize("flags, frames", [([], 5), (["-skip", "2"], 3)])
def test_repeated_warning_shown_once_with_summary(flags, frames, tmp_path):
    out, _ = run(tmp_path, ON_PROBE, flags=flags)
    assert out.count(MESSAGE) == 1
    assert (f"WARNING summary: atoms closer than 0.0 A to the probe in "
            f"{frames} of {frames} analysed frames") in out
    log = (tmp_path / "out" / "run_info.log").read_text()
    assert log.count(MESSAGE) == frames                 # one line per frame


def test_verbose_prints_every_warning(tmp_path):
    out, _ = run(tmp_path, ON_PROBE, flags=["-verbose"])
    assert out.count(MESSAGE) == 5
    assert "in 5 of 5 analysed frames" in out


def test_remove_self_reported_once(tmp_path):
    # COORDINATE probe on the Ca2+ ion: remove_self drops it in every frame
    out, _ = run(tmp_path, ["mode = COORDINATE",
                            "probecoordinate = [-10, 0, 0]",
                            "remove_self = True", "remove_cutoff = 1"])
    assert out.count("WARNING! Removing self contribution of:") == 1
    assert ("WARNING summary: self contribution removed (remove_self) in "
            "5 of 5 analysed frames") in out


def test_no_summary_without_warnings(tmp_path):
    out, _ = run(tmp_path, ATOM)
    assert "WARNING summary" not in out
    assert "# Warnings repeated" not in (tmp_path / "out" / "run_info.log").read_text()


def test_dev_appends_time_profile(tmp_path):
    out, _ = run(tmp_path, ATOM, flags=["--dev"])
    assert "Time profile written to" in out
    assert "__PROFILER_DATA__" not in out
    log = (tmp_path / "out" / "run_info.log").read_text(encoding="utf-8")
    table = log[log.index("# Time profile (--dev): total"):].splitlines()
    labels = ["Setup", "Reading trajectory frames", "Updating probe and environment",
              "Electric field calculation", "Per-residue statistics", "Writing output files",
              "Other"]
    assert len(table) == 1 + len(labels)
    for line, label in zip(table[1:], labels):
        assert line.startswith("#   " + label)
    shares = [float(line.split()[-2]) for line in table[1:]]
    assert abs(sum(shares) - 100.0) < 0.5           # rows add up to the total


def test_no_time_profile_without_dev(tmp_path):
    out, _ = run(tmp_path, ATOM)
    assert "Time profile" not in out
    assert "Time profile" not in (tmp_path / "out" / "run_info.log").read_text(encoding="utf-8")
