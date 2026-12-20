# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Console output: progress bar, -verbose, warnings shown once, --dev profile.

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
    """Run tupa2 with these [Probe Selection] lines; return (stdout, stderr)."""
    conf = tmp_path / "c.conf"
    conf.write_text(
        "[Environment Selection]\n"
        f"sele_environment = {environment}\n\n"
        "[Probe Selection]\n" + "".join(f"{line}\n" for line in probe_lines) +
        "\n[Time]\ndt = 1\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges_5frames.pdb", "-config", str(conf),
         "-outdir", str(tmp_path / "out"), *flags],
        cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout, proc.stderr


def read_log(tmp_path):
    """Text of run_info.log."""
    return (tmp_path / "out" / "run_info.log").read_text(encoding="utf-8")


ATOM = ["mode = ATOM", "selatom = segid PRB"]

# The Ca2+ ion is both the probe and part of the environment, so in every
# frame an environment atom sits exactly on the probe point and TUPÃ2 warns.
ON_PROBE = ["mode = ATOM", "selatom = segid ENV and resid 1"]
WARNING = ">>> WARNING!"   # start of each per-frame warning (not of the summary)


# By default the screen shows a progress bar (on stderr) instead of one
# line per frame. A warning that repeats in every frame is shown once,
# followed by a summary of how many frames had it (5 of 5), while
# run_info.log keeps all 5, so nothing is lost.
def test_default_progress_bar_and_warning_once(tmp_path):
    out, err = run(tmp_path, ON_PROBE)
    assert "Time (ps) =" not in out                  # no line per frame
    assert "5/5" in err                              # progress bar, finished
    assert out.count(WARNING) == 1                   # warning shown once ...
    assert "5 of 5" in out                           # ... with a summary
    assert read_log(tmp_path).count(WARNING) == 5    # every frame in the log


# With -verbose, the screen shows one line per frame and every warning,
# and no progress bar.
def test_verbose_one_line_per_frame_and_every_warning(tmp_path):
    out, err = run(tmp_path, ON_PROBE, flags=["-verbose"])
    assert out.count("Time (ps) =") == 5
    assert "5/5" not in err                          # no progress bar
    assert out.count(WARNING) == 5


# remove_self leaves out the residue on the probe (here the Ca2+ ion under
# a COORDINATE probe) in every frame. This must also be reported once, with
# a summary of the 5 frames, not once per frame.
def test_remove_self_reported_once(tmp_path):
    out, _ = run(tmp_path, ["mode = COORDINATE",
                            "probecoordinate = [-10, 0, 0]",
                            "remove_self = True", "remove_cutoff = 1"])
    assert out.count(WARNING) == 1
    assert "remove_self" in out and "5 of 5" in out


# The hidden --dev flag adds a table of where the run time went at the end
# of run_info.log: 6 stages plus "other", whose shares add up to 100 %.
# Without --dev, the table must not be there.
@pytest.mark.parametrize("dev", [True, False])
def test_time_profile_only_with_dev(dev, tmp_path):
    run(tmp_path, ATOM, flags=["--dev"] if dev else [])
    log = read_log(tmp_path)
    assert ("# Time profile" in log) == dev
    if dev:
        table = log[log.index("# Time profile"):].splitlines()[1:]
        shares = [float(line.split()[-2]) for line in table]
        assert len(table) == 7
        assert abs(sum(shares) - 100.0) < 0.5
