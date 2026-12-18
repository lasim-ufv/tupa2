# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""End-to-end test of -begin / -end / -skip on a 5-frame trajectory.

System: tests/data/point_charges.psf + point_charges_5frames.pdb, ATOM mode
(probe = centre of geometry of the neutral C-O pair, at the origin).
Same ions as point_charges.pdb, except that Na+ (ENV 2) moves along +x:

    frame i = 0..4   Na+ at (10 + i, 0, 0)   time = dt * (i + 1) ps

Field at the origin in frame i (a = 14.39965 MV/cm, the field of 1 e at 10 A):

    Ca2+ (+2 at -10 A):  +2a                     along +x
    Na+  (+1 at 10+i A): -a * (10 / (10+i))**2   along +x
    K+ pair:             cancel
    Ex(i) = 2a - a * (10 / (10+i))**2,  Ey = Ez = 0

So every frame has a different total field, and the test can tell which
frames were analysed from the field values as well as from the times.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# CODATA 2022 / SI 2019, independent of the code's constants module
K_COULOMB = 1 / (4 * np.pi * 8.8541878188e-12)   # N m^2 C^-2
E_CHARGE = 1.602176634e-19          # C
A = K_COULOMB * E_CHARGE / (10e-10) ** 2 * 1e-8   # MV/cm
RTOL, ATOL = 1e-5, 1e-4


def ex_expected(frame):
    return 2 * A - A * (10.0 / (10.0 + frame)) ** 2


def na_field(frame):
    return A * (10.0 / (10.0 + frame)) ** 2


def run_tupa(outdir, flags, dt=1):
    """Run ATOM mode on the 5-frame trajectory; return (returncode, output)."""
    with open(os.path.join(DATA, "config_atom.conf")) as fh:
        conf = fh.read().replace("dt                  = 1",
                                 f"dt                  = {dt}")
    outdir.mkdir(parents=True)
    conf_path = outdir / "config.conf"
    conf_path.write_text(conf)
    cmd = [
        sys.executable, "-m", "tupa2",
        "-top", "point_charges.psf",
        "-traj", "point_charges_5frames.pdb",
        "-config", str(conf_path),
        "-outdir", str(outdir / "out"),
        *flags,
    ]
    proc = subprocess.run(cmd, cwd=DATA, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def read_rows(path):
    with open(path) as fh:
        return [ln.split() for ln in fh if ln.strip() and ln[0] not in "#@"]


@pytest.mark.parametrize(
    "flags, dt, frames",
    [
        ([], 1, [0, 1, 2, 3, 4]),                                  # all frames
        (["-begin", "2", "-end", "4"], 1, [1, 2, 3]),              # window, inclusive
        (["-skip", "2"], 1, [0, 2, 4]),                            # stride
        (["-begin", "2", "-skip", "2"], 1, [1, 3]),                # stride counted from -begin
        (["-begin", "2.5", "-end", "3.5"], 1, [2]),                # times between frames
        (["-begin", "20", "-end", "40"], 10, [1, 2, 3]),           # dt = 10 ps
        (["-end", "25", "-skip", "2"], 10, [0]),                   # dt = 10 ps, end between frames
    ],
)
def test_selected_frames(flags, dt, frames, tmp_path):
    rc, log = run_tupa(tmp_path / "run", flags, dt=dt)
    assert rc == 0, log[-2000:]
    out = tmp_path / "run" / "out"

    rows = np.array(read_rows(out / "elecfield.dat"), dtype=float)
    # time column = dt * (frame + 1)
    np.testing.assert_allclose(rows[:, 0], [dt * (f + 1) for f in frames])
    # field of exactly those frames
    np.testing.assert_allclose(
        rows[:, 2], [ex_expected(f) for f in frames], rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(rows[:, 3:], 0.0, atol=ATOL)

    # probe_info.dat lists the same times
    probe_times = [float(r[0]) for r in read_rows(out / "probe_info.dat")]
    np.testing.assert_allclose(probe_times, [dt * (f + 1) for f in frames])

    # averages in the footer and per residue use only the selected frames
    with open(out / "elecfield.dat") as fh:
        avg = [ln for ln in fh if ln.startswith("#AVG:")][0].split()[1:]
    np.testing.assert_allclose(
        float(avg[1]), np.mean([ex_expected(f) for f in frames]),
        rtol=RTOL, atol=ATOL,
    )
    res = {r[0]: np.array(r[1:], float)
           for r in read_rows(out / "elecfield_per_residue.dat")}
    np.testing.assert_allclose(
        res["ENV_2"][:2],
        [np.mean([na_field(f) for f in frames]),
         np.std([na_field(f) for f in frames])],
        rtol=RTOL, atol=ATOL,
    )


@pytest.mark.parametrize(
    "flags, message",
    [
        (["-begin", "4", "-end", "2"], "larger than -end"),
        (["-begin", "6"], "no frames between -begin and -end"),
        (["-skip", "0"], "-skip must be an integer >= 1"),
    ],
)
def test_invalid_frame_selection(flags, message, tmp_path):
    rc, log = run_tupa(tmp_path / "run", flags)
    assert rc != 0
    assert message in log


# --------------------------------------------------------------------------
# LIST mode: the probe file has one line per frame of the WHOLE trajectory.
# With -begin/-end/-skip, frame i must still use line i (not the i-th
# analysed frame). tests/data/probe_list_5frames.dat puts the probe at
# (0.5*i, 0.25*i, 0) in frame i, so a wrong line gives a wrong field.
# --------------------------------------------------------------------------

# ion charge (e) and position (A) in frame i; Na+ moves along +x
def ions(frame):
    return [
        (2.0, (-10.0, 0.0, 0.0)),            # Ca2+
        (1.0, (10.0 + frame, 0.0, 0.0)),     # Na+
        (1.0, (0.0, 10.0, 0.0)),             # K+
        (1.0, (0.0, -10.0, 0.0)),            # K+
    ]


def list_probe(frame):
    return np.array([0.5 * frame, 0.25 * frame, 0.0])


def coulomb_field(point, frame):
    """Field (MV/cm) at ``point`` from the ions of ``frame``, Coulomb's law."""
    e = np.zeros(3)
    for q, pos in ions(frame):
        r = point - np.array(pos)
        # A is the field of 1 e at 10 A, so k*q/r^2 = A * q * (10/|r|)^2
        e += A * q * 100.0 * r / np.linalg.norm(r) ** 3
    return e


def run_list_mode(outdir, flags):
    with open(os.path.join(DATA, "config_list.conf")) as fh:
        conf = fh.read().replace("probe_origin.dat", "probe_list_5frames.dat")
    outdir.mkdir(parents=True)
    conf_path = outdir / "config.conf"
    conf_path.write_text(conf)
    cmd = [
        sys.executable, "-m", "tupa2",
        "-top", "point_charges.psf",
        "-traj", "point_charges_5frames.pdb",
        "-config", str(conf_path),
        "-outdir", str(outdir / "out"),
        *flags,
    ]
    proc = subprocess.run(cmd, cwd=DATA, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "flags, frames",
    [
        ([], [0, 1, 2, 3, 4]),
        (["-begin", "2", "-skip", "2"], [1, 3]),
        (["-begin", "3", "-end", "5"], [2, 3, 4]),
        (["-skip", "4"], [0, 4]),
    ],
)
def test_list_mode_uses_probe_line_of_each_frame(flags, frames, tmp_path):
    rc, log = run_list_mode(tmp_path / "run", flags)
    assert rc == 0, log[-2000:]
    out = tmp_path / "run" / "out"

    # probe_info.dat: time, then "[x, y, z]"
    probe_rows = [ln for ln in open(out / "probe_info.dat")
                  if ln.strip() and not ln.startswith("#")]
    assert len(probe_rows) == len(frames)
    for row, f in zip(probe_rows, frames):
        t, xyz = row.split(None, 1)
        assert float(t) == f + 1
        np.testing.assert_allclose(
            [float(v) for v in xyz.strip().strip("[]").split(",")],
            list_probe(f), atol=1e-4,
        )

    rows = np.array(read_rows(out / "elecfield.dat"), dtype=float)
    expected = np.array([coulomb_field(list_probe(f), f) for f in frames])
    np.testing.assert_allclose(rows[:, 2:5], expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        rows[:, 1], np.linalg.norm(expected, axis=1), rtol=RTOL, atol=ATOL
    )
