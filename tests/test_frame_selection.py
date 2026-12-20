# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Choosing frames: -begin / -end / -skip and -dumptime on a 5-frame trajectory.

System: tests/data/point_charges.psf + point_charges_5frames.pdb, ATOM mode
(probe = centre of the neutral C-O pair, at the origin). Same ions as
point_charges.pdb, except that Na+ (ENV 2) moves along +x:

    frame i = 0..4   Na+ at (10 + i, 0, 0) Å   time = dt * (i + 1) ps

Ca2+ at (-10, 0, 0) and the two K+ at (0, ±10, 0) do not move. Because
Na+ moves away, the total field is different in every frame, so the tests
can tell which frames were analysed from the field as well as from the
times.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from tupa2.lib.errors import TupaError
from tupa2.lib.utils import select_frames

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Constants from CODATA 2022, written here so that the tests do not depend
# on the constants module of the code they check.
COULOMB_K = 1 / (4 * np.pi * 8.8541878188e-12)   # 1/(4 pi eps0), N m^2 C^-2
ELEMENTARY_CHARGE = 1.602176634e-19                # C per e
ANGSTROM = 1e-10                                   # m
V_PER_M_TO_MV_PER_CM = 1e-8                        # 1 V/m = 1e-8 MV/cm

RTOL, ATOL = 1e-5, 1e-4


def coulomb_field(charge, position, point=(0.0, 0.0, 0.0)):
    """Field (MV/cm) at point (Å) from a point charge (e) at position (Å)."""
    r = (np.asarray(point, float) - np.asarray(position, float)) * ANGSTROM
    distance = np.linalg.norm(r)
    field = COULOMB_K * charge * ELEMENTARY_CHARGE * r / distance ** 3   # V/m
    return field * V_PER_M_TO_MV_PER_CM


def ions(frame):
    """(charge in e, position in Å) of the four ions in frame."""
    return [
        (2.0, (-10.0, 0.0, 0.0)),            # Ca2+
        (1.0, (10.0 + frame, 0.0, 0.0)),     # Na+, moves along +x
        (1.0, (0.0, 10.0, 0.0)),             # K+
        (1.0, (0.0, -10.0, 0.0)),            # K+
    ]


def total_field(frame, point=(0.0, 0.0, 0.0)):
    """Field (MV/cm) at point from all four ions of frame."""
    return sum(coulomb_field(charge, position, point) for charge, position in ions(frame))


def sodium_field(frame):
    """|field| (MV/cm) of Na+ at the origin in frame."""
    charge, position = ions(frame)[1]
    return np.linalg.norm(coulomb_field(charge, position))


def run_tupa(outdir, flags, config="config_atom.conf", replace=None, dt=1):
    """Run tupa2 on the 5-frame trajectory with a copy of tests/data/<config>.
    replace = (old, new) text to change in the copy. Returns (return code, output)."""
    with open(os.path.join(DATA, config)) as handle:
        text = handle.read()
    if replace:
        text = text.replace(*replace)
    text = text.replace("dt                  = 1", f"dt                  = {dt}")
    outdir.mkdir(parents=True)
    conf_path = outdir / "config.conf"
    conf_path.write_text(text)
    command = [
        sys.executable, "-m", "tupa2",
        "-top", "point_charges.psf",
        "-traj", "point_charges_5frames.pdb",
        "-config", str(conf_path),
        "-outdir", str(outdir / "out"),
        *flags,
    ]
    proc = subprocess.run(command, cwd=DATA, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def read_rows(path):
    """Rows of a TUPÃ2 .dat file, skipping the '#' and '@' header lines."""
    with open(path) as handle:
        return [line.split() for line in handle if line.strip() and line[0] not in "#@"]


# Each case gives the flags and the frames (0-based) they must select:
# all frames; a window (both ends included); every 2nd frame counted from
# -begin; and, with dt = 10 ps, a window whose ends fall between frames.
# The time column must be dt * (frame + 1), the field must be the field
# of those frames, and the averages (file footer, per residue) must use
# only those frames.
@pytest.mark.parametrize(
    "flags, dt, frames",
    [
        ([], 1, [0, 1, 2, 3, 4]),                                  # all frames
        (["-begin", "2", "-end", "4"], 1, [1, 2, 3]),              # window, inclusive
        (["-begin", "2", "-skip", "2"], 1, [1, 3]),                # stride counted from -begin
        (["-begin", "15", "-end", "35"], 10, [1, 2]),              # dt = 10 ps, times between frames
    ],
)
def test_selected_frames(flags, dt, frames, tmp_path):
    returncode, log = run_tupa(tmp_path / "run", flags, dt=dt)
    assert returncode == 0, log[-2000:]
    out = tmp_path / "run" / "out"
    times = [dt * (frame + 1) for frame in frames]
    fields = np.array([total_field(frame) for frame in frames])

    rows = np.array(read_rows(out / "elecfield.dat"), dtype=float)
    np.testing.assert_allclose(rows[:, 0], times)
    np.testing.assert_allclose(rows[:, 2:5], fields, rtol=RTOL, atol=ATOL)

    # probe_info.dat lists the same times
    probe_times = [float(row[0]) for row in read_rows(out / "probe_info.dat")]
    np.testing.assert_allclose(probe_times, times)

    # the averages in the footer and per residue use only the selected frames
    with open(out / "elecfield.dat") as handle:
        average = [line for line in handle if line.startswith("#AVG:")][0].split()[1:]
    np.testing.assert_allclose(float(average[1]), fields[:, 0].mean(), rtol=RTOL, atol=ATOL)
    per_residue = {row[0]: np.array(row[1:], float)
                   for row in read_rows(out / "elecfield_per_residue.dat")}
    sodium = [sodium_field(frame) for frame in frames]
    np.testing.assert_allclose(per_residue["ENV_2"][:2], [np.mean(sodium), np.std(sodium)],
                               rtol=RTOL, atol=ATOL)


# Windows that select no frame, and a stride of 0, must stop with an error
# before any frame is read: -begin after -end, -begin after the last frame
# (5 frames with dt = 1 end at 5 ps), and -skip 0. select_frames is called
# directly, without running TUPÃ2.
@pytest.mark.parametrize("kwargs", [
    {"begin": 4, "end": 2},          # -begin after -end
    {"begin": 6},                    # after the last frame
    {"skip": 0},
])
def test_invalid_frame_selection(kwargs):
    with pytest.raises(TupaError):
        select_frames(5, 1, **kwargs)


# -dumptime writes the frame (and the environment) at the times given,
# but only for frames that are analysed. With -skip 2 the analysed times
# are 1, 3 and 5 ps: 3 ps must be written, with Na+ where it is in that
# frame (x = 12 Å), and 2 ps (skipped) must not, with a warning that says so.
def test_dumptime_writes_only_analysed_frames(tmp_path):
    returncode, log = run_tupa(tmp_path / "run", ["-skip", "2", "-dumptime", "3", "2"])
    assert returncode == 0, log[-2000:]
    out = tmp_path / "run" / "out"
    assert (out / "frame_3ps.pdb").is_file() and (out / "environment_3ps.pdb").is_file()
    assert not (out / "frame_2ps.pdb").exists()
    assert "-dumptime" in log and "WARNING" in log

    sodium = [line for line in open(out / "frame_3ps.pdb") if line.startswith("ATOM")
              and line[17:21].strip() == "SOD"][0]
    assert float(sodium[30:38]) == pytest.approx(12.0)


# LIST mode: the file of coordinates has one line per frame of the WHOLE
# trajectory, and frame i must use line i even when -begin and -skip pick
# only some frames (not the i-th analysed frame). probe_list_5frames.dat
# puts the probe at (0.5 i, 0.25 i, 0) in frame i, so using a wrong line
# moves the probe and changes the field.
def list_probe(frame):
    """Probe position (Å) in frame, as written in probe_list_5frames.dat."""
    return np.array([0.5 * frame, 0.25 * frame, 0.0])


@pytest.mark.parametrize(
    "flags, frames",
    [
        (["-begin", "2", "-skip", "2"], [1, 3]),
        (["-begin", "3", "-end", "5"], [2, 3, 4]),
    ],
)
def test_list_mode_uses_probe_line_of_each_frame(flags, frames, tmp_path):
    returncode, log = run_tupa(tmp_path / "run", flags, config="config_list.conf",
                               replace=("probe_origin.dat", "probe_list_5frames.dat"))
    assert returncode == 0, log[-2000:]
    out = tmp_path / "run" / "out"

    # probe_info.dat: time, then "[x, y, z]"
    probe_rows = [line for line in open(out / "probe_info.dat")
                  if line.strip() and not line.startswith("#")]
    assert len(probe_rows) == len(frames)
    for row, frame in zip(probe_rows, frames):
        time, xyz = row.split(None, 1)
        assert float(time) == frame + 1
        np.testing.assert_allclose([float(v) for v in xyz.strip().strip("[]").split(",")],
                                   list_probe(frame), atol=1e-4)

    rows = np.array(read_rows(out / "elecfield.dat"), dtype=float)
    expected = np.array([total_field(frame, list_probe(frame)) for frame in frames])
    np.testing.assert_allclose(rows[:, 2:5], expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(rows[:, 1], np.linalg.norm(expected, axis=1),
                               rtol=RTOL, atol=ATOL)
