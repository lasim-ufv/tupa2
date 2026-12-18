# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Periodic box handling: redefine_box, missing boxes and triclinic boxes.

System: tests/data/point_charges.psf with the 5-frame trajectory, in which
Na+ moves along +x (frame i: x = 10 + i). ATOM mode, probe at the origin.

Environment = Ca2+ at (-10, 0, 0) (never re-imaged). Solvent = the Na+ and
the two K+ (0, +/-10, 0), added each frame when within 12 A of the probe
and moved to their periodic image nearest to the probe. The expected field
uses the nearest image found by brute force over neighbouring cells.

Run with:  python -m pytest tests/
"""
import itertools
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# CODATA 2022 / SI 2019, independent of the code's constants module
K_COULOMB = 1 / (4 * np.pi * 8.8541878188e-12)
E_CHARGE = 1.602176634e-19
A = K_COULOMB * E_CHARGE / (10e-10) ** 2 * 1e-8   # field of 1 e at 10 A, MV/cm
RTOL, ATOL = 1e-5, 1e-4
CUTOFF = 12.0


def box_vectors(a, b, c, alpha, beta, gamma):
    """Unit-cell vectors (rows) in the usual convention: a along x, b in xy."""
    al, be, ga = np.radians([alpha, beta, gamma])
    va = [a, 0.0, 0.0]
    vb = [b * np.cos(ga), b * np.sin(ga), 0.0]
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    vc = [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]
    return np.array([va, vb, vc])


def nearest_image(r, cell):
    shifts = np.array(list(itertools.product(range(-2, 3), repeat=3))) @ cell
    images = r[None, :] + shifts
    return images[np.argmin(np.linalg.norm(images, axis=1))]


def expected_field(frame, box):
    """Field (MV/cm) at the origin in ``frame`` for ``box``."""
    cell = box_vectors(*box)
    e = A * 2.0 * 100.0 * np.array([10.0, 0, 0]) / 10.0 ** 3   # Ca2+ at -10
    for q, pos in [(1.0, (10.0 + frame, 0, 0)), (1.0, (0, 10.0, 0)),
                   (1.0, (0, -10.0, 0))]:
        r = nearest_image(np.array(pos, float), cell)
        d = np.linalg.norm(r)
        if d < CUTOFF:
            e += A * q * 100.0 * (-r) / d ** 3     # field points away from +q
    return e


def run(tmp_path, traj, box_lines):
    conf = tmp_path / "c.conf"
    conf.write_text(
        "[Environment Selection]\nsele_environment = segid ENV and resid 1\n\n"
        "[Probe Selection]\nmode = ATOM\nselatom = segid PRB\n\n"
        "[Solvent]\ninclude_solvent = True\n"
        f"solvent_cutoff = {CUTOFF}\n"
        "solvent_selection = segid ENV and resid 2:4\n\n"
        "[Time]\ndt = 1\n\n[Box Info]\n" + box_lines
    )
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf", "-traj", traj,
         "-config", str(conf), "-outdir", str(tmp_path / "out")],
        cwd=DATA, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def read_field(tmp_path):
    rows = [ln.split() for ln in open(tmp_path / "out" / "elecfield.dat")
            if ln.strip() and ln[0] not in "#@"]
    return np.array([r[2:5] for r in rows], dtype=float)


TRUNC_OCT = [20, 20, 20, 70.5288, 109.4712, 70.5288]
RH_DODEC = [19, 19, 19, 90, 60, 60]
CUBIC = [21, 21, 21, 90, 90, 90]


@pytest.mark.parametrize("box", [CUBIC, TRUNC_OCT, RH_DODEC],
                         ids=["cubic", "truncated-octahedron",
                              "rhombic-dodecahedron"])
def test_redefined_box_used_in_every_frame(box, tmp_path):
    # DCD without box information: the redefined box must hold in all
    # 5 frames (the DCD reader reloads the box from the file every frame).
    # Cubic: Na+ crosses the boundary from frame 2 on (x = 11 -> -10).
    # Truncated octahedron: the nearest image of each K+ is 10 A away;
    # rounding fractional coordinates (the method used before) places them
    # 11.1 A away, so this case fails with that method. The rhombic
    # dodecahedron checks a second triclinic shape.
    rc, log = run(tmp_path, "point_charges_5frames_nobox.dcd",
                  "redefine_box = True\n"
                  f"boxdimensions = {box}\n")
    assert rc == 0, log[-2000:]
    expected = np.array([expected_field(f, box) for f in range(5)])
    np.testing.assert_allclose(read_field(tmp_path), expected,
                               rtol=RTOL, atol=ATOL)


def test_missing_box_without_redefine(tmp_path):
    rc, log = run(tmp_path, "point_charges_5frames_nobox.dcd",
                  "redefine_box = False\n")
    assert rc != 0
    assert "the trajectory has no box information" in log


@pytest.mark.parametrize("cryst1", [
    "CRYST1    0.000    0.000    0.000  90.00  90.00  90.00 P 1           1",
    "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1",
])
def test_placeholder_box_without_redefine(cryst1, tmp_path):
    # zero box and the 1 x 1 x 1 placeholder count as "no box"
    pdb = tmp_path / "placeholder.pdb"
    with open(os.path.join(DATA, "point_charges.pdb")) as fh:
        pdb.write_text("".join(cryst1 + "\n" if ln.startswith("CRYST1") else ln
                               for ln in fh))
    rc, log = run(tmp_path, str(pdb), "redefine_box = False\n")
    assert rc != 0
    assert "the trajectory has no box information" in log


@pytest.mark.parametrize("box, message", [
    ([21, 21, -21, 90, 90, 90], "invalid box in boxdimensions"),
    ([21, 21, 21, 90, 180, 90], "invalid box in boxdimensions"),
    ([21, 21, 21, 10, 10, 170], "has no volume"),
])
def test_invalid_redefined_box(box, message, tmp_path):
    rc, log = run(tmp_path, "point_charges_5frames_nobox.dcd",
                  f"redefine_box = True\nboxdimensions = {box}\n")
    assert rc != 0
    assert message in log
