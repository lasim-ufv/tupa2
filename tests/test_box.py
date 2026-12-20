# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Periodic boxes: redefine_box, trajectories without a box, triclinic boxes.

System: tests/data/point_charges.psf with the 5-frame trajectory, in which
Na+ moves along +x (frame i: x = 10 + i Å). ATOM mode, probe at the origin.

Environment = Ca2+ at (-10, 0, 0), never moved to another periodic image.
Solvent = the Na+ and the two K+ at (0, ±10, 0). In every frame, each of
them is moved to its periodic image nearest to the probe and counted only
if that image is within 12 Å of it. The expected field is computed here
by trying every image in the neighbouring cells.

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

# Constants from CODATA 2022, written here so that the tests do not depend
# on the constants module of the code they check.
COULOMB_K = 1 / (4 * np.pi * 8.8541878188e-12)   # 1/(4 pi eps0), N m^2 C^-2
ELEMENTARY_CHARGE = 1.602176634e-19                # C per e
ANGSTROM = 1e-10                                   # m
V_PER_M_TO_MV_PER_CM = 1e-8                        # 1 V/m = 1e-8 MV/cm
RTOL, ATOL = 1e-5, 1e-4
CUTOFF = 12.0                                      # solvent_cutoff, Å

# box dimensions [a, b, c (Å), alpha, beta, gamma (degrees)]
CUBIC = [21, 21, 21, 90, 90, 90]
TRUNCATED_OCTAHEDRON = [20, 20, 20, 70.5288, 109.4712, 70.5288]
RHOMBIC_DODECAHEDRON = [19, 19, 19, 90, 60, 60]


def coulomb_field(charge, position, point=(0.0, 0.0, 0.0)):
    """Field (MV/cm) at point (Å) from a point charge (e) at position (Å)."""
    r = (np.asarray(point, float) - np.asarray(position, float)) * ANGSTROM
    distance = np.linalg.norm(r)
    field = COULOMB_K * charge * ELEMENTARY_CHARGE * r / distance ** 3   # V/m
    return field * V_PER_M_TO_MV_PER_CM


def box_vectors(a, b, c, alpha, beta, gamma):
    """Box vectors (rows) in the usual convention: a along x, b in the xy plane."""
    alpha, beta, gamma = np.radians([alpha, beta, gamma])
    vector_a = [a, 0.0, 0.0]
    vector_b = [b * np.cos(gamma), b * np.sin(gamma), 0.0]
    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    vector_c = [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]
    return np.array([vector_a, vector_b, vector_c])


def nearest_image(position, box):
    """Image of position nearest to the origin, trying the neighbouring cells."""
    shifts = np.array(list(itertools.product(range(-2, 3), repeat=3))) @ box
    images = position[None, :] + shifts
    return images[np.argmin(np.linalg.norm(images, axis=1))]


def expected_field(frame, dimensions):
    """Field (MV/cm) at the origin in frame, for a box with these dimensions."""
    box = box_vectors(*dimensions)
    field = coulomb_field(2.0, (-10.0, 0.0, 0.0))             # Ca2+, environment
    for charge, position in [(1.0, (10.0 + frame, 0.0, 0.0)),   # Na+
                             (1.0, (0.0, 10.0, 0.0)),           # K+
                             (1.0, (0.0, -10.0, 0.0))]:         # K+
        image = nearest_image(np.array(position), box)
        if np.linalg.norm(image) < CUTOFF:
            field += coulomb_field(charge, image)
    return field


def run(tmp_path, trajectory, box_lines):
    """Run tupa2 (ATOM mode, solvent on) with these [Box Info] lines.
    Returns (return code, console output)."""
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
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf", "-traj", trajectory,
         "-config", str(conf), "-outdir", str(tmp_path / "out")],
        cwd=DATA, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def read_field(tmp_path):
    """Ex, Ey, Ez of every frame in elecfield.dat."""
    rows = [line.split() for line in open(tmp_path / "out" / "elecfield.dat")
            if line.strip() and line[0] not in "#@"]
    return np.array([row[2:5] for row in rows], dtype=float)

################################################
# Tests:


# The DCD has no box, so the box comes from redefine_box. The field in all
# 5 frames must match the nearest-image sum: the DCD reader reloads the box
# from the file every frame, so applying it only once would fail. Cubic:
# Na+ crosses the box edge from frame 2 on (x = 11 Å becomes -10 Å). The
# truncated octahedron puts each K+ image 10 Å from the probe (11.1 Å, out
# of the cutoff, if images are found by rounding fractional coordinates).
@pytest.mark.parametrize("dimensions", [CUBIC, TRUNCATED_OCTAHEDRON, RHOMBIC_DODECAHEDRON],
                         ids=["cubic", "truncated-octahedron", "rhombic-dodecahedron"])
def test_redefined_box_used_in_every_frame(dimensions, tmp_path):
    returncode, log = run(tmp_path, "point_charges_5frames_nobox.dcd",
                          "redefine_box = True\n"
                          f"boxdimensions = {dimensions}\n")
    assert returncode == 0, log[-2000:]
    expected = np.array([expected_field(frame, dimensions) for frame in range(5)])
    np.testing.assert_allclose(read_field(tmp_path), expected, rtol=RTOL, atol=ATOL)


# Without a box, periodic images cannot be found. A DCD with no box, and a
# PDB with the 1 x 1 x 1 Å box that some programs write when there is none,
# must both stop with a message that points to redefine_box, not a Python
# traceback.
@pytest.mark.parametrize("box", ["none", "placeholder"])
def test_no_box_without_redefine(box, tmp_path):
    trajectory = "point_charges_5frames_nobox.dcd"
    if box == "placeholder":
        trajectory = tmp_path / "placeholder.pdb"
        cryst1 = "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1"
        with open(os.path.join(DATA, "point_charges.pdb")) as handle:
            trajectory.write_text("".join(cryst1 + "\n" if line.startswith("CRYST1") else line
                                          for line in handle))
    returncode, log = run(tmp_path, str(trajectory), "redefine_box = False\n")
    assert returncode != 0
    assert "redefine_box" in log and "Traceback" not in log


# A redefined box whose angles (10°, 10°, 170°) cannot form a box (zero
# volume) must stop with a message about boxdimensions, not a Python
# traceback.
def test_invalid_redefined_box(tmp_path):
    returncode, log = run(tmp_path, "point_charges_5frames_nobox.dcd",
                          "redefine_box = True\nboxdimensions = [21, 21, 21, 10, 10, 170]\n")
    assert returncode != 0
    assert "boxdimensions" in log and "Traceback" not in log
