# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""GRID mode on the point-charge system.

System: tests/data/point_charges.psf + point_charges_5frames.pdb.
Environment = the four ions (segid ENV): Ca2+ at (-10, 0, 0), Na+ moving
along +x (frame i: x = 10 + i Å) and two K+ at (0, ±10, 0). The field at
every grid point is compared with a direct sum of Coulomb fields computed
here, and the grid points written with -dumptime (grid_points.xyz) must be
in the same order as the fields in elecfield_grid.dat.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Constants from CODATA 2022, written here so that the tests do not depend
# on the constants module of the code they check.
COULOMB_K = 1 / (4 * np.pi * 8.8541878188e-12)   # 1/(4 pi eps0), N m^2 C^-2
ELEMENTARY_CHARGE = 1.602176634e-19                # C per e
ANGSTROM = 1e-10                                   # m
V_PER_M_TO_MV_PER_CM = 1e-8                        # 1 V/m = 1e-8 MV/cm
RTOL, ATOL = 1e-5, 1e-4


def ions(frame):
    """(charge in e, position in Å) of the four ions in frame."""
    return [(2.0, (-10.0, 0.0, 0.0)), (1.0, (10.0 + frame, 0.0, 0.0)),
            (1.0, (0.0, 10.0, 0.0)), (1.0, (0.0, -10.0, 0.0))]


def coulomb_field(charge, position, points):
    """Field (MV/cm) at each of points (N, 3, in Å) from a point charge (e)
    at position (Å)."""
    r = (np.asarray(points, float) - np.asarray(position, float)) * ANGSTROM
    distance = np.linalg.norm(r, axis=1, keepdims=True)
    field = COULOMB_K * charge * ELEMENTARY_CHARGE * r / distance ** 3   # V/m
    return field * V_PER_M_TO_MV_PER_CM


def coulomb(points, frame):
    """Total field (MV/cm) at each of points from the four ions of frame."""
    return sum(coulomb_field(charge, position, points) for charge, position in ions(frame))


def run_grid(tmp_path, size, resolution, flags):
    """Run tupa2 in GRID mode on a cube of side size (Å) centred on the origin."""
    conf = tmp_path / "grid.conf"
    conf.write_text(
        "[Environment Selection]\nsele_environment = segid ENV\n\n"
        "[Probe Selection]\nmode = GRID\n"
        f"grid_size = [{size}, {size}, {size}]\n"
        "grid_center = [0, 0, 0]\n"
        f"grid_resolution = {resolution}\n\n"
        "[Time]\ndt = 1\n"
    )
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges_5frames.pdb", "-config", str(conf),
         "-outdir", str(out), *flags],
        cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return out


def read_xyz(path):
    """Grid points from an .xyz file (one 'X x y z' line per point)."""
    with open(path) as handle:
        n_points = int(handle.readline())
        handle.readline()                                   # comment line
        rows = [line.split() for line in handle if line.strip()]
    assert len(rows) == n_points
    assert all(row[0] == "X" for row in rows)
    return np.array([row[1:] for row in rows], dtype=float)

################################################
# Tests:


# A 3 x 3 x 3 grid (points at -1, 0 and +1 Å on each axis) is computed for
# frames 0, 2 and 4 (-skip 2). The points must be listed with x changing
# slowest and z fastest, the header must record the frames and the grid
# shape, and each frame's 27 field vectors must match the Coulomb sum.
# The postprocess_grid.py script written with the results must then give
# the average over the three frames at each point.
def test_grid_field_matches_coulomb(tmp_path):
    out = run_grid(tmp_path, size=2, resolution=1.0,
                   flags=["-skip", "2", "-dumptime", "1"])

    points = read_xyz(out / "grid_points.xyz")
    assert points.shape == (27, 3)
    np.testing.assert_allclose(points[0], [-1, -1, -1])
    np.testing.assert_allclose(points[1], [-1, -1, 0])
    np.testing.assert_allclose(points[3], [-1, 0, -1])
    np.testing.assert_allclose(points[9], [0, -1, -1])
    np.testing.assert_allclose(points[-1], [1, 1, 1])

    with open(out / "elecfield_grid.dat") as handle:
        header = [line for line in handle if line.startswith("#")]
    assert any("n_frames=3 Mx=3 My=3 Mz=3" in line and "first_frame=0 skip=2" in line
               for line in header)

    lines = np.loadtxt(out / "elecfield_grid.dat", comments="#", ndmin=2)
    assert lines.shape == (3, 27 * 3)
    for line, frame in zip(lines, [0, 2, 4]):
        np.testing.assert_allclose(line.reshape(27, 3), coulomb(points, frame),
                                   rtol=RTOL, atol=ATOL)

    # postprocess_grid.py: average field at each point over the three frames
    proc = subprocess.run([sys.executable, "postprocess_grid.py"],
                          cwd=out, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    average = np.loadtxt(out / "grid_field_avg.dat", comments="#")
    expected = np.mean([coulomb(points, frame) for frame in (0, 2, 4)], axis=0)
    np.testing.assert_allclose(average[:, :3], points, atol=1e-4)
    np.testing.assert_allclose(average[:, 4:7], expected, rtol=RTOL, atol=ATOL)
