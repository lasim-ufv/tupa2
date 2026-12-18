# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""End-to-end tests of GRID mode on the point-charge system.

System: tests/data/point_charges.psf + point_charges_5frames.pdb.
Environment = the four ions (segid ENV); Na+ moves along +x
(frame i: x = 10 + i). The field at every grid point is compared with a
direct Coulomb sum, and the grid points written with -dumptime
(grid_points.xyz) must be in the same order as in elecfield_grid.dat.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# CODATA 2022 / SI 2019, independent of the code's constants module
K_COULOMB = 1 / (4 * np.pi * 8.8541878188e-12)
E_CHARGE = 1.602176634e-19
A = K_COULOMB * E_CHARGE / (10e-10) ** 2 * 1e-8   # field of 1 e at 10 A, MV/cm
RTOL, ATOL = 1e-5, 1e-4


def ions(frame):
    return [(2.0, (-10.0, 0.0, 0.0)), (1.0, (10.0 + frame, 0.0, 0.0)),
            (1.0, (0.0, 10.0, 0.0)), (1.0, (0.0, -10.0, 0.0))]


def coulomb(points, frame):
    """Field (MV/cm) at each of ``points`` (N, 3) from the ions of ``frame``."""
    e = np.zeros_like(points, dtype=float)
    for q, pos in ions(frame):
        r = points - np.array(pos)
        e += A * q * 100.0 * r / np.linalg.norm(r, axis=1)[:, None] ** 3
    return e


def run_grid(tmp_path, size, resolution, flags):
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
    with open(path) as fh:
        n = int(fh.readline())
        fh.readline()                                   # comment line
        rows = [ln.split() for ln in fh if ln.strip()]
    assert len(rows) == n
    assert all(r[0] == "X" for r in rows)
    return np.array([r[1:] for r in rows], dtype=float)


def test_grid_field_matches_coulomb(tmp_path):
    # 3 x 3 x 3 grid around the origin, frames 0, 2 and 4
    out = run_grid(tmp_path, size=2, resolution=1.0,
                   flags=["-skip", "2", "-dumptime", "1"])

    points = read_xyz(out / "grid_points.xyz")
    assert points.shape == (27, 3)
    # i slowest, k fastest
    np.testing.assert_allclose(points[0], [-1, -1, -1])
    np.testing.assert_allclose(points[1], [-1, -1, 0])
    np.testing.assert_allclose(points[3], [-1, 0, -1])
    np.testing.assert_allclose(points[9], [0, -1, -1])
    np.testing.assert_allclose(points[-1], [1, 1, 1])

    with open(out / "elecfield_grid.dat") as fh:
        header = [ln for ln in fh if ln.startswith("#")]
    assert any("n_frames=3 Mx=3 My=3 Mz=3" in ln and "first_frame=0 skip=2" in ln
               for ln in header)

    lines = np.loadtxt(out / "elecfield_grid.dat", comments="#", ndmin=2)
    assert lines.shape == (3, 27 * 3)
    for line, frame in zip(lines, [0, 2, 4]):
        np.testing.assert_allclose(line.reshape(27, 3),
                                   coulomb(points, frame),
                                   rtol=RTOL, atol=ATOL)

    # post-processing script: per-point average over the three frames
    proc = subprocess.run([sys.executable, "postprocess_grid.py"],
                          cwd=out, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    avg = np.loadtxt(out / "grid_field_avg.dat", comments="#")
    expected = np.mean([coulomb(points, f) for f in (0, 2, 4)], axis=0)
    np.testing.assert_allclose(avg[:, :3], points, atol=1e-4)
    np.testing.assert_allclose(avg[:, 4:7], expected, rtol=RTOL, atol=ATOL)


def test_grid_points_beyond_pdb_limit(tmp_path):
    # 47 x 47 x 47 = 103,823 points, more than a PDB file can number
    out = run_grid(tmp_path, size=46, resolution=1.0,
                   flags=["-end", "1", "-dumptime", "1"])
    points = read_xyz(out / "grid_points.xyz")
    assert points.shape == (47 ** 3, 3)
    np.testing.assert_allclose(points[0], [-23, -23, -23])
    np.testing.assert_allclose(points[-1], [23, 23, 23])
