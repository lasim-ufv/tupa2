# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""GRID engines: the optional numba engine, the NumPy fallback, and -ncpus.

numba is optional. Tests that need it are skipped when it is not
installed; the NumPy fallback is tested in every environment by hiding
numba from TUPÃ2 with a stub package that fails to import.

System: tests/data/point_charges.psf + point_charges_5frames.pdb, with
the four ions (segid ENV) as environment.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from tupa2.engines import math_numba, math_numpy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

needs_numba = pytest.mark.skipif(not math_numba.AVAILABLE, reason="numba not installed")

# 7 x 7 x 7 grid (6 Å wide, 1 Å apart) around the origin
GRID = ["mode = GRID", "grid_size = [6, 6, 6]", "grid_center = [0, 0, 0]",
        "grid_resolution = 1.0"]
ATOM = ["mode = ATOM", "selatom = segid PRB"]
N_VALUES_PER_FRAME = 3 * 7 ** 3          # Ex, Ey, Ez at each grid point


@pytest.fixture
def no_numba(tmp_path):
    """Environment variables with which `import numba` fails."""
    stub = tmp_path / "stub" / "numba"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text('raise ImportError("No module named numba")\n')
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(stub.parent)] + [p for p in [env.get("PYTHONPATH")] if p])
    return env


def run(tmp_path, probe_lines, flags=(), env=None, name="out", ok=True):
    """Run tupa2 with these [Probe Selection] lines; output in tmp_path/name."""
    conf = tmp_path / f"{name}.conf"
    conf.write_text(
        "[Environment Selection]\nsele_environment = segid ENV\n\n"
        "[Probe Selection]\n" + "".join(f"{line}\n" for line in probe_lines) +
        "\n[Time]\ndt = 1\n")
    proc = subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges_5frames.pdb", "-config", str(conf),
         "-outdir", str(tmp_path / name), *flags],
        cwd=DATA, capture_output=True, text=True, env=env)
    if ok:
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc


def grid_values(path):
    """elecfield_grid.dat as an array: one row per frame."""
    with open(path) as handle:
        rows = [line.split() for line in handle if not line.startswith("#")]
    return np.array(rows, dtype=float)


# The numba and NumPy functions that compute the field on a grid must give
# the same numbers (to 1e-12) for a grid with different spacings along x,
# y and z and 300 random charges, one of them exactly on a grid point. That
# atom must be skipped, not give inf or nan, in both engines.
@needs_numba
def test_kernels_agree():
    rng = np.random.default_rng(1)
    xs = (np.arange(9) - 4) * 1e-10
    ys = (np.arange(7) - 3) * 1.5e-10
    zs = (np.arange(5) - 2) * 2e-10
    positions = rng.uniform(-8, 8, (300, 3)) * 1e-10
    positions[0] = (0.0, 0.0, 0.0)               # an atom exactly on a grid point
    charges = rng.normal(0, 0.5, 300) * 1.602176634e-19
    numpy_field = math_numpy.compute_field_on_grid(xs, ys, zs, positions, charges)
    numba_field = math_numba.compute_field_on_grid(xs, ys, zs, positions, charges)
    assert numba_field.shape == numpy_field.shape == (3, 9, 7, 5)
    assert np.isfinite(numpy_field).all() and np.isfinite(numba_field).all()
    np.testing.assert_allclose(numba_field, numpy_field, rtol=1e-12,
                               atol=1e-12 * np.abs(numpy_field).max())


# A whole GRID run with numba and another with numba hidden must write the
# same elecfield_grid.dat (5 frames, 7 x 7 x 7 points), up to the 6
# decimals written in the file. The banner must say which engine was used.
@needs_numba
def test_numba_and_numpy_runs_give_same_grid(tmp_path, no_numba):
    with_numba = run(tmp_path, GRID, name="numba")
    without_numba = run(tmp_path, GRID, env=no_numba, name="numpy")
    assert "numba" in with_numba.stdout and "NumPy" in without_numba.stdout
    a = grid_values(tmp_path / "numba" / "elecfield_grid.dat")
    b = grid_values(tmp_path / "numpy" / "elecfield_grid.dat")
    assert a.shape == b.shape == (5, N_VALUES_PER_FRAME)
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


# -ncpus needs numba. Without numba, -ncpus must warn and the run must go
# on with NumPy, writing all 5 frames. This run uses the whole trajectory
# (no -begin/-end/-skip), where GRID mode once crashed (a FrameIteratorAll
# has no .start/.step), so it also guards against that bug.
def test_ncpus_without_numba_warns(tmp_path, no_numba):
    proc = run(tmp_path, GRID, flags=["-ncpus", "4"], env=no_numba)
    assert "-ncpus" in proc.stdout and "numba" in proc.stdout
    assert "NumPy" in proc.stdout
    assert grid_values(tmp_path / "out" / "elecfield_grid.dat").shape == (5, N_VALUES_PER_FRAME)


# -ncpus only applies to GRID mode. In any other mode it must be ignored
# with a warning, and the run must still finish.
def test_ncpus_outside_grid_warns(tmp_path):
    proc = run(tmp_path, ATOM, flags=["-ncpus", "2"])
    assert "-ncpus" in proc.stdout and "WARNING" in proc.stdout


# -ncpus 0 makes no sense and must stop with an error naming -ncpus.
def test_ncpus_must_be_positive(tmp_path):
    proc = run(tmp_path, GRID, flags=["-ncpus", "0"], ok=False)
    assert proc.returncode != 0
    assert "-ncpus" in proc.stdout + proc.stderr


# Asking for more threads than the machine has must not fail: TUPÃ2 uses
# all the threads available, and the banner shows that number.
@needs_numba
def test_ncpus_capped_at_available(tmp_path):
    most = math_numba.max_threads()
    proc = run(tmp_path, GRID, flags=["-ncpus", str(most + 5)])
    assert f"numba, {most} thread(s)" in proc.stdout
