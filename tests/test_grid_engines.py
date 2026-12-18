# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""GRID engines: optional numba engine vs NumPy fallback, and -ncpus.

numba is optional. Tests that need it are skipped when it is not
installed; the NumPy fallback is tested in every environment by hiding
numba from TUPÃ2 with a stub package that fails to import.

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

needs_numba = pytest.mark.skipif(not math_numba.AVAILABLE,
                                 reason="numba not installed")

GRID = ["mode = GRID", "grid_size = [6, 6, 6]", "grid_center = [0, 0, 0]",
        "grid_resolution = 1.0"]
ATOM = ["mode = ATOM", "selatom = segid PRB"]


@pytest.fixture
def no_numba(tmp_path):
    """Environment in which `import numba` fails."""
    stub = tmp_path / "stub" / "numba"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text('raise ImportError("No module named numba")\n')
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(stub.parent)] + [p for p in [env.get("PYTHONPATH")] if p])
    return env


def run(tmp_path, probe_lines, flags=(), env=None, name="out", ok=True):
    conf = tmp_path / f"{name}.conf"
    conf.write_text(
        "[Environment Selection]\nsele_environment = segid ENV\n\n"
        "[Probe Selection]\n" + "".join(f"{ln}\n" for ln in probe_lines) +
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
    rows = [ln.split() for ln in open(path) if not ln.startswith("#")]
    return np.array(rows, dtype=float)


@needs_numba
def test_kernels_agree():
    rng = np.random.default_rng(1)
    xs = (np.arange(9) - 4) * 1e-10
    ys = (np.arange(7) - 3) * 1.5e-10
    zs = (np.arange(5) - 2) * 2e-10
    pos = rng.uniform(-8, 8, (300, 3)) * 1e-10
    pos[0] = (0.0, 0.0, 0.0)                  # an atom exactly on a grid point
    q = rng.normal(0, 0.5, 300) * 1.602176634e-19
    ref = math_numpy.compute_field_on_grid(xs, ys, zs, pos, q)
    new = math_numba.compute_field_on_grid(xs, ys, zs, pos, q)
    assert new.shape == ref.shape == (3, 9, 7, 5)
    np.testing.assert_allclose(new, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


def test_grid_without_frame_flags(tmp_path):
    # Regression: the full trajectory (no -begin/-end/-skip) is a
    # FrameIteratorAll, which has no .start/.step; GRID mode crashed.
    run(tmp_path, GRID)
    head = open(tmp_path / "out" / "elecfield_grid.dat").read(2000)
    assert grid_values(tmp_path / "out" / "elecfield_grid.dat").shape[0] == 5
    assert head.startswith("#")


@needs_numba
def test_numba_and_numpy_runs_give_same_grid(tmp_path, no_numba):
    p1 = run(tmp_path, GRID, name="nb")
    p2 = run(tmp_path, GRID, env=no_numba, name="np")
    assert "GRID engine: numba" in p1.stdout
    assert "GRID engine: NumPy, 1 thread" in p2.stdout
    a = grid_values(tmp_path / "nb" / "elecfield_grid.dat")
    b = grid_values(tmp_path / "np" / "elecfield_grid.dat")
    assert a.shape == b.shape == (5, 3 * 7 ** 3)
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)   # file has 6 decimals


def test_ncpus_without_numba_warns(tmp_path, no_numba):
    p = run(tmp_path, GRID, flags=["-ncpus", "4"], env=no_numba)
    assert "WARNING: -ncpus ignored: numba is not installed" in p.stdout
    assert "GRID engine: NumPy, 1 thread" in p.stdout
    assert grid_values(tmp_path / "out" / "elecfield_grid.dat").shape == (5, 3 * 7 ** 3)


def test_numpy_engine_suggests_numba(tmp_path, no_numba):
    p = run(tmp_path, GRID, env=no_numba)
    assert "python -m pip install numba" in p.stdout
    assert "-ncpus ignored" not in p.stdout


def test_ncpus_outside_grid_warns(tmp_path):
    p = run(tmp_path, ATOM, flags=["-ncpus", "2"])
    assert "WARNING: -ncpus only applies to GRID mode; ignored." in p.stdout
    assert "GRID engine" not in p.stdout


@pytest.mark.parametrize("n", ["0", "-3"])
def test_ncpus_must_be_positive(tmp_path, n):
    p = run(tmp_path, GRID, flags=["-ncpus", n], ok=False)
    assert p.returncode != 0
    assert "-ncpus must be at least 1" in p.stdout + p.stderr


@needs_numba
def test_ncpus_sets_threads(tmp_path):
    p = run(tmp_path, GRID, flags=["-ncpus", "1"])
    assert "GRID engine: numba, 1 thread(s)" in p.stdout


@needs_numba
def test_ncpus_capped_at_available(tmp_path):
    most = math_numba.max_threads()
    p = run(tmp_path, GRID, flags=["-ncpus", str(most + 5)])
    assert f"-ncpus {most + 5} is more than the {most} threads available" in p.stdout
    assert f"GRID engine: numba, {most} thread(s)" in p.stdout
