# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""End-to-end test of TUPÃ2 on a system with known analytic fields.

System (tests/data/point_charges.psf/.pdb), one frame, 60 A cubic box:

    probe  PRB 1  C (-0.5,-0.5,0) q=0  and  O (0.5,0.5,0) q=0
           -> centre of geometry and bond midpoint at the origin,
              bond axis C->O along u = (1,1,0)/sqrt(2)
    ENV 1  CAL  q=+2 at (-10,  0, 0)  ->  E1 = (+2a,  0, 0)
    ENV 2  SOD  q=+1 at (+10,  0, 0)  ->  E2 = ( -a,  0, 0)
    ENV 3  POT  q=+1 at (  0,+10, 0)  ->  E3 = (  0, -a, 0)
    ENV 4  POT  q=+1 at (  0,-10, 0)  ->  E4 = (  0, +a, 0)
                                          E_total = (a, 0, 0)

with a = q*e / (4*pi*eps0 * r^2) for q = 1 e and r = 10 A = 14.39965 MV/cm.

Expected per-residue alignment to the total field (paper Eq. 3,
|proj(E_i -> E_total)| * 100 / |E_total|): 200, 100, 0, 0 %.

Expected BOND-mode values (axis u):
    total projection +a/sqrt(2), alignment 70.71 %, angle 45 deg
    per residue E_i . u = +sqrt(2)a, -a/sqrt(2), -a/sqrt(2), +a/sqrt(2)
    alignment to the bond |E_i . u| * 100 / |E_total| = 141.42, 70.71,
    70.71, 70.71 %

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Field of +1 e at 10 A, from CODATA constants (independent of the code's).
# CODATA 2022 / SI 2019, independent of the code's constants module
K_COULOMB = 1 / (4 * np.pi * 8.8541878188e-12)   # N m^2 C^-2
E_CHARGE = 1.602176634e-19          # C
A = K_COULOMB * E_CHARGE / (10e-10) ** 2 * 1e-8   # MV/cm, ~14.39965

S2 = np.sqrt(2.0)
RTOL, ATOL = 1e-5, 1e-4

TOTAL_FIELD = [A, A, 0.0, 0.0]      # |E|, Ex, Ey, Ez

# residue -> (|E_i|, alignment to total %)
PER_RESIDUE = {
    "ENV_1": (2 * A, 200.0),
    "ENV_2": (A, 100.0),
    "ENV_3": (A, 0.0),
    "ENV_4": (A, 0.0),
}

# residue -> (E_i . u, alignment to bond %)
PER_RESIDUE_BOND = {
    "ENV_1": (S2 * A, 100.0 * S2),
    "ENV_2": (-A / S2, 100.0 / S2),
    "ENV_3": (-A / S2, 100.0 / S2),
    "ENV_4": (A / S2, 100.0 / S2),
}


def run_tupa(mode, outdir):
    """Run tupa2 on the test system for ``mode`` and return outdir."""
    cmd = [
        sys.executable, "-m", "tupa2",
        "-top", "point_charges.psf",
        "-traj", "point_charges.pdb",
        "-config", f"config_{mode}.conf",
        "-outdir", str(outdir),
    ]
    proc = subprocess.run(cmd, cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return outdir


def read_rows(path):
    """Rows of a TUPÃ .dat file, skipping '#' and '@' header lines."""
    with open(path) as fh:
        return [ln.split() for ln in fh if ln.strip() and ln[0] not in "#@"]


def read_per_residue(path):
    return {r[0]: np.array(r[1:], dtype=float) for r in read_rows(path)}


@pytest.mark.parametrize("mode", ["atom", "bond", "coordinate", "list"])
def test_total_field(mode, tmp_path):
    out = run_tupa(mode, tmp_path / mode)
    rows = read_rows(out / "elecfield.dat")
    assert len(rows) == 1                       # one frame
    np.testing.assert_allclose(
        np.array(rows[0][1:], dtype=float), TOTAL_FIELD, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("mode", ["atom", "bond", "coordinate", "list"])
def test_per_residue_alignment_to_total(mode, tmp_path):
    out = run_tupa(mode, tmp_path / mode)
    res = read_per_residue(out / "elecfield_per_residue.dat")
    assert sorted(res) == sorted(PER_RESIDUE)
    for name, (mag, align) in PER_RESIDUE.items():
        # columns: |E_i| avg, std, alignment avg, std (single frame -> std 0)
        np.testing.assert_allclose(
            res[name], [mag, 0.0, align, 0.0], rtol=RTOL, atol=ATOL,
            err_msg=f"{mode}: {name}",
        )


def test_bond_projection_of_total_field(tmp_path):
    out = run_tupa("bond", tmp_path / "bond")

    proj = np.array(read_rows(out / "elecfield_proj_onto_bond.dat")[0][1:],
                    dtype=float)
    # signed |proj|, proj_x, proj_y, proj_z, direction
    np.testing.assert_allclose(
        proj, [A / S2, A / 2, A / 2, 0.0, 1.0], rtol=RTOL, atol=ATOL
    )

    alig = np.array(read_rows(out / "elecfield_alignment.dat")[0][1:],
                    dtype=float)
    # alignment %, angle (deg)
    np.testing.assert_allclose(alig, [100.0 / S2, 45.0], rtol=RTOL, atol=ATOL)


def test_bond_per_residue_alignment_to_bond(tmp_path):
    out = run_tupa("bond", tmp_path / "bond")
    res = read_per_residue(out / "residue_alignment_to_bond.dat")
    assert sorted(res) == sorted(PER_RESIDUE_BOND)
    for name, (proj, align) in PER_RESIDUE_BOND.items():
        np.testing.assert_allclose(
            res[name], [proj, 0.0, align, 0.0], rtol=RTOL, atol=ATOL,
            err_msg=name,
        )
