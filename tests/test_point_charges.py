# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Electric fields on a system of point charges whose answer is known.

System (tests/data/point_charges.psf/.pdb), one frame, 60 Å cubic box:

    probe  PRB 1  C (-0.5, -0.5, 0) q = 0  and  O (0.5, 0.5, 0) q = 0
           -> centre of the probe and midpoint of the C-O bond at the
              origin; bond axis C -> O along u = (1, 1, 0)/sqrt(2)
    ENV 1  Ca2+  q = +2 e at (-10,   0, 0) Å
    ENV 2  Na+   q = +1 e at (+10,   0, 0) Å
    ENV 3  K+    q = +1 e at (  0, +10, 0) Å
    ENV 4  K+    q = +1 e at (  0, -10, 0) Å

The expected fields are computed here with Coulomb's law,
E = q r / (4 pi eps0 |r|^3), for each ion at the origin. The fields of the
two K+ cancel, and the Ca2+ field (+x) is twice the Na+ field (-x), so the
total field points along +x and has the size of the Na+ field
(14.39965 MV/cm).

Expected contributions of each ion to the total field (paper Eq. 3,
|projection of E_i onto E_total| * 100 / |E_total|): 200, 100, 0, 0 %.
In BOND mode the total field is 45° from the bond axis (alignment 70.71 %).

Run with:  python -m pytest tests/
"""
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


def coulomb_field(charge, position, point=(0.0, 0.0, 0.0)):
    """Field (MV/cm) at point (Å) from a point charge (e) at position (Å)."""
    r = (np.asarray(point, float) - np.asarray(position, float)) * ANGSTROM
    distance = np.linalg.norm(r)
    field = COULOMB_K * charge * ELEMENTARY_CHARGE * r / distance ** 3   # V/m
    return field * V_PER_M_TO_MV_PER_CM


# The point charges system is defined in the PDB file below, which is read 
# by TUPÃ2 to create the PSF file. The ions are residues ENV_1, ENV_2, ENV_3 and ENV_4.
"""
ATOM      1  C   CO      1      -0.500  -0.500   0.000  1.00  0.00      PRB
ATOM      2  O   CO      1       0.500   0.500   0.000  1.00  0.00      PRB
ATOM      3  CAL CAL     1     -10.000   0.000   0.000  1.00  0.00      ENV
ATOM      4  SOD SOD     2      10.000   0.000   0.000  1.00  0.00      ENV
ATOM      5  POT POT     3       0.000  10.000   0.000  1.00  0.00      ENV
ATOM      6  POT POT     4       0.000 -10.000   0.000  1.00  0.00      ENV
"""
# residue -> (charge in e, position in Å)
IONS = {
    "ENV_1": (2.0, (-10.0, 0.0, 0.0)),    # Ca2+
    "ENV_2": (1.0, (10.0, 0.0, 0.0)),     # Na+
    "ENV_3": (1.0, (0.0, 10.0, 0.0)),     # K+
    "ENV_4": (1.0, (0.0, -10.0, 0.0)),    # K+
}

ION_FIELDS = {name: coulomb_field(charge, position) for name, (charge, position) in IONS.items()}
TOTAL_FIELD = sum(ION_FIELDS.values())
TOTAL_MAGNITUDE = np.linalg.norm(TOTAL_FIELD)

# residue -> alignment (%) to the total field, and to the bond axis,
# set by the geometry alone
ALIGNMENT_TO_TOTAL = {"ENV_1": 200.0, "ENV_2": 100.0, "ENV_3": 0.0, "ENV_4": 0.0}
ALIGNMENT_TO_BOND = {"ENV_1": 100 * np.sqrt(2), "ENV_2": 100 / np.sqrt(2),
                     "ENV_3": 100 / np.sqrt(2), "ENV_4": 100 / np.sqrt(2)}

# bond axis of the probe, from C (-0.5, -0.5, 0) to O (0.5, 0.5, 0)
BOND_AXIS = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)


def run_tupa(mode, outdir):
    """Run tupa2 on the test system with tests/data/config_<mode>.conf."""
    command = [
        sys.executable, "-m", "tupa2",
        "-top", "point_charges.psf",
        "-traj", "point_charges.pdb",
        "-config", f"config_{mode}.conf",
        "-outdir", str(outdir),
    ]
    proc = subprocess.run(command, cwd=DATA, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return outdir


def read_rows(path):
    """Rows of a TUPÃ2 .dat file, skipping the '#' and '@' header lines."""
    with open(path) as handle:
        return [line.split() for line in handle if line.strip() and line[0] not in "#@"]


def read_per_residue(path):
    """{residue name: array of the numbers on its line}."""
    return {row[0]: np.array(row[1:], dtype=float) for row in read_rows(path)}


################################################
# Tests:


# The total field at the probe is the sum of the four ions' Coulomb fields.
# The probe is defined differently in each mode (an atom, a bond, a
# coordinate, a list of positions), but always sits at the origin, so all
# four modes must write the same line in elecfield.dat: |E|, Ex, Ey, Ez of
# that sum (along +x, with Ey = Ez = 0).
@pytest.mark.parametrize("mode", ["atom", "bond", "coordinate", "list"])
def test_total_field(mode, tmp_path):
    out = run_tupa(mode, tmp_path / mode)
    rows = read_rows(out / "elecfield.dat")
    assert len(rows) == 1                       # one frame
    np.testing.assert_allclose(
        np.array(rows[0][1:], dtype=float), [TOTAL_MAGNITUDE, *TOTAL_FIELD],
        rtol=RTOL, atol=ATOL,
    )


# Each ion is a residue, and elecfield_per_residue.dat reports the size of
# its field and how much of it points along the total field (paper Eq. 3):
# 200 % for Ca2+, 100 % for Na+ (opposite to the total field, but the
# projection is taken in absolute value) and 0 % for the two K+, whose
# fields are perpendicular to it. With one frame, every std is 0.
@pytest.mark.parametrize("mode", ["atom", "bond", "coordinate", "list"])
def test_per_residue_alignment_to_total(mode, tmp_path):
    out = run_tupa(mode, tmp_path / mode)
    per_residue = read_per_residue(out / "elecfield_per_residue.dat")
    assert sorted(per_residue) == sorted(IONS)
    for name, field in ION_FIELDS.items():
        # columns: |E_i| mean, std, alignment mean, std
        np.testing.assert_allclose(
            per_residue[name], [np.linalg.norm(field), 0.0, ALIGNMENT_TO_TOTAL[name], 0.0],
            rtol=RTOL, atol=ATOL, err_msg=f"{mode}: {name}",
        )


# BOND mode projects the total field onto the bond axis u = (1, 1, 0)/sqrt(2),
# which is 45° away from it. elecfield_proj_onto_bond.dat holds the signed
# size of the projection, its x, y, z components and its direction (+1:
# same way as u); elecfield_alignment.dat holds the alignment,
# |projection| * 100 / |E_total| = cos(45°) = 70.71 %, and the angle.
def test_bond_projection_of_total_field(tmp_path):
    out = run_tupa("bond", tmp_path / "bond")
    projection = np.dot(TOTAL_FIELD, BOND_AXIS)

    written = np.array(read_rows(out / "elecfield_proj_onto_bond.dat")[0][1:], dtype=float)
    np.testing.assert_allclose(
        written, [projection, *(projection * BOND_AXIS), np.sign(projection)],
        rtol=RTOL, atol=ATOL,
    )

    written = np.array(read_rows(out / "elecfield_alignment.dat")[0][1:], dtype=float)
    np.testing.assert_allclose(written, [100 / np.sqrt(2), 45.0], rtol=RTOL, atol=ATOL)


# BOND mode also projects each ion's field onto the bond axis u, keeping
# the sign: positive for Ca2+ and the K+ at y = -10 Å, negative for Na+
# and the K+ at y = +10 Å. The alignment to the bond is
# |E_i . u| * 100 / |E_total|: 141.42 % for Ca2+ and 70.71 % for the others.
def test_bond_per_residue_alignment_to_bond(tmp_path):
    out = run_tupa("bond", tmp_path / "bond")
    per_residue = read_per_residue(out / "residue_alignment_to_bond.dat")
    assert sorted(per_residue) == sorted(IONS)
    for name, field in ION_FIELDS.items():
        # columns: projection mean, std, alignment mean, std
        np.testing.assert_allclose(
            per_residue[name], [np.dot(field, BOND_AXIS), 0.0, ALIGNMENT_TO_BOND[name], 0.0],
            rtol=RTOL, atol=ATOL, err_msg=name,
        )
