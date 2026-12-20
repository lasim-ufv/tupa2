# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Edge cases and input checks, run end-to-end on the point-charge system.

System: tests/data/point_charges.psf with point_charges.pdb (1 frame) or
point_charges_5frames.pdb (Na+ moves along +x: x = 10 + i Å in frame i).
Ca2+ at (-10, 0, 0), Na+ at (10, 0, 0), K+ at (0, ±10, 0); the neutral
C-O probe is centred on the origin. See test_point_charges.py.

Errors in the input must stop TUPÃ2 with a message that names the option
at fault, never with a Python traceback. The checks look for the option
name, not for the exact wording of the message.

Run with:  python -m pytest tests/
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from tupa2.lib.config_parser import Configuration
from tupa2.lib.errors import TupaError

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Constants from CODATA 2022, written here so that the tests do not depend
# on the constants module of the code they check.
COULOMB_K = 1 / (4 * np.pi * 8.8541878188e-12)   # 1/(4 pi eps0), N m^2 C^-2
ELEMENTARY_CHARGE = 1.602176634e-19                # C per e
ANGSTROM = 1e-10                                   # m
V_PER_M_TO_MV_PER_CM = 1e-8                        # 1 V/m = 1e-8 MV/cm

RTOL, ATOL = 1e-5, 1e-4

BOND_PROBE = ["mode = BOND",
              "selbond1 = segid PRB and name C",
              "selbond2 = segid PRB and name O"]
ATOM_PROBE = ["mode = ATOM", "selatom = segid PRB"]


def coulomb_field(charge, position, point=(0.0, 0.0, 0.0)):
    """Field (MV/cm) at point (Å) from a point charge (e) at position (Å)."""
    r = (np.asarray(point, float) - np.asarray(position, float)) * ANGSTROM
    distance = np.linalg.norm(r)
    field = COULOMB_K * charge * ELEMENTARY_CHARGE * r / distance ** 3   # V/m
    return field * V_PER_M_TO_MV_PER_CM


def ions(frame):
    """(charge in e, position in Å) of the four ions in frame."""
    return [(2.0, (-10.0, 0.0, 0.0)),            # Ca2+
            (1.0, (10.0 + frame, 0.0, 0.0)),     # Na+
            (1.0, (0.0, 10.0, 0.0)),             # K+
            (1.0, (0.0, -10.0, 0.0))]            # K+


def run(args, cwd=DATA):
    """Run tupa2 with args; return (return code, console output)."""
    proc = subprocess.run([sys.executable, "-m", "tupa2", *args], cwd=cwd,
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def run_on(conf, tmp_path, trajectory="point_charges.pdb", *flags):
    """Run tupa2 on the test system with the configuration file conf."""
    return run(["-top", "point_charges.psf", "-traj", trajectory,
                "-config", str(conf), "-outdir", str(tmp_path / "out"), *flags])


def write_config(path, environment, probe_lines, dt="1", solvent=None):
    """Write a configuration file; solvent = solvent_selection, or None for no solvent."""
    solvent_lines = ("include_solvent = False\n" if solvent is None else
                     f"include_solvent = True\nsolvent_cutoff = 5\nsolvent_selection = {solvent}\n")
    path.write_text(
        "[Environment Selection]\n"
        f"sele_environment    = {environment}\n\n"
        "[Probe Selection]\n" + "".join(f"{line}\n" for line in probe_lines) +
        "\n[Solvent]\n" + solvent_lines +
        f"\n[Time]\ndt                  = {dt}\n"
    )
    return path


def read_rows(path):
    """Rows of a TUPÃ2 .dat file, skipping the '#' and '@' header lines."""
    with open(path) as handle:
        return [line.split() for line in handle if line.strip() and line[0] not in "#@"]


# With only the two K+ as environment, their fields at the origin cancel
# and the total field is exactly zero. BOND mode divides by |E_total| to
# get alignments and angles, so it must not crash: it warns, writes zero
# for the projection and the alignment, and nan for the angle (undefined).
# Each K+ still has its own field, with 0 % of a zero total.
def test_bond_zero_total_field(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV and resid 3:4", BOND_PROBE)
    returncode, log = run_on(conf, tmp_path)
    assert returncode == 0, log[-2000:]
    assert "WARNING" in log and "zero" in log
    out = tmp_path / "out"

    np.testing.assert_allclose(
        np.array(read_rows(out / "elecfield.dat")[0][1:], float), 0.0, atol=ATOL)
    # projection: signed magnitude, x, y, z, direction -> all zero
    np.testing.assert_allclose(
        np.array(read_rows(out / "elecfield_proj_onto_bond.dat")[0][1:], float),
        0.0, atol=ATOL)
    # alignment 0 %, angle nan, also in the #AVG: footer
    time, alignment, angle = read_rows(out / "elecfield_alignment.dat")[0]
    assert float(alignment) == 0.0 and np.isnan(float(angle))
    with open(out / "elecfield_alignment.dat") as handle:
        average = [line for line in handle if line.startswith("#AVG:")][0].split()[1:]
    assert float(average[0]) == 0.0 and np.isnan(float(average[1]))

    per_residue = {row[0]: np.array(row[1:], float)
                   for row in read_rows(out / "elecfield_per_residue.dat")}
    for name, (charge, position) in [("ENV_3", ions(0)[2]), ("ENV_4", ions(0)[3])]:
        magnitude = np.linalg.norm(coulomb_field(charge, position))
        np.testing.assert_allclose(per_residue[name], [magnitude, 0.0, 0.0, 0.0],
                                   rtol=RTOL, atol=ATOL)


# remove_self leaves out the residues within remove_cutoff of the probe.
# With the COORDINATE probe on the Ca2+ ion, Ca2+ must be left out in every
# frame, and the field must be the Coulomb sum of the other three ions
# only (Na+ moving along +x, the two K+), computed at (-10, 0, 0).
def test_remove_self_leaves_out_the_residue_at_the_probe(tmp_path):
    probe = (-10.0, 0.0, 0.0)
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = COORDINATE", f"probecoordinate = {list(probe)}",
                         "remove_self = True", "remove_cutoff = 1"])
    returncode, log = run_on(conf, tmp_path, "point_charges_5frames.pdb")
    assert returncode == 0, log[-2000:]
    rows = np.array(read_rows(tmp_path / "out" / "elecfield.dat"), float)
    expected = [sum(coulomb_field(charge, position, probe)
                    for charge, position in ions(frame)[1:]) for frame in range(5)]
    np.testing.assert_allclose(rows[:, 2:5], expected, rtol=RTOL, atol=ATOL)


# In BOND mode each of selbond1 and selbond2 must select exactly one atom,
# and two different atoms: a selection with two atoms, or the same atom
# twice, cannot define a bond and must stop with an error naming selbond1.
@pytest.mark.parametrize("selection1, selection2", [
    ("segid PRB", "segid PRB and name O"),                 # two atoms in selbond1
    ("segid PRB and name O", "segid PRB and name O"),      # the same atom twice
])
def test_bond_selection_must_be_one_atom_each(selection1, selection2, tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = BOND", f"selbond1 = {selection1}", f"selbond2 = {selection2}"])
    returncode, log = run_on(conf, tmp_path)
    assert returncode != 0
    assert "selbond1" in log and "Traceback" not in log


# dt can be any positive number. With dt = 0.1 ps and -skip 2 the times
# are 0.1, 0.3 and 0.5 ps, and they must be written as such, not with
# floating-point noise such as 0.30000000000000004.
def test_non_integer_dt(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV", ATOM_PROBE, dt="0.1")
    returncode, log = run_on(conf, tmp_path, "point_charges_5frames.pdb", "-skip", "2")
    assert returncode == 0, log[-2000:]
    times = [row[0] for row in read_rows(tmp_path / "out" / "elecfield.dat")]
    assert times == ["0.1", "0.3", "0.5"]


# The configuration file and the topology are required: leaving out
# -config or -top must stop with a message naming the missing option.
@pytest.mark.parametrize("args, option", [
    (["-top", "point_charges.psf", "-traj", "point_charges.pdb"], "-config"),
    (["-traj", "point_charges.pdb", "-config", "config_atom.conf"], "-top"),
])
def test_missing_input(args, option, tmp_path):
    returncode, log = run([*args, "-outdir", str(tmp_path / "out")])
    assert returncode != 0
    assert option in log and "Traceback" not in log


# The field comes from the atomic partial charges, so a topology without
# them (here a PDB) must be refused with a message about the charges.
def test_topology_without_charges(tmp_path):
    returncode, log = run(["-top", "point_charges.pdb", "-traj", "point_charges.pdb",
                           "-config", os.path.join(DATA, "config_atom.conf"),
                           "-outdir", str(tmp_path / "out")])
    assert returncode != 0
    assert "charges" in log and "Traceback" not in log


# An environment whose atoms all have zero charge (here the neutral C-O
# probe itself) gives a zero field everywhere. That is allowed, but it is
# almost always a wrong selection, so TUPÃ2 must warn.
def test_zero_charge_environment_warns(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid PRB",
                        ["mode = COORDINATE", "probecoordinate = [0,0,5]"])
    returncode, log = run_on(conf, tmp_path)
    assert returncode == 0, log[-2000:]
    assert "zero charge" in log


# LIST files may separate the three numbers with spaces, tabs, commas or
# a mix of them. The probe is at (0.5 i, 0.25 i, 0) in frame i, so the
# field of each frame must match the Coulomb sum at that point; a line
# read wrongly would move the probe and change the field.
def test_list_file_separators(tmp_path):
    lines = ["0 0 0", "0.5 0.25 0", "1.0\t0.5\t0.0", "1.5, 0.75, 0", "2.0 ,1.0, 0.0"]
    probe_file = tmp_path / "probes.dat"
    probe_file.write_text("# mixed separators\n" + "\n".join(lines) + "\n")
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = LIST", f"file_of_coordinates = {probe_file}"])
    returncode, log = run_on(conf, tmp_path, "point_charges_5frames.pdb")
    assert returncode == 0, log[-2000:]
    rows = np.array(read_rows(tmp_path / "out" / "elecfield.dat"), float)
    expected = [sum(coulomb_field(charge, position, (0.5 * i, 0.25 * i, 0.0))
                    for charge, position in ions(i)) for i in range(5)]
    np.testing.assert_allclose(rows[:, 2:5], expected, rtol=RTOL, atol=ATOL)


# A LIST file that cannot be used must stop with a message pointing at the
# problem: a line with two numbers (line 2), a file with more lines than
# the trajectory has frames (2 lines for 1 frame), or a file that does not
# exist (its name).
@pytest.mark.parametrize("content, hint", [
    ("0 0 0\n1 2\n", "line 2"),          # a line with two numbers
    ("0 0 0\n1 1 1\n", "2 lines"),       # 2 lines, 1 frame
    (None, "nowhere.dat"),               # the file does not exist
])
def test_list_file_errors(content, hint, tmp_path):
    probe_file = "nowhere.dat"
    if content is not None:
        probe_file = tmp_path / "probes.dat"
        probe_file.write_text(content)
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = LIST", f"file_of_coordinates = {probe_file}"])
    returncode, log = run_on(conf, tmp_path)
    assert returncode != 0
    assert hint in log and "Traceback" not in log


# A selection that MDAnalysis cannot read ("nome" for "name"), a probe
# selection that matches no atom, and a solvent selection that matches no
# atom must each stop (exit code 1) with a message that shows the option
# and what was written for it, so the user can find the typo.
@pytest.mark.parametrize("environment, probe, solvent, option, expression", [
    ("segid ENV and nome Ca", "segid PRB", None, "sele_environment", "segid ENV and nome Ca"),
    ("segid ENV", "segid XYZ", None, "selatom", "segid XYZ"),
    ("segid ENV", "segid PRB", "resname TIP3", "solvent_selection", "resname TIP3"),
], ids=["cannot-be-parsed", "empty-probe", "empty-solvent"])
def test_bad_selection_reported_without_traceback(tmp_path, environment, probe, solvent,
                                                  option, expression):
    conf = write_config(tmp_path / "c.conf", environment,
                        ["mode = ATOM", f"selatom = {probe}"], solvent=solvent)
    returncode, log = run_on(conf, tmp_path, "point_charges_5frames.pdb")
    assert returncode == 1
    assert f"{option} = {expression}" in log
    assert "Traceback" not in log


# The hidden --dev flag is for developers: the same input error must then
# show the full Python traceback, ending in the TupaError that was raised.
def test_dev_shows_traceback_of_user_errors(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid XYZ", ATOM_PROBE)
    returncode, log = run_on(conf, tmp_path, "point_charges.pdb", "--dev")
    assert returncode != 0
    assert "Traceback" in log and "TupaError" in log


# Values in the configuration file, read directly with Configuration,
# without running TUPÃ2.
def read_config(tmp_path, probe, box="", dt="1"):
    """Configuration read from a file with these [Probe Selection] lines."""
    path = tmp_path / "c.conf"
    path.write_text("[Environment Selection]\nsele_environment = segid ENV\n\n"
                    f"[Probe Selection]\n{probe}\n\n{box}[Time]\ndt = {dt}\n")
    return Configuration(str(path))


COORDINATE = "mode = COORDINATE\nprobecoordinate = [0, 0, 0]\n"
GRID = "mode = GRID\ngrid_resolution = 1\n"
REDEFINE_BOX = "[Box Info]\nredefine_box = True\n"


# Lists of numbers can be written with or without brackets: probecoordinate,
# grid_size, grid_center and boxdimensions must all be read as the numbers
# written, including decimals and negative values.
def test_lists_of_numbers_are_read(tmp_path):
    config = read_config(tmp_path, "mode = COORDINATE\nprobecoordinate = [1, 2.5, -3]")
    np.testing.assert_array_equal(config.probecoordinate, [1, 2.5, -3])
    config = read_config(tmp_path, GRID + "grid_size = [10, 10, 4]\ngrid_center = 1,2,3")
    assert config.grid_size == [10, 10, 4] and config.grid_center == [1, 2, 3]
    config = read_config(tmp_path, COORDINATE,
                         box=REDEFINE_BOX + "boxdimensions = [50, 50, 60, 90, 90, 120]\n\n")
    assert config.boxdimensions == [50, 50, 60, 90, 90, 120]


# Missing or invalid values must be refused when the file is read, with an
# error naming the option: probecoordinate missing, grid_center with two
# numbers, boxdimensions with a word, and dt that is not a number or is 0.
@pytest.mark.parametrize("probe, box, dt, option", [
    ("mode = COORDINATE\n", "", "1", "probecoordinate"),                       # missing
    (GRID + "grid_size = [10, 10, 10]\ngrid_center = [0, 0]", "", "1",
     "grid_center"),                                                           # 2 numbers
    (COORDINATE, REDEFINE_BOX + "boxdimensions = [50, 50, abc, 90, 90, 90]\n\n", "1",
     "boxdimensions"),                                                         # not a number
    (COORDINATE, "", "abc", "dt"),
    (COORDINATE, "", "0", "dt"),
])
def test_bad_values_in_configuration(tmp_path, probe, box, dt, option):
    with pytest.raises(TupaError) as error:
        read_config(tmp_path, probe, box, dt)
    assert option in str(error.value)
