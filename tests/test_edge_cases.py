# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Edge cases and input checks, run end-to-end on the point-charge system.

System: tests/data/point_charges.psf with point_charges.pdb (1 frame) or
point_charges_5frames.pdb (Na+ moves along +x). See test_point_charges.py
for the geometry.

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

# CODATA 2022 / SI 2019, independent of the code's constants module
K_COULOMB = 1 / (4 * np.pi * 8.8541878188e-12)   # N m^2 C^-2
E_CHARGE = 1.602176634e-19          # C
A = K_COULOMB * E_CHARGE / (10e-10) ** 2 * 1e-8   # field of 1 e at 10 A, MV/cm
RTOL, ATOL = 1e-5, 1e-4


def run(args, cwd=DATA):
    """Run tupa2 with ``args``; return (returncode, stdout + stderr)."""
    proc = subprocess.run([sys.executable, "-m", "tupa2", *args], cwd=cwd,
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def write_config(path, environment, probe_lines, dt="1"):
    path.write_text(
        "[Environment Selection]\n"
        f"sele_environment    = {environment}\n\n"
        "[Probe Selection]\n" + "".join(f"{ln}\n" for ln in probe_lines) +
        "\n[Solvent]\ninclude_solvent     = False\n\n"
        f"[Time]\ndt                  = {dt}\n"
    )
    return str(path)


def read_rows(path):
    with open(path) as fh:
        return [ln.split() for ln in fh if ln.strip() and ln[0] not in "#@"]


BOND_PROBE = ["mode = BOND",
              "selbond1 = segid PRB and name C",
              "selbond2 = segid PRB and name O"]
ATOM_PROBE = ["mode = ATOM", "selatom = segid PRB"]


# --------------------------------------------------------------------------
# Bug 3: BOND mode with zero total field must not crash.
# Environment = the two K+ at (0, +/-10, 0) only: their fields at the
# origin are equal and opposite, so E_total = 0 exactly.
# --------------------------------------------------------------------------
def test_bond_zero_total_field(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV and resid 3:4",
                        BOND_PROBE)
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc == 0, log[-2000:]
    assert "the total field is zero in 1 frame(s)" in log
    out = tmp_path / "out"

    np.testing.assert_allclose(
        np.array(read_rows(out / "elecfield.dat")[0][1:], float), 0.0, atol=ATOL)
    # projection: signed |proj|, x, y, z, direction -> all zero
    np.testing.assert_allclose(
        np.array(read_rows(out / "elecfield_proj_onto_bond.dat")[0][1:], float),
        0.0, atol=ATOL)
    # alignment 0 %, angle undefined (nan), also in the AVG footer
    time, align, angle = read_rows(out / "elecfield_alignment.dat")[0]
    assert float(align) == 0.0 and np.isnan(float(angle))
    with open(out / "elecfield_alignment.dat") as fh:
        avg = [ln for ln in fh if ln.startswith("#AVG:")][0].split()[1:]
    assert float(avg[0]) == 0.0 and np.isnan(float(avg[1]))

    # each K+ still contributes a = 14.4 MV/cm, but 0 % of a zero total
    res = {r[0]: np.array(r[1:], float)
           for r in read_rows(out / "elecfield_per_residue.dat")}
    for name in ("ENV_3", "ENV_4"):
        np.testing.assert_allclose(res[name], [A, 0.0, 0.0, 0.0],
                                   rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------
# Bug 4: each BOND selection must be exactly one atom, and two different
# atoms.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sel1, sel2, message",
    [
        ("segid PRB", "segid PRB and name O",
         "selbond1 must select exactly one atom, but 'segid PRB' selects 2 atoms"),
        ("segid PRB and name C", "segid ENV",
         "selbond2 must select exactly one atom, but 'segid ENV' selects 4 atoms"),
        ("segid PRB and name O", "segid PRB and name O",
         "selbond1 and selbond2 must select two different atoms"),
    ],
)
def test_bond_selection_must_be_one_atom_each(sel1, sel2, message, tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = BOND", f"selbond1 = {sel1}",
                         f"selbond2 = {sel2}"])
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert message in log


# --------------------------------------------------------------------------
# Bug 5: dt can be any positive number; times = dt * (frame + 1).
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dt, flags, times",
    [
        ("0.5", [], ["0.5", "1.0", "1.5", "2.0", "2.5"]),
        ("0.5", ["-begin", "1", "-end", "2"], ["1.0", "1.5", "2.0"]),
        ("0.1", ["-skip", "2"], ["0.1", "0.3", "0.5"]),
        ("2", [], ["2", "4", "6", "8", "10"]),   # whole numbers stay integers
    ],
)
def test_non_integer_dt(dt, flags, times, tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV", ATOM_PROBE, dt=dt)
    rc, log = run(["-top", "point_charges.psf",
                   "-traj", "point_charges_5frames.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out"), *flags])
    assert rc == 0, log[-2000:]
    assert [r[0] for r in read_rows(tmp_path / "out" / "elecfield.dat")] == times


@pytest.mark.parametrize(
    "dt, message",
    [
        ("abc", "'dt' must be a number"),
        ("0", "'dt' must be larger than zero"),
        ("-1", "'dt' must be larger than zero"),
    ],
)
def test_invalid_dt(dt, message, tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV", ATOM_PROBE, dt=dt)
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert message in log


# --------------------------------------------------------------------------
# Error messages 6 and 7: missing -config, -template without a name.
# --------------------------------------------------------------------------
def test_missing_config(tmp_path):
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert "no configuration file given. Use -config <file>" in log
    assert "TypeError" not in log


def test_missing_topology(tmp_path):
    rc, log = run(["-traj", "point_charges.pdb",
                   "-config", os.path.join(DATA, "config_atom.conf")])
    assert rc != 0
    assert "both -top (topology with charges) and -traj" in log


def test_template_default_name_and_no_overwrite(tmp_path):
    rc, log = run(["-template"], cwd=tmp_path)
    assert rc == 0, log
    written = tmp_path / "config.conf"
    assert written.is_file() and "[Probe Selection]" in written.read_text()

    # a second call must not overwrite it
    written.write_text("my edits")
    rc, log = run(["-template"], cwd=tmp_path)
    assert rc != 0
    assert "config.conf already exists; not overwriting it" in log
    assert written.read_text() == "my edits"

    rc, log = run(["-template", "other.conf"], cwd=tmp_path)
    assert rc == 0 and (tmp_path / "other.conf").is_file()


# --------------------------------------------------------------------------
# Error message 8: a topology without partial charges.
# --------------------------------------------------------------------------
def test_topology_without_charges(tmp_path):
    rc, log = run(["-top", "point_charges.pdb", "-traj", "point_charges.pdb",
                   "-config", os.path.join(DATA, "config_atom.conf"),
                   "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert "has no atomic partial charges" in log
    assert "NoDataError" not in log


def test_zero_charge_environment_warns(tmp_path):
    # the probe C and O atoms have zero charge
    conf = write_config(tmp_path / "c.conf", "segid PRB",
                        ["mode = COORDINATE", "probecoordinate = [0,0,5]"])
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc == 0, log[-2000:]
    assert "every atom in sele_environment has zero charge" in log


# --------------------------------------------------------------------------
# Error message 10: LIST files may use commas and/or whitespace.
# Probe at (0.5*i, 0.25*i, 0) in frame i; field from Coulomb's law.
# --------------------------------------------------------------------------
def _ions(frame):
    return [(2.0, (-10.0, 0.0, 0.0)), (1.0, (10.0 + frame, 0.0, 0.0)),
            (1.0, (0.0, 10.0, 0.0)), (1.0, (0.0, -10.0, 0.0))]


def _coulomb(point, frame):
    e = np.zeros(3)
    for q, pos in _ions(frame):
        r = point - np.array(pos)
        e += A * q * 100.0 * r / np.linalg.norm(r) ** 3
    return e


@pytest.mark.parametrize(
    "lines",
    [
        ["0 0 0", "0.5 0.25 0", "1.0\t0.5\t0.0", "1.5, 0.75, 0", "2.0 ,1.0, 0.0"],
    ],
)
def test_list_file_separators(lines, tmp_path):
    probe_file = tmp_path / "probes.dat"
    probe_file.write_text("# mixed separators\n" + "\n".join(lines) + "\n")
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = LIST", f"file_of_coordinates = {probe_file}"])
    rc, log = run(["-top", "point_charges.psf",
                   "-traj", "point_charges_5frames.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc == 0, log[-2000:]
    rows = np.array(read_rows(tmp_path / "out" / "elecfield.dat"), float)
    expected = [_coulomb(np.array([0.5 * i, 0.25 * i, 0.0]), i) for i in range(5)]
    np.testing.assert_allclose(rows[:, 2:5], expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "content, message",
    [
        ("0 0 0\n1 2\n", "line 2: '1 2'"),
        ("0 0 0\n1 2 x\n", "Expecting numbers (X, Y, Z)"),
    ],
)
def test_list_file_bad_lines(content, message, tmp_path):
    probe_file = tmp_path / "probes.dat"
    probe_file.write_text(content)
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = LIST", f"file_of_coordinates = {probe_file}"])
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert message in log


def test_list_file_missing(tmp_path):
    conf = write_config(tmp_path / "c.conf", "segid ENV",
                        ["mode = LIST", "file_of_coordinates = nowhere.dat"])
    rc, log = run(["-top", "point_charges.psf", "-traj", "point_charges.pdb",
                   "-config", conf, "-outdir", str(tmp_path / "out")])
    assert rc != 0
    assert "file_of_coordinates not found: nowhere.dat" in log


# --- Errors in the user's input: message only, no traceback ------------------

def _conf(tmp_path, env="segid ENV", probe="selatom = segid PRB", solvent=None):
    text = (f"[Environment Selection]\nsele_environment = {env}\n\n"
            f"[Probe Selection]\nmode = ATOM\n{probe}\n\n")
    if solvent is not None:
        text += ("[Solvent]\ninclude_solvent = True\nsolvent_cutoff = 5\n"
                 f"solvent_selection = {solvent}\n\n")
    text += "[Time]\ndt = 1\n"
    path = tmp_path / "c.conf"
    path.write_text(text)
    return path


def _run_tupa(tmp_path, conf, *flags):
    return subprocess.run(
        [sys.executable, "-m", "tupa2", "-top", "point_charges.psf",
         "-traj", "point_charges_5frames.pdb", "-config", str(conf),
         "-outdir", str(tmp_path / "out"), *flags],
        cwd=DATA, capture_output=True, text=True)


@pytest.mark.parametrize("kwargs, option, expression, reason", [
    ({"env": "segid ENV and nome Ca"}, "sele_environment", "segid ENV and nome Ca",
     "MDAnalysis: Unknown selection token: 'nome'"),
    ({"probe": "selatom = segid PRB and nome C"}, "selatom", "segid PRB and nome C",
     "MDAnalysis: Unknown selection token: 'nome'"),
    ({"env": "segid XYZ"}, "sele_environment", "segid XYZ", "is empty"),
    ({"probe": "selatom = segid XYZ"}, "selatom", "segid XYZ", "is empty"),
    ({"solvent": "resname TIP3"}, "solvent_selection", "resname TIP3", "is empty"),
    ({"solvent": "resnam TIP3"}, "solvent_selection", "resnam TIP3",
     "MDAnalysis: Unknown selection token"),
])
def test_bad_selection_reported_without_traceback(tmp_path, kwargs, option,
                                                  expression, reason):
    proc = _run_tupa(tmp_path, _conf(tmp_path, **kwargs))
    assert proc.returncode == 1
    assert f"{option} = {expression}" in proc.stderr
    assert reason in proc.stderr
    assert "Traceback" not in proc.stdout + proc.stderr


def test_dev_shows_traceback_of_user_errors(tmp_path):
    proc = _run_tupa(tmp_path, _conf(tmp_path, env="segid XYZ"), "--dev")
    assert proc.returncode != 0
    assert "Traceback" in proc.stderr and "TupaError" in proc.stderr


# --- Lists of numbers in the configuration ([a, b, c]) -----------------------

def _config(tmp_path, probe, box=""):
    path = tmp_path / "c.conf"
    path.write_text("[Environment Selection]\nsele_environment = segid ENV\n\n"
                    f"[Probe Selection]\n{probe}\n\n{box}[Time]\ndt = 1\n")
    return Configuration(str(path))


COORD = "mode = COORDINATE\n"
GRID = "mode = GRID\ngrid_resolution = 1\n"
BOX = "[Box Info]\nredefine_box = True\n"


def test_lists_of_numbers_are_read(tmp_path):
    c = _config(tmp_path, COORD + "probecoordinate = [1, 2.5, -3]")
    np.testing.assert_array_equal(c.probecoordinate, [1, 2.5, -3])
    c = _config(tmp_path, GRID + "grid_size = [10, 10, 4]\ngrid_center = 1,2,3")
    assert c.grid_size == [10, 10, 4] and c.grid_center == [1, 2, 3]
    c = _config(tmp_path, COORD + "probecoordinate = [0,0,0]",
                box=BOX + "boxdimensions = [50, 50, 60, 90, 90, 120]\n\n")
    assert c.boxdimensions == [50, 50, 60, 90, 90, 120]


@pytest.mark.parametrize("probe, box, message", [
    (COORD, "", "in 'COORDINATE' mode, probecoordinate must be defined as [X, Y, Z]"),
    (COORD + "probecoordinate = [1, 2]", "",
     "probecoordinate must contain 3 numbers [X, Y, Z] (got [1, 2])"),
    (COORD + "probecoordinate = [1, a, 3]", "",
     "probecoordinate must contain 3 numbers [X, Y, Z] (got [1, a, 3])"),
    (GRID + "grid_center = [0, 0, 0]", "",
     "in 'GRID' mode, grid_size must be defined as [sx, sy, sz]"),
    (GRID + "grid_size = [10, 10, 10]\ngrid_center = [0, 0]", "",
     "grid_center must contain 3 numbers [cx, cy, cz] (got [0, 0])"),
    (COORD + "probecoordinate = [0, 0, 0]", BOX + "\n",
     "to redefine the box, boxdimensions must be defined as "
     "[a, b, c, alpha, beta, gamma]"),
    (COORD + "probecoordinate = [0, 0, 0]",
     BOX + "boxdimensions = [50, 50, abc, 90, 90, 90]\n\n",
     "boxdimensions must contain 6 numbers [a, b, c, alpha, beta, gamma] "
     "(got [50, 50, abc, 90, 90, 90])"),
])
def test_bad_lists_of_numbers(tmp_path, probe, box, message):
    with pytest.raises(TupaError) as err:
        _config(tmp_path, probe, box)
    assert message in str(err.value)
