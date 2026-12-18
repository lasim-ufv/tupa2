# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026
#
# Authors: Marcelo D. Polêto (LaSIM, Federal University of Viçosa)
# Version: 2.0.0
# License: GPL-3.0-only
# Website: https://github.com/lasim-ufv/tupa2

"""pyTUPÃmol: draw TUPÃ2 electric fields as arrows in PyMOL

pyTUPÃmol is installed with TUPÃ2 (`tupa2 -pymol` prints where the
file is). It draws the fields computed by TUPÃ2 as 3D arrows (CGO
objects) next to the molecules. Type `help_tupa` for a summary.

COMMANDS
  efield_point    field vector at an atom, the centre of several atoms,
                  or an [X, Y, Z] point
  efield_bond     field vector at the midpoint of two atoms
  draw_bond_axis  arrow along the axis from atom1 to atom2
  efield_traj     one field vector per frame, read from a TUPÃ2 field
                  file (elecfield.dat, elecfield_proj_onto_bond.dat) and
                  probe_info.dat, loaded as states that follow the
                  trajectory
  help_tupa       list the commands and their arguments

ARROW STYLE
  Every arrow is a cylinder (shaft) plus a cone (head). Only the length
  changes with the field (|E| x scale, in Angstrom): the shaft radius is
  fixed (radius), the head radius is a multiple of it (head_width) and
  the head is a fraction of the arrow (head_length).

ARGUMENTS
  atom1, atom2  atom selections or [X, Y, Z]          {pk1, pk2}
  point         atom selection or [X, Y, Z]           {pk1}
  efield        [EX, EY, EZ] in MV/cm, e.g. the #AVG: line of elecfield.dat
  efield_file   TUPÃ2 field timeseries (efield_traj)
  probe_file    TUPÃ2 probe_info.dat (efield_traj, required)
  scale         arrow length (A) per MV/cm            {1.0}
  radius        shaft radius in A                     {0.1}
  head_length   head length, fraction of the arrow    {0.3}
  head_width    head radius, multiple of radius       {2.0}
  gap           A cut from each end of the bond axis  {0.2}
  color         one or two PyMOL colours              {blue red}
  stdev_angle   half-angle (degrees) of a translucent cone showing the
                spatial deviation, from spatial_deviation.dat {0, none}
  step          draw every step-th frame (efield_traj) {1}
  name          name of the arrow object
  stdev_name    name of the spatial deviation cone

EXAMPLES
  efield_point resname LIG and name O1, efield=[-117.9, 150.3, 86.6], scale=0.01
  efield_bond resname LIG and name C1, resname LIG and name O1, efield=[-94.3, -9.7, 58.2], scale=0.01
  draw_bond_axis resname LIG and name C1, resname LIG and name O1
  efield_traj out/elecfield.dat, out/probe_info.dat, scale=0.01, step=10

CITATION
  M. D. Polêto, J. A. Lemkul. TUPÃ: Electric field analyses for
  molecular simulations. J. Comput. Chem. 2022, 43, 1113-1119.
  https://doi.org/10.1002/jcc.26873

Based on 'cgo_arrow.py' by Thomas Holder. First version: Feb 2022,
Virginia Tech. Tested with PyMOL 3.2.
"""

import math

import numpy as np
from pymol import cmd, cgo, CmdException


def _three_floats(values):
    """Return [x, y, z] as floats from three numbers, or None if not possible."""
    try:
        vector = [float(x) for x in values]
    except (TypeError, ValueError):
        return None
    return vector if len(vector) == 3 else None


def _parse_vector(value):
    """Field vector as [x, y, z].

    Accepts the text typed on the PyMOL command line ("[x, y, z]") or, from
    Python scripts, a list, tuple or NumPy array of three numbers.
    Returns None (after printing an error) if the input is not three numbers.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.startswith('[') and text.endswith(']'):
            vector = _three_floats(text.strip("[]").split(","))
            if vector is not None:
                return vector
    else:
        vector = _three_floats(value)
        if vector is not None:
            return vector
    print("\nERROR! Could not make a vector from the efield array (expected [x, y, z])!")
    return None


def _get_position(value):
    """Position as a NumPy [x, y, z]: from a selection (one atom, or the centre
    of several, in the current state), from "[x, y, z]" text, or, from Python
    scripts, from a list, tuple or NumPy array of three numbers.
    Returns None (after printing an error) if none applies."""
    if not isinstance(value, str):  # a list/tuple/array (Python scripts)
        position = _three_floats(value)
    elif value.strip().startswith('['):  # "[x, y, z]" text
        position = _three_floats(value.strip().strip("[]").split(","))
    else:  # a PyMOL selection, e.g. pk1
        try:
            coords = cmd.get_coords(value, state=-1)
        except CmdException:  # not a valid PyMOL selection
            coords = None
        position = None if coords is None else coords.mean(axis=0)

    if position is None:
        print(f"\nERROR! Could not find coordinates for '{value}'!")
        return None
    return np.asarray(position, dtype=float)


def _arrow_style(radius, head_length, head_width, color):
    """Check the arrow arguments. Returns (radius, head_length, head_radius,
    color1, color2), or None after printing an error."""
    radius, head_length, head_width = float(radius), float(head_length), float(head_width)
    if radius <= 0 or head_width <= 0:
        print("\nERROR! radius and head_width must be positive!")
        return None
    if not 0 <= head_length <= 1:
        print("\nERROR! head_length must be between 0 and 1!")
        return None
    try:
        color1, color2 = color.split()
    except ValueError:  # one colour (or more than two) given
        color1 = color2 = color
    color1 = list(cmd.get_color_tuple(color1))
    color2 = list(cmd.get_color_tuple(color2))
    return radius, head_length, head_width * radius, color1, color2


def _arrow(start, end, radius, head_length, head_radius, color1, color2):
    """CGO list for an arrow from start to end: a cylinder shaded from color1
    to color2, then a cone in color2 that takes head_length of the arrow."""
    head_base = start + (end - start) * (1 - head_length)
    return [cgo.CYLINDER, *start, *head_base, radius, *color1, *color2,
            cgo.CONE, *head_base, *end, head_radius, 0.0, *color2, *color2, 1.0, 0.0]


def _draw_field(position, efield, scale, style, stdev_angle, name, stdev_name):
    """Draw the field arrow (and the spatial deviation cone) at position."""
    efield = _parse_vector(efield)
    if efield is None:
        return
    vector = np.asarray(efield) * float(scale)
    field_norm = np.linalg.norm(vector)

    print("\n##############################")
    print("##### Running pyTUPÃmol ######")
    print("Probe position = ", position)
    print("Electric Field (scaled) = ", vector)
    print("Electric Field magnitude = ", field_norm)
    if field_norm > 0:
        print("Electric Field unit vector = ", vector / field_norm)
    print("##############################\n")

    radius, head_length, head_radius, color1, color2 = style
    cmd.load_cgo(_arrow(position, position + vector, *style), name or cmd.get_unused_name('efield'))

    stdev_angle = float(stdev_angle)
    if stdev_angle > 0.0:
        # Translucent cone of half-angle stdev_angle around the arrow shaft
        # (probe -> start of the arrow head): axial length L*cos(angle) and
        # end radius L*sin(angle), L = shaft length.
        shaft = vector * (1 - head_length)
        angle = math.radians(stdev_angle)
        cone_radius = np.linalg.norm(shaft) * math.sin(angle)
        cone_end = position + shaft * math.cos(angle)
        cone = [cgo.ALPHA, 0.25, cgo.CONE, *position, *cone_end, radius, cone_radius,
                *color1, *color2, 1.0, 1.0]
        cmd.load_cgo(cone, stdev_name or cmd.get_unused_name('spatialdev'))


def _read_columns(path):
    """Rows of numbers from a TUPÃ2 .dat file, skipping '#' and '@' lines;
    brackets and commas (as in probe_info.dat) count as spaces."""
    rows = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip() and line[0] not in "#@":
                text = line.replace("[", " ").replace("]", " ").replace(",", " ")
                rows.append([float(x) for x in text.split()])
    return rows


def help_tupa():
    text = """
    Welcome to pyTUPÃmol!
    This plugin has 4 functions:

    - draw_bond_axis <atom1='pk1', atom2='pk2', radius=0.1, gap=0.2, head_length=0.3, head_width=2.0, color='gray60', name=''>

    - efield_bond <atom1='pk1', atom2='pk2', efield=[EX,EY,EZ], scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', stdev_angle=0.0, name='', stdev_name=''>

    - efield_point <point='pk1', efield=[EX,EY,EZ], scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', stdev_angle=0.0, name='', stdev_name=''>

    - efield_traj <efield_file, probe_file='', scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', step=1, name=''>
      One arrow per frame, read from a field file (elecfield.dat, elecfield_proj_onto_bond.dat)
      and the probe positions in probe_info.dat (probe_file is required), loaded as states.
      Load the same trajectory (same frames, no fitting) to see the arrows follow it.

    Ex1: draw_bond_axis resid 10 and resname SER and name OG, resid 1877 and resname HOH and name O
    Ex2: efield_bond resname LIG and name C, resname LIG and name O, efield=[10, 20, 15], scale=0.01, color=cyan, name=efield_ligand
    Ex3: efield_point [0,0,10], efield=[10, 20, 15], scale=0.01, color=cyan, name=efield_z10
    Ex4: efield_traj tupa_output/elecfield.dat, tupa_output/probe_info.dat, scale=0.01, step=10
    """
    print(text)

##############################################


def draw_bond_axis(atom1='pk1', atom2='pk2', radius=0.1, gap=0.2, head_length=0.3, head_width=2.0, color='gray60', name=''):
    style = _arrow_style(radius, head_length, head_width, color)
    start, end = _get_position(atom1), _get_position(atom2)
    if style is None or start is None or end is None:
        return

    bond = end - start
    bond_length, gap = np.linalg.norm(bond), float(gap)
    if bond_length <= 2 * gap:
        print(f"\nERROR! gap ({gap} A) must be less than half the distance between the atoms ({bond_length:.3f} A)!")
        return
    bond_dir = bond / bond_length

    print("\n###############################")
    print("###### Running pyTUPÃmol ######")
    print("Bond axis unit vector (atom1 -> atom2) = ", bond_dir)
    print("###############################\n")

    arrow = _arrow(start + gap * bond_dir, end - gap * bond_dir, *style)
    cmd.load_cgo(arrow, name or cmd.get_unused_name('bond_axis'))


def efield_bond(atom1='pk1', atom2='pk2', efield=None, scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', stdev_angle=0.0, name='', stdev_name=''):
    style = _arrow_style(radius, head_length, head_width, color)
    position1, position2 = _get_position(atom1), _get_position(atom2)
    if style is None or position1 is None or position2 is None:
        return
    efield = [1.0, 1.0, 1.0] if efield is None else efield
    _draw_field((position1 + position2) / 2, efield, scale, style, stdev_angle, name, stdev_name)


def efield_point(point='pk1', efield=None, scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', stdev_angle=0.0, name='', stdev_name=''):
    style = _arrow_style(radius, head_length, head_width, color)
    position = _get_position(point)
    if style is None or position is None:
        return
    efield = [1.0, 1.0, 1.0] if efield is None else efield
    _draw_field(position, efield, scale, style, stdev_angle, name, stdev_name)


def efield_traj(efield_file, probe_file='', scale=1.0, radius=0.1, head_length=0.3, head_width=2.0, color='blue red', step=1, name=''):
    style = _arrow_style(radius, head_length, head_width, color)
    if style is None:
        return
    step = int(step)
    if step < 1:
        print("\nERROR! step must be 1 or more!")
        return
    if not probe_file:
        print("\nWARNING! probe_file is empty: give the probe_info.dat written by TUPÃ2 "
              "together with the field file. Nothing was drawn.")
        return
    try:
        fields = _read_columns(efield_file)  # time, magnitude, Ex, Ey, Ez[, ...]
        probes = _read_columns(probe_file)   # time, x, y, z
    except (OSError, ValueError) as error:
        print(f"\nERROR! Could not read the TUPÃ2 output: {error}")
        return
    if len(fields) != len(probes):
        print(f"\nERROR! {efield_file} has {len(fields)} frames but {probe_file} has {len(probes)}!")
        return

    name = name or cmd.get_unused_name('efield_traj')
    frames = range(0, len(fields), step)
    for state, frame in enumerate(frames, start=1):
        start = np.array(probes[frame][1:4])
        end = start + np.array(fields[frame][2:5]) * float(scale)
        cmd.load_cgo(_arrow(start, end, *style), name, state=state)

    # states of the loaded molecules only (count_states("all") also counts CGOs)
    n_loaded = max((cmd.count_states(obj) for obj in cmd.get_object_list()), default=0)
    print(f"\npyTUPÃmol: {len(frames)} arrows loaded as states of '{name}' (every {step} frame(s)).")
    if n_loaded != len(frames):
        print(f"WARNING! The loaded structures have {n_loaded} states, but '{name}' has {len(frames)}. "
              "The arrows will not follow the trajectory frame by frame.")

###################################################


cmd.extend('help_tupa', help_tupa)
cmd.extend('draw_bond_axis', draw_bond_axis)
cmd.extend('efield_bond', efield_bond)
cmd.extend('efield_point', efield_point)
cmd.extend('efield_traj', efield_traj)
